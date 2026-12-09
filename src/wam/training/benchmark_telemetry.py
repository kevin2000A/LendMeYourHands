from __future__ import annotations

import hashlib
import json
import os
import struct
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


def benchmark_enabled() -> bool:
    return os.environ.get("WAM_BENCHMARK_TELEMETRY", "0") == "1"


def benchmark_replay_seed() -> int | None:
    value = os.environ.get("WAM_BENCHMARK_REPLAY_SEED", "").strip()
    return int(value) if value else None


def _update_hash(hasher: Any, value: Any, *, key: str = "") -> None:
    hasher.update(type(value).__name__.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(key.encode("utf-8"))
    hasher.update(b"\0")
    if torch.is_tensor(value):
        tensor = value.detach().contiguous()
        hasher.update(str(tensor.dtype).encode("ascii"))
        hasher.update(str(tuple(tensor.shape)).encode("ascii"))
        raw = tensor.view(torch.uint8).reshape(-1)
        chunk_bytes = 16 * 1024 * 1024
        for start in range(0, int(raw.numel()), chunk_bytes):
            chunk = raw[start : start + chunk_bytes].to(device="cpu")
            hasher.update(chunk.numpy().tobytes())
        return
    if isinstance(value, dict):
        for child_key in sorted(value):
            if str(child_key).startswith("_bench"):
                continue
            _update_hash(hasher, value[child_key], key=str(child_key))
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _update_hash(hasher, item, key=str(index))
        return
    hasher.update(repr(value).encode("utf-8"))


def exact_value_hex(value: torch.Tensor | float) -> str:
    scalar = (
        float(value.detach().float().cpu().item())
        if torch.is_tensor(value)
        else float(value)
    )
    return struct.pack("<f", scalar).hex()


def input_digest(sample: Any) -> str:
    hasher = hashlib.sha256()
    _update_hash(hasher, sample)
    return hasher.hexdigest()


def _parameter_probe(module: torch.nn.Module, *, gradients: bool) -> dict[str, Any]:
    """Hash exact bytes from deterministic probes of every trainable tensor.

    The complete tensors of the two small conditioning modules are included;
    large MoT tensors contribute evenly spaced probes. Multi-step exact losses
    then verify that updates to the complete model remain observationally
    identical without copying a 12+ GiB gradient set to host memory.
    """

    hasher = hashlib.sha256()
    tensors = 0
    values = 0
    unavailable = 0
    metadata: list[tuple[str, str, tuple[int, ...], int]] = []
    device_bytes: list[torch.Tensor] = []
    for name, parameter in sorted(module.named_parameters(), key=lambda item: item[0]):
        if not parameter.requires_grad:
            continue
        value = parameter.grad if gradients else parameter.detach()
        if value is None or int(value.numel()) == 0:
            unavailable += 1
            continue
        flat = value.detach().reshape(-1)
        full_tensor = name.startswith(
            (
                "wam.proprio_encoder.",
                "wam.action_proprio_encoder.",
                "proprio_encoder.",
                "action_proprio_encoder.",
            )
        )
        if full_tensor:
            selected = flat
        else:
            count = min(16, int(flat.numel()))
            indices = torch.linspace(
                0,
                int(flat.numel()) - 1,
                steps=count,
                device=flat.device,
                dtype=torch.float64,
            ).round().to(dtype=torch.long)
            selected = flat.index_select(0, indices)
        raw = selected.contiguous().view(torch.uint8).reshape(-1)
        metadata.append(
            (name, str(value.dtype), tuple(value.shape), int(raw.numel()))
        )
        device_bytes.append(raw)
        tensors += 1
        values += int(selected.numel())
    # Avoid one CUDA synchronization per trainable tensor. Concatenating the
    # small probes on-device preserves the exact bytes while requiring only a
    # single device-to-host synchronization per probe pass.
    packed = (
        torch.cat(device_bytes, dim=0).to(device="cpu")
        if device_bytes
        else torch.empty(0, dtype=torch.uint8)
    )
    packed_bytes = memoryview(packed.numpy())
    offset = 0
    for name, dtype, shape, byte_count in metadata:
        hasher.update(name.encode("utf-8"))
        hasher.update(dtype.encode("ascii"))
        hasher.update(str(shape).encode("ascii"))
        hasher.update(packed_bytes[offset : offset + byte_count])
        offset += byte_count
    return {
        "sha256": hasher.hexdigest(),
        "tensors": tensors,
        "values": values,
        "unavailable_tensors": unavailable,
    }


def _canonical_parameter_probe(module: torch.nn.Module) -> dict[str, Any]:
    """Collect comparable probes under both ZeRO-2 and ZeRO-3."""

    wanted = (
        "mot.mixtures.video.blocks.0.self_attn.q.weight",
        "mot.mixtures.action.blocks.0.self_attn.q.weight",
        "mot.mixtures.video.future_delta_queries",
        "proprio_encoder.weight",
        "action_proprio_encoder.weight",
    )
    selected_parameters: list[tuple[str, str, torch.nn.Parameter]] = []
    for suffix in wanted:
        matches = [
            (name, parameter)
            for name, parameter in module.named_parameters()
            if parameter.requires_grad
            and name.split(".")[-len(suffix.split(".")) :]
            == suffix.split(".")
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"Benchmark canonical parameter {suffix!r} matched {len(matches)} tensors"
            )
        name, parameter = matches[0]
        selected_parameters.append((suffix, name, parameter))

    hasher = hashlib.sha256()
    details: dict[str, Any] = {}
    for suffix, name, parameter in selected_parameters:
        context = nullcontext()
        if hasattr(parameter, "ds_id"):
            import deepspeed

            context = deepspeed.zero.GatheredParameters(
                [parameter],
                modifier_rank=None,
            )
        with context:
            flat = parameter.detach().reshape(-1)
            count = min(32, int(flat.numel()))
            indices = torch.linspace(
                0,
                int(flat.numel()) - 1,
                steps=count,
                device=flat.device,
                dtype=torch.float64,
            ).round().to(dtype=torch.long)
            values = flat.index_select(0, indices).contiguous()
            raw = values.view(torch.uint8).reshape(-1).to(device="cpu")
            hasher.update(suffix.encode("utf-8"))
            hasher.update(str(parameter.dtype).encode("ascii"))
            hasher.update(str(tuple(parameter.shape)).encode("ascii"))
            hasher.update(raw.numpy().tobytes())
            details[suffix] = {
                "runtime_name": name,
                "shape": list(parameter.shape),
                "dtype": str(parameter.dtype),
                "probe_values": count,
            }
    return {"sha256": hasher.hexdigest(), "parameters": details}


class TrainingBenchmarkTelemetry:
    def __init__(self, trainer: Any) -> None:
        self.enabled = benchmark_enabled()
        self.trainer = trainer
        self.rank = int(trainer.accelerator.process_index)
        self.world_size = int(trainer.accelerator.num_processes)
        self.warmup_steps = int(
            os.environ.get("WAM_BENCHMARK_WARMUP_STEPS", "16")
        )
        self.equivalence_steps = int(
            os.environ.get("WAM_BENCHMARK_EQUIVALENCE_STEPS", "8")
        )
        self.variant = os.environ.get("WAM_BENCHMARK_VARIANT", "unnamed")
        self.records: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None
        self._timing_start: float | None = None
        self._timed_start_step: int | None = None
        self._finalized = False
        self.initial_parameter_probe: dict[str, Any] | None = None
        self.initial_canonical_parameter_probe: dict[str, Any] | None = None
        if self.enabled:
            self.initial_parameter_probe = _parameter_probe(
                trainer.model,
                gradients=False,
            )
            self.initial_canonical_parameter_probe = (
                _canonical_parameter_probe(trainer.model)
            )

    def before_forward(self, sample: Any, step: int) -> None:
        if not self.enabled or step > self.equivalence_steps:
            self._current = None
            return
        record: dict[str, Any] = {"step": int(step)}
        # Hash the complete first batch. Later steps retain exact lightweight
        # sample identifiers so replay checks do not dominate startup.
        if step == 1:
            record["input_sha256"] = input_digest(sample)
        for key in (
            "idx",
            "sample_id",
            "dataset_name",
            "stats_group",
            "prompt",
        ):
            if key in sample:
                digest = hashlib.sha256()
                _update_hash(digest, sample[key], key=key)
                record[f"{key}_sha256"] = digest.hexdigest()
        if torch.cuda.is_available():
            record["cuda_rng_sha256_before"] = hashlib.sha256(
                torch.cuda.get_rng_state().cpu().numpy().tobytes()
            ).hexdigest()
        self._current = record

    def after_forward(
        self,
        loss: torch.Tensor,
        loss_dict: dict[str, torch.Tensor],
    ) -> None:
        if self._current is None:
            return
        self._current["loss_hex"] = exact_value_hex(loss)
        self._current["losses_hex"] = {
            key: exact_value_hex(value)
            for key, value in sorted(loss_dict.items())
        }
        if torch.cuda.is_available():
            self._current["cuda_rng_sha256_after"] = hashlib.sha256(
                torch.cuda.get_rng_state().cpu().numpy().tobytes()
            ).hexdigest()

    def after_backward(self) -> None:
        if self._current is None:
            return
        self._current["gradient_probe"] = _parameter_probe(
            self.trainer.model,
            gradients=True,
        )

    def after_optimizer(self, grad_norm: torch.Tensor | float) -> None:
        if self._current is not None:
            self._current["grad_norm_hex"] = exact_value_hex(grad_norm)
            self._current["parameter_probe_after_step"] = _parameter_probe(
                self.trainer.model,
                gradients=False,
            )
            self._current["canonical_parameter_probe_after_step"] = (
                _canonical_parameter_probe(self.trainer.model)
            )
            self.records.append(self._current)
            self._current = None

        step = int(self.trainer.global_step)
        if self.enabled and step == self.warmup_steps:
            self.trainer.accelerator.wait_for_everyone()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            self._timing_start = time.perf_counter()
            self._timed_start_step = step

    def finalize(self) -> None:
        if not self.enabled or self._finalized:
            return
        self._finalized = True
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = (
            time.perf_counter() - self._timing_start
            if self._timing_start is not None
            else None
        )
        timed_steps = (
            int(self.trainer.global_step) - int(self._timed_start_step)
            if self._timed_start_step is not None
            else 0
        )
        deepspeed_plugin = getattr(
            self.trainer.accelerator.state,
            "deepspeed_plugin",
            None,
        )
        deepspeed_config = getattr(
            deepspeed_plugin,
            "deepspeed_config",
            {},
        ) or {}
        report = {
            "status": "PASS",
            "variant": self.variant,
            "rank": self.rank,
            "world_size": self.world_size,
            "batch_size_per_rank": int(self.trainer.batch_size),
            "global_batch_size": int(self.trainer.batch_size) * self.world_size,
            "warmup_steps": self.warmup_steps,
            "timed_steps": timed_steps,
            "elapsed_seconds": elapsed,
            "samples_per_second": (
                timed_steps * int(self.trainer.batch_size) * self.world_size
                / elapsed
                if elapsed and timed_steps > 0
                else None
            ),
            "cuda_max_memory_allocated_bytes": (
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available()
                else 0
            ),
            "cuda_max_memory_reserved_bytes": (
                int(torch.cuda.max_memory_reserved())
                if torch.cuda.is_available()
                else 0
            ),
            "zero_optimization": deepspeed_config.get(
                "zero_optimization",
                {},
            ),
            "initial_parameter_probe": self.initial_parameter_probe,
            "initial_canonical_parameter_probe": (
                self.initial_canonical_parameter_probe
            ),
            "equivalence_records": self.records,
        }
        report_dir = Path(self.trainer.output_dir) / "benchmark_telemetry"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"rank_{self.rank:05d}.json"
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
