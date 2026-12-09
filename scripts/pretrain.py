"""Egocentric pretraining.

Usage, once per process under `accelerate launch`:
    python scripts/pretrain.py configs/pretrain/ego.yaml

The learning rate warms up linearly over `warmup_steps` and then follows a cosine decay that reaches
`learning_rate * lr_min_ratio` at `stop_after_steps`, where training stops. Setting WAM_RESUME_STATE to a saved
state directory resumes weights, optimizer, scheduler, and sampler.
"""
import gc
import json
import os
from pathlib import Path
import sys
import time

from omegaconf import OmegaConf
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

import wam.runtime as runtime
import wam.trainer as trainer_module
from wam.utils.samplers import ResumableEpochSampler

cfg = OmegaConf.load(sys.argv[1])
resume = os.environ.get("WAM_RESUME_STATE")
if resume:
    assert (Path(resume) / "trainer_state.json").is_file(), f"no full training state at {resume}"
    cfg.resume = resume
    print(f"RESUME_FULL_STATE {resume}", flush=True)
Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
NativeTrainer = runtime.WAMTrainer
INTERLEAVE = int(cfg.get("rank_interleave_steps", 0) or 0)
TIMING_EVERY = int(cfg.get("step_timing_every", 0) or 0)
# With save_every < weights_every, a save refreshes the full training state every save_every steps and writes a
# weight file only at multiples of weights_every. A value of 0 writes weights at every save.
WEIGHTS_EVERY = int(cfg.get("weights_every", 0) or 0)


class RankInterleavedSampler(ResumableEpochSampler):
    """Sequential block order in which the ranks read batches that lie far apart.

    Within each window of P global steps, rank r reads the r-th stretch of P batches, so one step does not load a
    single source on every rank. Every batch is still used once per epoch and batches stay contiguous. Accelerate
    hands rank r every r-th batch of the yielded sequence, so the yielded order is, for s in P and r in world,
    batch r * P + s.
    """

    def __init__(self, *args, world: int, steps: int, **kwargs):
        super().__init__(*args, **kwargs)
        assert not self.shuffle, "interleaving is defined for the sequential block order"
        self.world, self.steps = int(world), int(steps)

    def __iter__(self):
        n, bs = len(self.dataset), self.batch_size
        start = (self.epoch + self.epoch_offset) * n
        window = self.world * self.steps
        num_batches = n // bs
        order = []
        for w0 in range(0, num_batches - num_batches % window, window):
            order.extend(w0 + r * self.steps + s for s in range(self.steps) for r in range(self.world))
        order.extend(range(num_batches - num_batches % window, num_batches))
        if self.epoch == 0 and self.resume_batch_offset > 0:
            order = order[self.resume_batch_offset * self.world:]
        for b in order:
            yield from range(start + b * bs, start + b * bs + bs)


class TimedLoader:
    """Logs the data wait and the step period of each rank every N steps under `<output_dir>/logs/timing`."""

    def __init__(self, loader, out, every):
        self.loader, self.out, self.every = loader, out, every
        self.waits, self.periods, self.last, self.count = [], [], None, 0

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        it = iter(self.loader)
        while True:
            t = time.perf_counter()
            try:
                item = next(it)
            except StopIteration:
                return
            now = time.perf_counter()
            self.waits.append(now - t)
            if self.last is not None:
                self.periods.append(now - self.last)
            self.last = now
            self.count += 1
            if self.count % self.every == 0:
                with self.out.open("a") as f:
                    f.write(json.dumps(dict(
                        batches=self.count, at=time.time(), wait_mean=sum(self.waits) / len(self.waits),
                        wait_max=max(self.waits), period_mean=sum(self.periods) / max(1, len(self.periods)),
                        period_max=max(self.periods or [0]))) + "\n")
                self.waits, self.periods = [], []
            yield item


class ScheduledTrainer(NativeTrainer):
    def _save_weights_checkpoint(self, step_tag):
        if WEIGHTS_EVERY and self.global_step % WEIGHTS_EVERY:
            latest = self._read_weights_manifest().get("latest")
            print(f"STATE_ONLY_SAVE step={self.global_step} (weights every {WEIGHTS_EVERY})", flush=True)
            return None if latest is None else str(Path(self.weights_dir) / latest["path"])
        return super()._save_weights_checkpoint(step_tag)

    def _build_scheduler(self, scheduler_type, total_train_steps, warmup_steps=0):
        assert str(scheduler_type) == "cosine"
        horizon, warmup = int(self.cfg.stop_after_steps), int(self.cfg.warmup_steps)
        eta_min = self.learning_rate * float(self.cfg.lr_min_ratio)
        assert 0 < warmup < horizon <= total_train_steps, (warmup, horizon, total_train_steps)
        print(f"RUN_SCHEDULE warmup={warmup} horizon={horizon} peak={self.learning_rate:.3e} min={eta_min:.3e}", flush=True)
        return SequentialLR(
            self.optimizer,
            schedulers=[LinearLR(self.optimizer, start_factor=1.0 / warmup, end_factor=1.0, total_iters=warmup),
                        CosineAnnealingLR(self.optimizer, T_max=horizon - warmup, eta_min=eta_min)],
            milestones=[warmup],
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if TIMING_EVERY:
            out = Path(self.cfg.output_dir) / "logs/timing" / f"rank{self.accelerator.process_index:02d}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            self.train_loader = TimedLoader(self.train_loader, out, TIMING_EVERY)
        stop = int(self.cfg.stop_after_steps)
        assert 0 < stop <= self.max_steps, (stop, self.max_steps)
        print(f"RUN_STOP_TARGET data_steps={self.max_steps} stop={stop}", flush=True)
        self.max_steps = stop
        # The datasets keep millions of long-lived metadata objects, and a full garbage collection pass over them
        # stalls a rank for seconds. Freeze what exists so far before the loader forks its workers.
        gc.collect()
        gc.freeze()
        print(f"GC_FROZEN objects={gc.get_freeze_count()}", flush=True)


if INTERLEAVE:
    world = int(os.environ["WORLD_SIZE"])
    trainer_module.ResumableEpochSampler = lambda *a, **k: RankInterleavedSampler(*a, world=world, steps=INTERLEAVE, **k)
    print(f"RANK_INTERLEAVE world={world} steps={INTERLEAVE}", flush=True)
runtime.WAMTrainer = ScheduledTrainer
runtime.run_training(cfg)
