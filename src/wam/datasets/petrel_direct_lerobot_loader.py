#!/usr/bin/env python3
"""Petrel direct reader for LeRobot-style episode parquet/mp4 data.

This module backs the WAM Petrel training loader and can also be run as a
smoke-testable CLI for datasets whose directory layout matches either LeRobot
v2.1 or v3.0:

    <remote_root>/meta/info.json
    <remote_root>/meta/tasks.jsonl
    <remote_root>/meta/episodes.jsonl
    <remote_root>/data/chunk-000/episode_000000.parquet
    <remote_root>/videos/chunk-000/<video_key>/episode_000000.mp4

Reading one window of a mixture written by scripts/render_mixture.py or
scripts/make_local_ego_mixture.py:

    python -m wam.datasets.petrel_direct_lerobot_loader \
      --dataset-config data/ego/mixture.json \
      --index 0 --with-video
"""

from __future__ import annotations

import argparse
import bisect
import functools
import hashlib
import heapq
import io
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from wam.geometry.camera import CAMERA_TYPE_IDS
from wam.datasets.lerobot.utils.rotation import (
    matrix_to_quaternion,
    quaternion_to_axis_angle,
)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
V3_TASKS_PATH = "meta/tasks.parquet"
V3_EPISODES_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"

_PROFILE_ENABLED = False
_PROFILE_EVENTS: list[tuple[str, float, dict[str, Any]]] = []
# Client configuration of the object storage. Set WAM_PETREL_CONF or pass `conf` explicitly.
PETRELOSS_CONF_PATHS = (
    os.environ.get("WAM_PETREL_CONF", "~/petreloss.conf"),
)
PETRELOSS_CONF = PETRELOSS_CONF_PATHS[0]
# Local roots that mirror remote metadata. Set WAM_DATA_CACHE_ROOT to a colon-separated list.
CACHE_ROOT_PATHS = tuple(
    path for path in os.environ.get("WAM_DATA_CACHE_ROOT", "").split(":") if path
)
FRAME_FILTER_FILENAMES = ("frame_filter.jsonl", "frame_filter_sidecar.jsonl")
PETREL_RANGE_READ_AHEAD_BYTES = 4 * 1024 * 1024


def _is_file_accessible(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _local_path_candidates(path: str | Path | None) -> list[Path]:
    if path is None:
        return []
    text = str(Path(str(path)).expanduser())
    candidates = [text]
    for src_root in CACHE_ROOT_PATHS:
        src_root = src_root.rstrip("/")
        if text == src_root or text.startswith(src_root + "/"):
            suffix = text[len(src_root) :]
            for dst_root in CACHE_ROOT_PATHS:
                candidates.append(dst_root.rstrip("/") + suffix)
            break

    out: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            out.append(Path(candidate))
    return out


def _resolve_petrel_conf(conf_path: str | None = None) -> str:
    candidates: list[str] = []
    if conf_path:
        candidates.append(str(Path(conf_path).expanduser()))
    candidates.extend(PETRELOSS_CONF_PATHS)

    seen: set[str] = set()
    unique_candidates = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            unique_candidates.append(path)

    for path in unique_candidates:
        if _is_file_accessible(Path(path)):
            return path
    return unique_candidates[0]


def _profile_record(name: str, elapsed_s: float, **info: Any) -> None:
    if _PROFILE_ENABLED:
        _PROFILE_EVENTS.append((name, float(elapsed_s), info))


def _profile_print() -> None:
    if not _PROFILE_ENABLED:
        return
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for name, elapsed_s, _ in _PROFILE_EVENTS:
        totals[name] = totals.get(name, 0.0) + elapsed_s
        counts[name] = counts.get(name, 0) + 1
    print("[profile] summary", flush=True)
    for name, total in sorted(totals.items(), key=lambda item: item[1], reverse=True):
        print(f"[profile] {name}: total={total:.3f}s count={counts[name]}", flush=True)
    print("[profile] events", flush=True)
    for name, elapsed_s, info in _PROFILE_EVENTS:
        info_text = " ".join(f"{k}={v}" for k, v in info.items() if v is not None)
        print(f"[profile] {name}: {elapsed_s:.3f}s {info_text}".rstrip(), flush=True)


class PetrelClient:
    """Thread-safe singleton wrapper around petrel_client.Client."""

    _instances: dict[str, "PetrelClient"] = {}
    _lock = threading.Lock()

    def __new__(cls, conf_path: str = PETRELOSS_CONF):
        requested_conf_path = str(Path(conf_path).expanduser()) if conf_path else PETRELOSS_CONF
        conf_path = _resolve_petrel_conf(conf_path)
        with cls._lock:
            if conf_path not in cls._instances:
                obj = super().__new__(cls)
                try:
                    from petrel_client.client import Client

                    t0 = time.perf_counter()
                    obj._client = Client(conf_path)
                    _profile_record("petrel.client_init", time.perf_counter() - t0, conf=conf_path)
                    obj.conf_path = conf_path
                    if conf_path != requested_conf_path:
                        print(
                            f"[PetrelClient] conf not found at {requested_conf_path}; using {conf_path}",
                            flush=True,
                        )
                    print(f"[PetrelClient] initialized with conf: {conf_path}", flush=True)
                except ImportError:
                    obj._client = None
                    obj.conf_path = conf_path
                    print("[PetrelClient] petrel_client is not installed", flush=True)
                cls._instances[conf_path] = obj
        return cls._instances[conf_path]

    def get_bytes(self, url: str) -> bytes:
        if self._client is None:
            raise RuntimeError("petrel_client is not installed")
        t0 = time.perf_counter()
        data = self._client.get(url)
        elapsed = time.perf_counter() - t0
        _profile_record("petrel.get_bytes", elapsed, bytes=len(data) if data is not None else None, path=str(url).rsplit("/", 1)[-1])
        if data is None:
            raise FileNotFoundError(f"[PetrelClient] file not found: {url}")
        return data

    def size(self, url: str) -> int:
        if self._client is None:
            raise RuntimeError("petrel_client is not installed")
        return int(self._client.size(url))

    def get_range(self, url: str, start: int, end: int) -> bytes:
        if self._client is None:
            raise RuntimeError("petrel_client is not installed")
        t0 = time.perf_counter()
        data = self._client.get(url, range=f"{int(start)}-{int(end)}")
        _profile_record(
            "petrel.get_range",
            time.perf_counter() - t0,
            bytes=len(data) if data is not None else None,
            path=str(url).rsplit("/", 1)[-1],
        )
        if data is None:
            raise FileNotFoundError(f"[PetrelClient] file not found: {url}")
        return data


class PetrelRangeReader(io.RawIOBase):
    """Seekable remote object reader backed only by Petrel byte ranges."""

    def __init__(
        self,
        client: PetrelClient,
        url: str,
        *,
        read_ahead_bytes: int = PETREL_RANGE_READ_AHEAD_BYTES,
    ):
        super().__init__()
        self.client = client
        self.url = str(url)
        self.object_size = client.size(self.url)
        self.position = 0
        self.bytes_read = 0
        self.read_ahead_bytes = max(0, int(read_ahead_bytes))
        self._cache_start = 0
        self._cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = int(offset)
        elif whence == io.SEEK_CUR:
            position = self.position + int(offset)
        elif whence == io.SEEK_END:
            position = self.object_size + int(offset)
        else:
            raise ValueError(f"unsupported whence={whence}")
        if position < 0:
            raise ValueError(f"negative seek position {position}")
        self.position = min(position, self.object_size)
        return self.position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.object_size:
            return b""
        if size is not None and int(size) == 0:
            return b""
        if size is None or int(size) < 0:
            end = self.object_size
        else:
            end = min(self.position + int(size), self.object_size)
        requested = end - self.position
        if requested <= 0:
            return b""

        parts: list[bytes] = []
        cache_end = self._cache_start + len(self._cache)
        if self._cache_start <= self.position < cache_end:
            cache_offset = self.position - self._cache_start
            take = min(requested, cache_end - self.position)
            parts.append(self._cache[cache_offset : cache_offset + take])
            self.position += take
            requested -= take
        if requested <= 0:
            return b"".join(parts)

        fetch_size = requested
        if size is not None and int(size) >= 0:
            fetch_size = max(fetch_size, self.read_ahead_bytes)
        fetch_end = min(self.position + fetch_size, self.object_size)
        data = self.client.get_range(self.url, self.position, fetch_end - 1)
        self._cache_start = self.position
        self._cache = data
        self.bytes_read += len(data)
        take = min(requested, len(data))
        parts.append(data[:take])
        self.position += take
        return b"".join(parts)


def petrel_join(base_url: str, *parts: str) -> str:
    url = str(base_url).rstrip("/")
    for part in parts:
        url = url + "/" + str(part).lstrip("/")
    return url


def _is_petrel_absolute_path(path: str) -> bool:
    text = str(path)
    if "://" in text:
        return True
    first_segment = text.split("/", 1)[0]
    return ":" in first_segment


def _json_loads(raw: bytes) -> Any:
    t0 = time.perf_counter()
    out = json.loads(raw.decode("utf-8"))
    _profile_record("json.loads", time.perf_counter() - t0, bytes=len(raw))
    return out


def _jsonl_loads(raw: bytes) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    records = []
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    _profile_record("jsonl.loads", time.perf_counter() - t0, bytes=len(raw), records=len(records))
    return records


def _shape_tuple_inplace(info: dict[str, Any]) -> dict[str, Any]:
    for feature in info.get("features", {}).values():
        if "shape" in feature:
            feature["shape"] = tuple(feature["shape"])
    return info


def _merge_mapping(parent: Any, child: Any) -> dict[str, Any]:
    out = dict(parent) if isinstance(parent, dict) else {}
    if not isinstance(child, dict):
        return out
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge_mapping(out[key], value)
        else:
            out[key] = value
    return out


def _modality_key(modalities: dict[str, Any], name: str, default: str) -> str:
    spec = modalities.get(name)
    if spec is None:
        return default
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict):
        key = spec.get("key", spec.get("source_key"))
        if key in (None, "", "auto"):
            return default
        return str(key)
    return default


def _modality_keys(modalities: dict[str, Any], name: str, default: str) -> list[str]:
    spec = modalities.get(name)
    if spec is None:
        return [default]
    if isinstance(spec, str):
        return [spec] if spec not in ("", "auto") else [default]
    if isinstance(spec, dict):
        keys = spec.get("keys", spec.get("source_keys"))
        if isinstance(keys, (list, tuple)):
            out = [str(key) for key in keys if key not in (None, "", "auto")]
            return out or [default]
        key = spec.get("key", spec.get("source_key"))
        if key in (None, "", "auto"):
            return [default]
        return [str(key)]
    return [default]


CAMERA_INTRINSICS_PARQUET_KEY = "__camera_intrinsics__"


def _parse_camera_types_config(modalities: dict[str, Any], dataset_name: str) -> dict[str, str]:
    """``modalities.camera_types`` maps video keys to ``ego``/``wrist``."""
    raw = modalities.get("camera_types")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Dataset {dataset_name} modalities.camera_types must be a mapping of video key -> type.")
    out: dict[str, str] = {}
    for key, value in raw.items():
        name = str(value).strip().lower()
        if name not in CAMERA_TYPE_IDS:
            raise ValueError(
                f"Dataset {dataset_name} camera type {value!r} for {key!r} is not one of {sorted(CAMERA_TYPE_IDS)}."
            )
        out[str(key)] = name
    return out


def _parse_camera_geometry_config(modalities: dict[str, Any], dataset_name: str) -> dict[str, str] | None:
    """``modalities.camera_geometry`` declares where calibrated Ego poses live.

    Fields: ``video_key`` (which view the poses belong to), ``pose_column``
    (row-major 4x4 ``world_from_camera``), ``valid_column`` and
    ``intrinsics_metadata_key`` (parquet schema metadata JSON keyed by video key).
    Optional ``intrinsics_overlay``: absolute path of a
    ``wam.camera_intrinsics_overlay/v1`` JSON whose ``entries`` map each episode's
    ``video_paths[video_key]`` to the same payload the parquet metadata would carry.
    It is for releases whose parquets lack that metadata; both at once is an error.
    Optional ``intrinsics_column`` (+ optional ``intrinsics_valid_column``): per-row
    row-major 3x3 K already in the published ``video_key`` pixel domain (width/height
    from ``meta/info.json``). K must be constant over the episode's valid rows.
    At most one of ``intrinsics_overlay`` / ``intrinsics_column`` may be set.
    """
    raw = modalities.get("camera_geometry")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"Dataset {dataset_name} modalities.camera_geometry must be a mapping.")
    video_key = str(raw.get("video_key", "") or "").strip()
    if not video_key:
        raise ValueError(f"Dataset {dataset_name} modalities.camera_geometry requires video_key.")
    out = {
        "video_key": video_key,
        "pose_column": str(raw.get("pose_column", "world_from_camera")),
        "valid_column": str(raw.get("valid_column", "camera_valid")),
        "intrinsics_metadata_key": str(raw.get("intrinsics_metadata_key", "camera_intrinsics")),
    }
    overlay = raw.get("intrinsics_overlay")
    if overlay is not None:
        if not isinstance(overlay, str) or not os.path.isabs(overlay):
            raise ValueError(f"Dataset {dataset_name} camera_geometry.intrinsics_overlay must be an absolute path.")
        out["intrinsics_overlay"] = overlay
    column = raw.get("intrinsics_column")
    if column is not None:
        if overlay is not None:
            raise ValueError(f"Dataset {dataset_name} camera_geometry sets both intrinsics_overlay and intrinsics_column.")
        if not isinstance(column, str) or not column:
            raise ValueError(f"Dataset {dataset_name} camera_geometry.intrinsics_column must be a column name.")
        out["intrinsics_column"] = column
        valid_column = raw.get("intrinsics_valid_column")
        if valid_column is not None:
            if not isinstance(valid_column, str) or not valid_column:
                raise ValueError(f"Dataset {dataset_name} camera_geometry.intrinsics_valid_column must be a column name.")
            out["intrinsics_valid_column"] = valid_column
    elif "intrinsics_valid_column" in raw:
        raise ValueError(f"Dataset {dataset_name} camera_geometry.intrinsics_valid_column requires intrinsics_column.")
    return out


def _video_feature_wh(info: dict[str, Any], video_key: str, dataset_name: str) -> tuple[int, int]:
    """(width, height) of ``video_key`` from ``meta/info.json`` features."""
    feature = (info.get("features") or {}).get(video_key)
    if not isinstance(feature, dict) or feature.get("dtype") != "video":
        raise ValueError(f"Dataset {dataset_name} info.json has no video feature {video_key!r}.")
    shape, names = list(feature.get("shape") or []), list(feature.get("names") or [])
    if "width" not in names or "height" not in names or len(shape) != len(names):
        raise ValueError(f"Dataset {dataset_name} video feature {video_key!r} lacks named width/height: {feature}.")
    return int(shape[names.index("width")]), int(shape[names.index("height")])


def _intrinsics_from_columns(
    data: dict[str, Any], geometry: dict[str, str], video_wh: tuple[int, int], *, where: str
) -> dict[str, Any]:
    """Episode K from a per-row 3x3 column (published pixels); constant over valid rows."""
    column = geometry["intrinsics_column"]
    if column not in data or not isinstance(data[column], torch.Tensor):
        raise KeyError(f"{where}: lacks numeric intrinsics column {column!r}.")
    K = data[column].to(torch.float64).reshape(-1, 9)  # [rows, 9] row-major 3x3
    valid = torch.ones(K.shape[0], dtype=torch.bool)
    valid_column = geometry.get("intrinsics_valid_column")
    if valid_column is not None:
        if valid_column not in data or not isinstance(data[valid_column], torch.Tensor):
            raise KeyError(f"{where}: lacks intrinsics valid column {valid_column!r}.")
        valid = data[valid_column].reshape(-1).to(torch.bool)
        if valid.shape[0] != K.shape[0]:
            raise ValueError(f"{where}: {valid_column!r} rows {valid.shape[0]} != {column!r} rows {K.shape[0]}.")
    valid &= torch.isfinite(K).all(dim=1)
    if not bool(valid.any()):
        raise ValueError(f"{where}: no valid row in intrinsics column {column!r}.")
    Kv = K[valid]
    ref = Kv[0]
    if float((Kv - ref).abs().max()) > 1e-6 * max(1.0, float(ref.abs().max())):
        raise ValueError(f"{where}: intrinsics column {column!r} varies within the episode.")
    if not torch.allclose(ref[6:], torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)) or not float(ref[0]) > 0 or not float(ref[4]) > 0:
        raise ValueError(f"{where}: intrinsics column {column!r} is not a pinhole K: {ref.tolist()}.")
    width, height = video_wh
    return {"K": ref.tolist(), "width": int(width), "height": int(height), "pixel_domain": geometry["video_key"],
            "matrix_order": "row_major", "source": f"column:{column}"}


CAMERA_INTRINSICS_OVERLAY_SCHEMA = "wam.camera_intrinsics_overlay/v1"


def _load_camera_intrinsics_overlay(path: str, video_key: str, dataset_name: str) -> dict[str, dict[str, Any]]:
    """Return ``{episode video path: intrinsics entry for video_key}`` from an overlay JSON."""
    with open(path) as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != CAMERA_INTRINSICS_OVERLAY_SCHEMA:
        raise ValueError(f"Dataset {dataset_name} intrinsics overlay {path} has schema {payload.get('schema_version')!r}.")
    if payload.get("video_key") != video_key:
        raise ValueError(
            f"Dataset {dataset_name} intrinsics overlay {path} is for {payload.get('video_key')!r}, not {video_key!r}."
        )
    entries = payload.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"Dataset {dataset_name} intrinsics overlay {path} has no entries.")
    out: dict[str, dict[str, Any]] = {}
    for video_path, full in entries.items():
        entry = full.get(video_key) if isinstance(full, dict) else None
        if not isinstance(entry, dict) or not {"K", "width", "height"} <= set(entry):
            raise ValueError(f"Dataset {dataset_name} intrinsics overlay {path} entry {video_path!r} lacks {video_key!r} K/width/height.")
        out[str(video_path)] = entry
    return out


def _camera_intrinsics_from_schema(schema: Any, metadata_key: str, video_key: str) -> dict[str, Any] | None:
    metadata = getattr(schema, "metadata", None) or {}
    raw = metadata.get(metadata_key.encode("utf-8"))
    if raw is None:
        return None
    payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
    entry = payload.get(video_key) if isinstance(payload, dict) else None
    if not isinstance(entry, dict):
        return None
    return entry


def _open_local_video(path: str, *, where: str) -> io.BufferedReader:
    """``local_videos`` datasets: the indexed video path must be an existing absolute local file."""
    if not os.path.isabs(path):
        raise ValueError(f"{where}: local_videos requires an absolute video path, got {path!r}.")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{where}: local video {path} does not exist (local_videos never falls back to Petrel).")
    return open(path, "rb")


def _resolve_episode_intrinsics(
    schema: Any,
    geometry: dict[str, str],
    overlay: dict[str, dict[str, Any]] | None,
    video_path: str | None,
    *,
    where: str,
    data: dict[str, Any] | None = None,
    video_wh: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Episode intrinsics: parquet schema metadata (default), overlay by video path, or a K column."""
    intrinsics = _camera_intrinsics_from_schema(schema, geometry["intrinsics_metadata_key"], geometry["video_key"])
    if "intrinsics_column" in geometry:
        if intrinsics is not None:
            raise ValueError(
                f"{where}: carries {geometry['intrinsics_metadata_key']!r} and an intrinsics_column is also configured."
            )
        if data is None or video_wh is None:
            raise ValueError(f"{where}: intrinsics_column needs the episode table and video size.")
        return _intrinsics_from_columns(data, geometry, video_wh, where=where)
    if overlay is not None:
        if intrinsics is not None:
            raise ValueError(
                f"{where}: carries {geometry['intrinsics_metadata_key']!r} and an intrinsics_overlay is also configured."
            )
        intrinsics = overlay.get(str(video_path)) if video_path else None
        if intrinsics is None:
            raise KeyError(f"{where}: intrinsics overlay {geometry['intrinsics_overlay']} has no entry for video {video_path!r}.")
        return intrinsics
    if intrinsics is None:
        raise KeyError(
            f"{where}: declares camera_geometry but schema metadata lacks "
            f"{geometry['intrinsics_metadata_key']!r}[{geometry['video_key']!r}]."
        )
    return intrinsics


def _modality_is_auto(modalities: dict[str, Any], name: str) -> bool:
    spec = modalities.get(name)
    if isinstance(spec, str):
        return spec == "auto"
    if isinstance(spec, dict):
        if "keys" in spec or "source_keys" in spec:
            keys = spec.get("keys", spec.get("source_keys"))
            return keys in (None, "", "auto", [])
        return spec.get("key", spec.get("source_key")) in (None, "", "auto")
    return False


def _feature_dtype(info: dict[str, Any], key: str) -> str:
    return str(info.get("features", {}).get(key, {}).get("dtype", "")).lower()


def _is_numeric_feature(info: dict[str, Any], key: str) -> bool:
    dtype = _feature_dtype(info, key)
    return dtype not in {"video", "image", "string", "str"}


def _feature_dim(info: dict[str, Any], key: str) -> int | None:
    shape = info.get("features", {}).get(key, {}).get("shape")
    if not shape:
        return None
    if isinstance(shape, int):
        return int(shape)
    if isinstance(shape, (list, tuple)) and len(shape) == 1:
        return int(shape[0])
    if isinstance(shape, (list, tuple)) and _is_numeric_feature(info, key):
        total = 1
        for dim in shape:
            total *= int(dim)
        return int(total)
    return None


def _feature_dims(info: dict[str, Any], keys: list[str]) -> int | None:
    total = 0
    for key in keys:
        dim = _feature_dim(info, key)
        if dim is None:
            return None
        total += int(dim)
    return total


def _pad_last_dim(x: torch.Tensor, target_dim: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    if target_dim is None:
        target_dim = int(x.shape[-1])
    if int(x.shape[-1]) > int(target_dim):
        raise ValueError(f"Cannot pad tensor with last dim {x.shape[-1]} to smaller target_dim={target_dim}")
    pad_dim = int(target_dim) - int(x.shape[-1])
    if pad_dim > 0:
        x = torch.nn.functional.pad(x, (0, pad_dim))
    mask = torch.zeros(int(target_dim), dtype=torch.bool, device=x.device)
    if pad_dim > 0:
        mask[-pad_dim:] = True
    return x, mask


def _safe_name(text: str) -> str:
    out = []
    for ch in str(text).strip("/"):
        out.append(ch if ch.isalnum() or ch in {"-", "_", "."} else "_")
    return "_".join("".join(out).split("/"))




def _safe_rel_path(text: str) -> str:
    parts = [_safe_name(part) for part in str(text).strip("/").split("/") if part.strip("/")]
    return "/".join(part for part in parts if part)


def _relative_remote_cache_path(remote_root: str | None) -> str:
    text = str(remote_root or "").strip()
    if "://" in text:
        location = text.split("://", 1)[1]
        bucket, separator, key = location.partition("/")
        text = key if separator else bucket
    elif ":" in text:
        location = text.split(":", 1)[1]
        _, _, key = location.partition("/")
        text = key if key.startswith(("private/sim/", "public/real/")) else location
    else:
        return _safe_rel_path(text)
    for prefix in ("private/sim/", "public/real/"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return _safe_rel_path(text)


def _format_template(
    template: str | None,
    *,
    name: str,
    path: str,
    remote: str | None = None,
    source: str | None = None,
    relative_remote: str | None = None,
    embodiment: str | None = None,
    **extra: Any,
) -> str | None:
    if template in (None, ""):
        return None
    clean_path = str(path).strip("/")
    clean_remote = _safe_rel_path(relative_remote or _relative_remote_cache_path(remote) or remote or "remote")
    values = {
        "name": _safe_name(name),
        "path": clean_path,
        "safe_path": _safe_name(clean_path),
        "remote": clean_remote,
        "relative_remote": clean_remote,
        "safe_remote": _safe_name(remote or clean_remote or "remote"),
        "source": _safe_name(source or remote or "source"),
        "embodiment": _safe_name(embodiment or "default"),
    }
    for key, value in extra.items():
        values[str(key)] = _safe_name(value) if value is not None else ""
    return str(template).format(**values)


def _weight_override_value(value: Any) -> tuple[float | None, bool | None]:
    if value is None:
        return None, None
    if isinstance(value, dict):
        weight = value.get("dataset_weight", value.get("weight"))
        distribute = value.get("distribute_weights")
        return (None if weight is None else float(weight), None if distribute is None else bool(distribute))
    return float(value), None


def _apply_weight_override(weight: float, distribute: bool, override: Any) -> tuple[float, bool]:
    new_weight, new_distribute = _weight_override_value(override)
    if new_weight is not None:
        weight = float(new_weight)
    if new_distribute is not None:
        distribute = bool(new_distribute)
    return float(weight), bool(distribute)


def _lookup_weight_override(overrides: Any, keys: list[Any] | tuple[Any, ...]) -> Any:
    if not isinstance(overrides, dict):
        return None
    for key in keys:
        if key is None:
            continue
        text = str(key)
        if text in overrides:
            return overrides[text]
        safe = _safe_name(text)
        if safe in overrides:
            return overrides[safe]
    return None


def _column_to_value_pylist(column: Any) -> torch.Tensor | list[Any]:
    """Python-object conversion of one column (the original path; the reference for the Arrow path)."""
    values = column.to_pylist()
    if not values:
        return torch.empty(0)
    first = values[0]
    if isinstance(first, str):
        return values
    arr = np.asarray(values)
    if arr.dtype == object:
        arr = np.stack(values)
    if arr.dtype.kind in {"U", "S", "O"}:
        return values
    if arr.dtype.kind == "f":
        arr = arr.astype(np.float32, copy=False)
    return torch.from_numpy(np.asarray(arr))


def _column_to_tensor_arrow(column: Any) -> torch.Tensor | None:
    """Arrow-native conversion of a null-free numeric column; nested lists must be non-empty and rectangular.

    Matches _column_to_value_pylist exactly: floats -> float32, bool -> bool, ints (<= 64-bit signed,
    <= 32-bit unsigned) -> int64, as np.asarray of Python scalars produces. Returns None for any other
    column (strings, structs, nulls, ragged/empty lists, uint64, ...), which keeps the Python-object path.
    """
    array = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    shape = [len(array)]  # [rows, *list widths]
    while pa.types.is_list(array.type) or pa.types.is_large_list(array.type) or pa.types.is_fixed_size_list(array.type):
        if array.null_count:
            return None
        if pa.types.is_fixed_size_list(array.type):
            width = int(array.type.list_size)
        else:
            bounds = pc.min_max(pc.list_value_length(array))
            width = bounds["min"].as_py()
            if width != bounds["max"].as_py():
                return None
        if not width:
            return None
        array = array.flatten()
        shape.append(width)
        if len(array) != math.prod(shape):
            raise RuntimeError(f"Flattened list column has {len(array)} values, expected shape {shape}.")
    if array.null_count:
        return None
    leaf = array.type
    if pa.types.is_floating(leaf):
        target = np.float32
    elif pa.types.is_boolean(leaf):
        target = np.bool_
    elif pa.types.is_signed_integer(leaf) or (pa.types.is_unsigned_integer(leaf) and leaf.bit_width <= 32):
        target = np.int64
    else:
        return None
    # astype copies, so the tensor owns writable memory rather than viewing the Arrow buffer.
    return torch.from_numpy(array.to_numpy(zero_copy_only=False).astype(target).reshape(shape))


def _table_to_tensors_pylist(table: Any) -> dict[str, torch.Tensor | list[Any]]:
    return {name: _column_to_value_pylist(table[name]) for name in table.column_names}


def _table_to_tensors(table: Any) -> dict[str, torch.Tensor | list[Any]]:
    out: dict[str, torch.Tensor | list[Any]] = {}
    for name in table.column_names:
        column = table[name]
        tensor = _column_to_tensor_arrow(column) if len(column) else None
        out[name] = tensor if tensor is not None else _column_to_value_pylist(column)
    return out


def _select_rows(data: dict[str, torch.Tensor | list[Any]], key: str, indices: list[int]) -> torch.Tensor | list[Any]:
    if key not in data:
        raise KeyError(f"Missing column {key!r}; available columns: {sorted(data.keys())}")
    value = data[key]
    if isinstance(value, torch.Tensor):
        return value[torch.as_tensor(indices, dtype=torch.long)]
    return [value[i] for i in indices]


def _as_feature_matrix(value: torch.Tensor, key: str) -> torch.Tensor:
    if value.ndim == 1:
        return value.unsqueeze(-1)
    if value.ndim > 2:
        return value.flatten(1)
    if value.ndim == 0:
        raise ValueError(f"Column {key!r} produced a scalar tensor; expected one value per frame.")
    return value


def _select_rows_concat(data: dict[str, torch.Tensor | list[Any]], keys: list[str], indices: list[int]) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for key in keys:
        selected = _select_rows(data, key, indices)
        if not isinstance(selected, torch.Tensor):
            raise TypeError(f"Column {key!r} is not numeric and cannot be used as state/action.")
        parts.append(_as_feature_matrix(selected, key))
    if not parts:
        raise ValueError("No feature keys configured for state/action.")
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


def _parquet_num_rows(data: dict[str, torch.Tensor | list[Any]]) -> int:
    lengths: list[int] = []
    for value in data.values():
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            lengths.append(int(value.shape[0]))
        elif isinstance(value, list):
            lengths.append(len(value))
    if not lengths:
        raise RuntimeError("Could not infer parquet row count from loaded episode columns.")
    return min(lengths)


CANONICAL_LAYOUT_DIMS = {
    "robot": 80,
}


def _canonical_adapter_dim(adapter: dict[str, Any]) -> int | None:
    if not isinstance(adapter, dict):
        return None
    dim = adapter.get("dim", adapter.get("target_dim"))
    if dim is not None:
        return int(dim)
    layout = adapter.get("layout")
    if layout is None:
        return None
    return CANONICAL_LAYOUT_DIMS.get(str(layout))


def _slice_last_dim(x: torch.Tensor, raw_slice: list[Any] | tuple[Any, ...] | None) -> torch.Tensor:
    x = _as_feature_matrix(x, "canonical")
    if raw_slice is None:
        return x
    if not isinstance(raw_slice, (list, tuple)) or len(raw_slice) != 2:
        raise ValueError(f"raw_slice must be [start, end], got {raw_slice!r}")
    start = raw_slice[0]
    end = raw_slice[1]
    start = None if start is None else int(start)
    end = None if end is None else int(end)
    return x[..., start:end]


def _select_feature(data: dict[str, torch.Tensor | list[Any]], key: str, indices: list[int], raw_slice: list[Any] | tuple[Any, ...] | None = None) -> torch.Tensor:
    value = _select_rows(data, key, indices)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Column {key!r} is not numeric and cannot be used by canonical_adapter.")
    return _slice_last_dim(value, raw_slice).to(torch.float32)


def _component_raw_slice(component: dict[str, Any], kind: str) -> list[Any] | tuple[Any, ...] | None:
    return component.get(f"{kind}_raw_slice") or component.get("raw_slice")


@dataclass(frozen=True)
class _URDFChainJoint:
    name: str
    kind: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]


def _urdf_vec3(value: str | None, default: str = "0 0 0") -> tuple[float, float, float]:
    parsed = np.fromstring(value or default, sep=" ", dtype=np.float64)
    if parsed.shape != (3,):
        raise ValueError(f"URDF vector must have exactly 3 values, got {value!r}")
    return tuple(float(item) for item in parsed)


@functools.lru_cache(maxsize=32)
def _load_urdf_chain(
    urdf_path: str,
    base_link: str,
    end_link: str,
) -> tuple[_URDFChainJoint, ...]:
    """Load the unique URDF joint chain once per worker process."""

    path = Path(urdf_path).expanduser().resolve(strict=True)
    root = ET.parse(path).getroot()
    by_child: dict[str, ET.Element] = {}
    for element in root.findall("joint"):
        child = element.find("child")
        if child is None or not child.get("link"):
            continue
        child_link = str(child.get("link"))
        if child_link in by_child:
            raise ValueError(f"URDF {path} has multiple parent joints for {child_link!r}")
        by_child[child_link] = element

    reverse_chain: list[ET.Element] = []
    current = str(end_link)
    visited: set[str] = set()
    while current != str(base_link):
        if current in visited:
            raise ValueError(f"URDF {path} contains a cycle while resolving {end_link!r}")
        visited.add(current)
        element = by_child.get(current)
        if element is None:
            raise ValueError(
                f"URDF {path} has no chain from {base_link!r} to {end_link!r}; "
                f"stopped at {current!r}"
            )
        reverse_chain.append(element)
        parent = element.find("parent")
        if parent is None or not parent.get("link"):
            raise ValueError(f"URDF joint {element.get('name')!r} is missing its parent link")
        current = str(parent.get("link"))

    chain: list[_URDFChainJoint] = []
    for element in reversed(reverse_chain):
        origin = element.find("origin")
        axis = element.find("axis")
        chain.append(
            _URDFChainJoint(
                name=str(element.get("name")),
                kind=str(element.get("type", "fixed")),
                xyz=_urdf_vec3(origin.get("xyz") if origin is not None else None),
                rpy=_urdf_vec3(origin.get("rpy") if origin is not None else None),
                axis=_urdf_vec3(
                    axis.get("xyz") if axis is not None else None,
                    default="1 0 0",
                ),
            )
        )
    return tuple(chain)


def _urdf_fk_xyz_rotvec(
    joint_values: torch.Tensor,
    fk: dict[str, Any],
) -> torch.Tensor:
    """Batched FK using URDF origin/axis semantics, returned as xyz+rotvec."""

    values = _as_feature_matrix(joint_values, "urdf_fk_joint_values").to(torch.float32)
    joint_names = tuple(str(name) for name in (fk.get("joint_names") or ()))
    if len(joint_names) != int(values.shape[-1]):
        raise ValueError(
            f"URDF FK joint_names has {len(joint_names)} entries but the source has "
            f"{values.shape[-1]} dimensions"
        )
    if len(set(joint_names)) != len(joint_names):
        raise ValueError("URDF FK joint_names must be unique")
    joint_scale = torch.as_tensor(
        fk.get("joint_scale", [1.0] * len(joint_names)),
        dtype=values.dtype,
        device=values.device,
    )
    joint_offset = torch.as_tensor(
        fk.get("joint_offset", [0.0] * len(joint_names)),
        dtype=values.dtype,
        device=values.device,
    )
    if joint_scale.shape != (len(joint_names),) or joint_offset.shape != (
        len(joint_names),
    ):
        raise ValueError(
            "URDF FK joint_scale and joint_offset must match joint_names; "
            f"got {tuple(joint_scale.shape)} and {tuple(joint_offset.shape)}"
        )
    values = values * joint_scale + joint_offset

    urdf_path = str(fk.get("urdf_path") or "")
    base_link = str(fk.get("base_link") or "")
    end_link = str(fk.get("end_link") or "")
    if not urdf_path or not base_link or not end_link:
        raise ValueError("URDF FK requires urdf_path, base_link, and end_link")
    chain = _load_urdf_chain(urdf_path, base_link, end_link)
    source_values = {name: values[..., index] for index, name in enumerate(joint_names)}
    defaults = {
        str(name): float(value)
        for name, value in (fk.get("default_joint_positions") or {}).items()
    }

    batch_shape = values.shape[:-1]
    dtype, device = values.dtype, values.device
    rotation = torch.eye(3, dtype=dtype, device=device).expand(*batch_shape, 3, 3).clone()
    translation = torch.zeros(*batch_shape, 3, dtype=dtype, device=device)
    for joint in chain:
        origin_xyz = torch.as_tensor(joint.xyz, dtype=dtype, device=device)
        origin_rpy = torch.as_tensor(joint.rpy, dtype=dtype, device=device)
        origin_rotation = _rotvec_to_matrix(_rpy_to_rotvec(origin_rpy))
        translation = translation + torch.einsum("...ij,j->...i", rotation, origin_xyz)
        rotation = rotation @ origin_rotation

        if joint.kind not in {"revolute", "continuous", "prismatic", "fixed"}:
            raise ValueError(f"Unsupported URDF joint type {joint.kind!r} for {joint.name!r}")
        if joint.kind == "fixed":
            continue
        if joint.name in source_values:
            position = source_values[joint.name]
        elif joint.name in defaults:
            position = torch.full(batch_shape, defaults[joint.name], dtype=dtype, device=device)
        else:
            raise ValueError(
                f"URDF chain joint {joint.name!r} is not mapped and has no default position"
            )
        axis = torch.as_tensor(joint.axis, dtype=dtype, device=device)
        if joint.kind == "prismatic":
            translation = translation + torch.einsum(
                "...ij,...j->...i", rotation, position[..., None] * axis
            )
        else:
            rotation = rotation @ _rotvec_to_matrix(position[..., None] * axis)

    return torch.cat([translation, _matrix_to_rotvec(rotation)], dim=-1)


def _normalize_quat(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _quat_to_rotvec_wxyz(q: torch.Tensor) -> torch.Tensor:
    q = _normalize_quat(q.to(torch.float32))
    sign = torch.where(q[..., :1] < 0, -1.0, 1.0)
    q = q * sign
    w = q[..., :1].clamp(-1.0, 1.0)
    xyz = q[..., 1:]
    sin_half = xyz.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, w)
    scale = torch.where(sin_half > 1e-8, angle / sin_half, 2.0 * torch.ones_like(sin_half))
    return xyz * scale


def _quat_to_rotvec_xyzw(q: torch.Tensor) -> torch.Tensor:
    return _quat_to_rotvec_wxyz(torch.cat([q[..., 3:4], q[..., :3]], dim=-1))


def _quat_conj_wxyz(q: torch.Tensor) -> torch.Tensor:
    q = _normalize_quat(q.to(torch.float32))
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def _quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = _normalize_quat(a.to(torch.float32))
    b = _normalize_quat(b.to(torch.float32))
    aw, ax, ay, az = a[..., 0:1], a[..., 1:2], a[..., 2:3], a[..., 3:4]
    bw, bx, by, bz = b[..., 0:1], b[..., 1:2], b[..., 2:3], b[..., 3:4]
    return _normalize_quat(
        torch.cat(
            [
                aw * bw - ax * bx - ay * by - az * bz,
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
            ],
            dim=-1,
        )
    )


def _rpy_to_rotvec(rpy: torch.Tensor) -> torch.Tensor:
    # Roll-pitch-yaw in XYZ convention, converted through quaternion.
    half = rpy.to(torch.float32) * 0.5
    cr, cp, cy = torch.cos(half[..., 0:1]), torch.cos(half[..., 1:2]), torch.cos(half[..., 2:3])
    sr, sp, sy = torch.sin(half[..., 0:1]), torch.sin(half[..., 1:2]), torch.sin(half[..., 2:3])
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return _quat_to_rotvec_wxyz(torch.cat([qw, qx, qy, qz], dim=-1))


def _pose_to_xyz_rotvec(value: torch.Tensor, pose_input: str) -> torch.Tensor:
    value = _as_feature_matrix(value, "pose").to(torch.float32)
    if pose_input == "xyz_rotvec":
        if value.shape[-1] != 6:
            raise ValueError(f"xyz_rotvec pose expects 6 dims, got {value.shape[-1]}")
        return value
    if pose_input == "xyz_quat_wxyz":
        if value.shape[-1] != 7:
            raise ValueError(f"xyz_quat_wxyz pose expects 7 dims, got {value.shape[-1]}")
        return torch.cat([value[..., :3], _quat_to_rotvec_wxyz(value[..., 3:7])], dim=-1)
    if pose_input == "xyz_quat_xyzw":
        if value.shape[-1] != 7:
            raise ValueError(f"xyz_quat_xyzw pose expects 7 dims, got {value.shape[-1]}")
        return torch.cat([value[..., :3], _quat_to_rotvec_xyzw(value[..., 3:7])], dim=-1)
    if pose_input in {"xyz_rpy", "delta_xyz_rpy"}:
        if value.shape[-1] != 6:
            raise ValueError(f"{pose_input} pose expects 6 dims, got {value.shape[-1]}")
        return torch.cat([value[..., :3], _rpy_to_rotvec(value[..., 3:6])], dim=-1)
    raise ValueError(f"Unsupported canonical_adapter pose_input={pose_input!r}")


def _pose_output_format(kind: str, adapter: dict[str, Any], component: dict[str, Any]) -> str:
    return str(
        component.get(f"{kind}_pose_output")
        or component.get("pose_output")
        or adapter.get(f"{kind}_pose_output")
        or adapter.get("pose_output")
        or "xyz_rotvec"
    )


def _rotvec_to_rot6d(rotvec: torch.Tensor) -> torch.Tensor:
    rotation = _rotvec_to_matrix(rotvec)
    return rotation[..., :, :2].transpose(-1, -2).reshape(*rotation.shape[:-2], 6)


def _rot6d_columns_to_matrix(rotation_6d: torch.Tensor) -> torch.Tensor:
    """Invert the compact wrist producer's two-column rotation encoding."""
    first, second = rotation_6d[..., :3], rotation_6d[..., 3:6]
    first = torch.nn.functional.normalize(first, dim=-1)
    second = second - (first * second).sum(dim=-1, keepdim=True) * first
    second = torch.nn.functional.normalize(second, dim=-1)
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


def _interpolate_xyz_rot6d_pose(
    current: torch.Tensor,
    future: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Interpolate camera-local xyz+rot6d poses at fractional source time."""
    xyz = torch.lerp(current[..., :3], future[..., :3], alpha)
    current_rotation = _rot6d_columns_to_matrix(current[..., 3:9])
    future_rotation = _rot6d_columns_to_matrix(future[..., 3:9])
    relative_rotation = current_rotation.transpose(-1, -2) @ future_rotation
    relative_rotvec = _matrix_to_rotvec(relative_rotation)
    rotation = current_rotation @ _rotvec_to_matrix(alpha * relative_rotvec)
    rotation_6d = rotation[..., :, :2].transpose(-1, -2).reshape(
        *rotation.shape[:-2], 6
    )
    return torch.cat((xyz, rotation_6d), dim=-1)


def _fractional_eef_action_delta(
    first_delta: torch.Tensor,
    second_delta: torch.Tensor,
    alpha_start: torch.Tensor,
    alpha_end: torch.Tensor,
    crosses_boundary: torch.Tensor,
) -> torch.Tensor:
    """Evaluate EEF-local SE(3) motion between two fractional source times."""
    first_translation = first_delta[..., :3]
    first_rotvec = first_delta[..., 3:6]
    second_translation = second_delta[..., :3]
    second_rotvec = second_delta[..., 3:6]

    start_rotation = _rotvec_to_matrix(alpha_start * first_rotvec)
    start_translation = alpha_start * first_translation

    same_rotation = _rotvec_to_matrix(alpha_end * first_rotvec)
    same_translation = alpha_end * first_translation

    first_rotation = _rotvec_to_matrix(first_rotvec)
    second_partial_rotation = _rotvec_to_matrix(alpha_end * second_rotvec)
    crossed_rotation = first_rotation @ second_partial_rotation
    crossed_translation = first_translation + torch.einsum(
        "...ij,...j->...i",
        first_rotation,
        alpha_end * second_translation,
    )

    crossed = crosses_boundary[..., None]
    end_rotation = torch.where(crossed[..., None], crossed_rotation, same_rotation)
    end_translation = torch.where(crossed, crossed_translation, same_translation)
    start_inverse_rotation = start_rotation.transpose(-1, -2)
    delta_translation = torch.einsum(
        "...ij,...j->...i",
        start_inverse_rotation,
        end_translation - start_translation,
    )
    delta_rotation = start_inverse_rotation @ end_rotation
    return torch.cat((delta_translation, _matrix_to_rotvec(delta_rotation)), dim=-1)


def _eef_local_translation_to_common(
    delta_xyz_rotvec: torch.Tensor,
    start_xyz_rot6d: torch.Tensor,
) -> torch.Tensor:
    """Express an EEF-local translation delta in the start observation frame.

    The compact wrist release stores translation and rotation as the relative
    transform ``inv(world_from_eef[t]) @ world_from_eef[t+1]``.  Its rotation
    is already the robot contract's EEF-local delta.  The translation must be
    left-multiplied by the absolute start EEF orientation to match the robot
    contract's common-frame translation delta.

    ``start_xyz_rot6d`` is camera/observation-relative in the compact release,
    because the exported Parquet intentionally does not retain camera world
    poses.  Consequently "common" here is the synchronized observation frame
    at the action start, not a recoverable fixed world frame.  This conversion
    is exact for the information present in the release and deliberately does
    not alter the local SO(3) rotation delta.
    """

    if delta_xyz_rotvec.shape[-1] != 6:
        raise ValueError(
            "EEF action conversion expects xyz+rotvec (6 dims), got "
            f"{delta_xyz_rotvec.shape[-1]}"
        )
    if start_xyz_rot6d.shape[-1] != 9:
        raise ValueError(
            "EEF action conversion expects start xyz+rot6d (9 dims), got "
            f"{start_xyz_rot6d.shape[-1]}"
        )
    start_rotation = _rot6d_columns_to_matrix(start_xyz_rot6d[..., 3:9])
    common_translation = torch.einsum(
        "...ij,...j->...i", start_rotation, delta_xyz_rotvec[..., :3]
    )
    return torch.cat((common_translation, delta_xyz_rotvec[..., 3:6]), dim=-1)


def _xyz_rot6d_to_xyz_rotvec(pose: torch.Tensor) -> torch.Tensor:
    if pose.shape[-1] != 9:
        raise ValueError(f"xyz+rot6d pose expects 9 dims, got {pose.shape[-1]}")
    rotation = _rot6d_columns_to_matrix(pose[..., 3:9])
    return torch.cat((pose[..., :3], _matrix_to_rotvec(rotation)), dim=-1)


def _format_xyz_rotvec_pose(pose: torch.Tensor, pose_output: str) -> torch.Tensor:
    pose_output = str(pose_output)
    if pose_output == "xyz_rotvec":
        return pose
    if pose_output == "xyz_rot6d":
        return torch.cat([pose[..., :3], _rotvec_to_rot6d(pose[..., 3:6])], dim=-1)
    raise ValueError(f"Unsupported canonical_adapter pose_output={pose_output!r}")


def _pose_xyz_quat_wxyz(value: torch.Tensor, pose_input: str) -> tuple[torch.Tensor, torch.Tensor]:
    value = _as_feature_matrix(value, "pose").to(torch.float32)
    if pose_input == "xyz_quat_wxyz":
        if value.shape[-1] != 7:
            raise ValueError(f"xyz_quat_wxyz pose expects 7 dims, got {value.shape[-1]}")
        return value[..., :3], _normalize_quat(value[..., 3:7])
    if pose_input == "xyz_quat_xyzw":
        if value.shape[-1] != 7:
            raise ValueError(f"xyz_quat_xyzw pose expects 7 dims, got {value.shape[-1]}")
        return value[..., :3], _normalize_quat(torch.cat([value[..., 6:7], value[..., 3:6]], dim=-1))
    raise ValueError(f"state-derived action requires quaternion pose input, got {pose_input!r}")


def _pose_delta_xyz_rotvec(current: torch.Tensor, future: torch.Tensor, pose_input: str) -> torch.Tensor:
    cur_xyz, cur_quat = _pose_xyz_quat_wxyz(current, pose_input)
    next_xyz, next_quat = _pose_xyz_quat_wxyz(future, pose_input)
    delta_quat = _quat_mul_wxyz(_quat_conj_wxyz(cur_quat), next_quat)
    return torch.cat([next_xyz - cur_xyz, _quat_to_rotvec_wxyz(delta_quat)], dim=-1)


def _skew_from_vector(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zero = torch.zeros_like(x)
    return torch.stack(
        [zero, -z, y, z, zero, -x, -y, x, zero],
        dim=-1,
    ).reshape(*v.shape[:-1], 3, 3)


def _rotvec_to_matrix(rotvec: torch.Tensor) -> torch.Tensor:
    rv = rotvec.to(torch.float32)
    theta = rv.norm(dim=-1, keepdim=True)
    axis = rv / theta.clamp_min(1e-8)
    k = _skew_from_vector(axis)
    eye = torch.eye(3, dtype=rv.dtype, device=rv.device).expand(*rv.shape[:-1], 3, 3)
    theta_m = theta.unsqueeze(-1)
    return eye + torch.sin(theta_m) * k + (1.0 - torch.cos(theta_m)) * (k @ k)


def _matrix_to_rotvec(rotation: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to axis-angle without collapsing pi turns.

    The trace/vee formula is singular at 180 degrees: the skew part is zero,
    so exact pi rotations were previously projected to a zero rotation vector.
    The quaternion branch implementation is well-conditioned both near zero
    and near pi and uses the same WXYZ convention as the rest of this loader.
    """
    r = rotation.to(torch.float32)
    return quaternion_to_axis_angle(matrix_to_quaternion(r))


def _rotation_matrix_from_config(value: Any, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if value is None:
        return torch.eye(3, dtype=dtype, device=device)
    if isinstance(value, dict):
        value = value.get("matrix", value.get("rotation", value.get("name", value.get("preset"))))
    if isinstance(value, str):
        name = value.strip().lower()
        presets = {
            "identity": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "opencv": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "ros_to_opencv": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            "robot_to_opencv": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            "z_up_to_opencv": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            "x_forward_y_left_z_up_to_opencv": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            "robot_y_left_to_opencv": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            "robot_y_right_to_opencv": [[0, 1, 0], [0, 0, -1], [1, 0, 0]],
            "opencv_to_ros": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
            "opencv_to_robot": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
            "opencv_to_robot_y_left": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
            "opencv_to_robot_y_right": [[0, 0, 1], [1, 0, 0], [0, -1, 0]],
            # EEF-local transforms. These matrices are source_ee_from_canonical_ee:
            # their columns are canonical OpenCV-EEF axes expressed in the source EEF frame.
            # Use the preset whose source EEF axis should become canonical +Z
            # (gripper/finger direction) before entering the network.
            "ee_source_x_to_canonical_z": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
            "ee_source_y_to_canonical_z": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
            "ee_source_z_to_canonical_z": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "ee_source_neg_x_to_canonical_z": [[0, 0, -1], [1, 0, 0], [0, -1, 0]],
            "ee_source_neg_y_to_canonical_z": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
            "ee_source_neg_z_to_canonical_z": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        }
        if name not in presets:
            raise ValueError(f"Unknown frame transform preset {value!r}")
        value = presets[name]
    mat = torch.as_tensor(value, dtype=dtype, device=device)
    if mat.shape != (3, 3):
        raise ValueError(f"frame transform matrix must be 3x3, got {tuple(mat.shape)}")
    return mat


def _merge_frame_transform(adapter: dict[str, Any], component: dict[str, Any], kind: str) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    for source in (
        adapter.get("frame_transform"),
        adapter.get(f"{kind}_frame_transform"),
        component.get("frame_transform"),
        component.get(f"{kind}_frame_transform"),
    ):
        if isinstance(source, dict):
            cfg.update(source)
    return cfg


def _pose_is_delta(kind: str, pose_input: str, adapter: dict[str, Any], component: dict[str, Any]) -> bool:
    semantic = _pose_semantics(kind, adapter, component)
    if semantic is not None:
        return semantic in {"delta", "relative", "velocity"}
    return kind == "action" and str(pose_input).startswith("delta_")


def _pose_semantics(kind: str, adapter: dict[str, Any], component: dict[str, Any]) -> str | None:
    semantic = (
        component.get(f"{kind}_pose_semantics")
        or component.get("pose_semantics")
        or adapter.get(f"{kind}_pose_semantics")
        or adapter.get("pose_semantics")
    )
    if semantic is not None:
        return str(semantic).strip().lower()
    return None


def _transform_xyz_rotvec_pose(pose: torch.Tensor, frame_transform: dict[str, Any], *, is_delta: bool) -> torch.Tensor:
    if not frame_transform:
        return pose
    dtype, device = pose.dtype, pose.device
    world_from_source = _rotation_matrix_from_config(
        frame_transform.get("world_from_source", frame_transform.get("canonical_world_from_source_world")),
        dtype=dtype,
        device=device,
    )
    canonical_ee_from_source_cfg = frame_transform.get(
        "canonical_ee_from_source_ee",
        frame_transform.get("canonical_local_from_source_local"),
    )
    if canonical_ee_from_source_cfg is not None:
        canonical_ee_from_source = _rotation_matrix_from_config(canonical_ee_from_source_cfg, dtype=dtype, device=device)
        source_ee_from_canonical = canonical_ee_from_source.transpose(-1, -2)
    else:
        source_ee_from_canonical = _rotation_matrix_from_config(
            frame_transform.get("source_ee_from_canonical_ee", frame_transform.get("source_local_from_canonical_local")),
            dtype=dtype,
            device=device,
        )
        canonical_ee_from_source = source_ee_from_canonical.transpose(-1, -2)

    xyz = pose[..., :3]
    rot = _rotvec_to_matrix(pose[..., 3:6])
    if is_delta:
        delta_frame = str(
            frame_transform.get(
                "delta_frame",
                frame_transform.get("action_delta_frame", frame_transform.get("delta_pose_frame", "world")),
            )
        ).lower()
        if delta_frame in {"eef_local", "ee_local", "local", "source_ee", "source_local"}:
            xyz_out = torch.einsum("ij,...j->...i", canonical_ee_from_source, xyz)
            rot_out = canonical_ee_from_source @ rot @ canonical_ee_from_source.transpose(-1, -2)
        else:
            xyz_out = torch.einsum("ij,...j->...i", world_from_source, xyz)
            rot_out = world_from_source @ rot @ world_from_source.transpose(-1, -2)
    else:
        xyz_out = torch.einsum("ij,...j->...i", world_from_source, xyz)
        rot_out = world_from_source @ rot @ source_ee_from_canonical
    return torch.cat([xyz_out, _matrix_to_rotvec(rot_out)], dim=-1)


def _pose_delta_from_transformed_xyz_rotvec(current_pose: torch.Tensor, future_pose: torch.Tensor) -> torch.Tensor:
    current_rot = _rotvec_to_matrix(current_pose[..., 3:6])
    future_rot = _rotvec_to_matrix(future_pose[..., 3:6])
    current_from_world = current_rot.transpose(-1, -2)
    delta_xyz_world = future_pose[..., :3] - current_pose[..., :3]
    delta_xyz_local = torch.einsum("...ij,...j->...i", current_from_world, delta_xyz_world)
    delta_rot = current_from_world @ future_rot
    return torch.cat([delta_xyz_local, _matrix_to_rotvec(delta_rot)], dim=-1)


def _pose_delta_world_from_transformed_xyz_rotvec(current_pose: torch.Tensor, future_pose: torch.Tensor) -> torch.Tensor:
    current_rot = _rotvec_to_matrix(current_pose[..., 3:6])
    future_rot = _rotvec_to_matrix(future_pose[..., 3:6])
    delta_xyz_world = future_pose[..., :3] - current_pose[..., :3]
    delta_rot = current_rot.transpose(-1, -2) @ future_rot
    return torch.cat([delta_xyz_world, _matrix_to_rotvec(delta_rot)], dim=-1)


def _assign_target(out: torch.Tensor, dim_mask: torch.Tensor, target_slice: list[Any] | tuple[Any, ...], values: torch.Tensor) -> None:
    if not isinstance(target_slice, (list, tuple)) or len(target_slice) != 2:
        raise ValueError(f"target_slice must be [start, end], got {target_slice!r}")
    start, end = int(target_slice[0]), int(target_slice[1])
    expected = end - start
    values = _as_feature_matrix(values, "target").to(out.dtype)
    if values.shape[-1] != expected:
        raise ValueError(f"target_slice {target_slice!r} expects {expected} dims, got {values.shape[-1]}")
    out[..., start:end] = values
    dim_mask[start:end] = False


def _adapter_columns(adapter: dict[str, Any] | None) -> list[str]:
    if not adapter:
        return []
    columns: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and value and value not in columns:
            columns.append(value)

    def visit(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key.endswith("_key"):
                    add(value)
                else:
                    visit(value)
        elif isinstance(obj, list):
            for item in obj:
                visit(item)

    visit(adapter)
    return columns


class VideoFrameError(ValueError):
    """A requested frame cannot be decoded within the timestamp tolerance."""


def _decode_mp4_lerobot(
    source: bytes | io.RawIOBase,
    timestamps: list[float],
    *,
    fps: float,
    tolerance_s: float = 0.02,
    backend: str | None = None,
) -> torch.Tensor:
    if not timestamps:
        return torch.empty(0, 3, 0, 0)
    query_ts = np.asarray(timestamps, dtype=np.float64)
    if not np.isfinite(query_ts).all() or (query_ts < 0.0).any():
        raise VideoFrameError(f"Video timestamps must be finite and non-negative: {timestamps}")

    if backend is None:
        from wam.datasets.lerobot.lerobot.datasets.video_utils import get_safe_default_codec

        requested_backend = get_safe_default_codec()
    else:
        requested_backend = str(backend).lower()
    if requested_backend == "torchcodec":
        from torchcodec.decoders import VideoDecoder

        t0 = time.perf_counter()
        frame_indices = [
            round(float(timestamp) * float(fps)) for timestamp in timestamps
        ]
        decoder = VideoDecoder(source, device="cpu", seek_mode="approximate")
        if min(frame_indices) < 0 or max(frame_indices) >= len(decoder):
            raise VideoFrameError(
                f"TorchCodec frame index out of range: requested={frame_indices} "
                f"video_frames={len(decoder)} timestamps={timestamps}"
            )
        frame_batch = decoder.get_frames_at(indices=frame_indices)
        decoded_ts = frame_batch.pts_seconds.numpy()
        errors = np.abs(decoded_ts - query_ts)
        worst = int(errors.argmax())
        if errors[worst] > tolerance_s:
            raise VideoFrameError(
                "TorchCodec timestamp mismatch: "
                f"requested={query_ts[worst]:.9f}s decoded={decoded_ts[worst]:.9f}s "
                f"error={errors[worst]:.9f}s tolerance={tolerance_s:.9f}s"
            )
        frames = frame_batch.data.to(torch.float32) / 255.0
        _profile_record(
            "video.decode",
            time.perf_counter() - t0,
            frames=len(timestamps),
            backend="torchcodec",
        )
        return frames
    if requested_backend != "pyav":
        raise ValueError(f"Unsupported video backend: {requested_backend!r}")

    t0 = time.perf_counter()
    import av

    _profile_record("video.import_av", time.perf_counter() - t0)
    t0 = time.perf_counter()
    container = av.open(source, mode="r")
    try:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        stream.codec_context.thread_count = 1
        first_ts = float(min(timestamps))
        seek_offset = int(first_ts / float(stream.time_base))
        container.seek(
            seek_offset, any_frame=False, backward=True, stream=stream
        )

        ordered_indices = np.argsort(query_ts, kind="stable").tolist()
        best_frames: list[np.ndarray | None] = [None] * len(timestamps)
        best_errors = np.full(len(timestamps), np.inf, dtype=np.float64)
        next_query = 0
        candidate_frames = 0
        previous_frame = None
        previous_ts = None
        for frame in container.decode(stream):
            ts = float(frame.pts * stream.time_base)
            if ts + tolerance_s < first_ts:
                previous_frame = frame
                previous_ts = ts
                continue
            candidate_frames += 1
            current_rgb = None
            previous_rgb = None
            while next_query < len(ordered_indices):
                index = ordered_indices[next_query]
                target_ts = query_ts[index]
                if ts < target_ts:
                    break
                if previous_ts is not None and abs(previous_ts - target_ts) <= abs(ts - target_ts):
                    if previous_rgb is None:
                        previous_rgb = previous_frame.to_ndarray(format="rgb24")
                    best_frames[index] = previous_rgb
                    best_errors[index] = abs(previous_ts - target_ts)
                else:
                    if current_rgb is None:
                        current_rgb = frame.to_ndarray(format="rgb24")
                    best_frames[index] = current_rgb
                    best_errors[index] = abs(ts - target_ts)
                next_query += 1
            previous_frame = frame
            previous_ts = ts
            if next_query == len(ordered_indices):
                break
    finally:
        container.close()

    if candidate_frames == 0:
        raise VideoFrameError(
            "PyAV decoded no frames within the requested timestamp range: "
            f"[{query_ts.min():.9f}, {query_ts.max():.9f}]s "
            f"tolerance={tolerance_s:.9f}s"
        )
    if next_query < len(ordered_indices):
        # Float32 timestamps may land just after the final frame's PTS.
        # Accept that nearest frame only within the requested time tolerance.
        remaining = ordered_indices[next_query:]
        remaining_errors = np.abs(previous_ts - query_ts[remaining])
        worst = int(remaining_errors.argmax())
        if remaining_errors[worst] > tolerance_s:
            raise VideoFrameError(
                "PyAV timestamp exceeds the last decoded frame: "
                f"requested={query_ts[remaining[worst]]:.9f}s "
                f"last_frame={previous_ts:.9f}s "
                f"tolerance={tolerance_s:.9f}s"
            )
        previous_rgb = previous_frame.to_ndarray(format="rgb24")
        for index in remaining:
            best_frames[index] = previous_rgb
            best_errors[index] = abs(previous_ts - query_ts[index])
    worst = int(best_errors.argmax())
    if best_errors[worst] > tolerance_s:
        raise VideoFrameError(
            "PyAV timestamp mismatch: "
            f"requested={query_ts[worst]:.9f}s error={best_errors[worst]:.9f}s "
            f"tolerance={tolerance_s:.9f}s"
        )
    arr = np.stack(best_frames, axis=0)
    frames = (
        torch.from_numpy(arr)
        .permute(0, 3, 1, 2)
        .to(torch.float32)
        / 255.0
    )
    _profile_record(
        "video.decode",
        time.perf_counter() - t0,
        frames=len(timestamps),
        loaded=candidate_frames,
        backend="pyav_direct",
    )
    return frames


def validate_independent_episode_videos(
    rows: Iterable[dict[str, Any]], *, video_keys: Iterable[str],
    dataset_name: str, remote_root: str,
) -> int:
    """Validate every episode before subset selection; never read video payloads."""
    owners: dict[str, int] = {}
    episode_ids: set[int] = set()
    for row in rows:
        episode = int(row["episode_index"])
        context = f"Dataset {dataset_name} episode={episode}"
        if episode in episode_ids:
            raise ValueError(f"{context}: duplicate episode ID in path index")
        episode_ids.add(episode)
        offsets = row.get("video_timestamp_offsets", {})
        if not isinstance(offsets, dict):
            raise TypeError(f"{context}: video_timestamp_offsets must be a mapping")
        if float(row.get("start_frame", 0)) != 0 or any(float(v) != 0 for v in offsets.values()):
            raise ValueError(f"{context}: independent episode videos require zero start_frame and video offsets")
        paths = row.get("video_paths")
        if not isinstance(paths, dict):
            raise ValueError(f"{context}: video_paths must contain every configured camera")
        missing = [key for key in video_keys if not paths.get(key)]
        if missing:
            raise ValueError(f"{context}: missing video paths for {missing}")
        for key, path in paths.items():
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"{context}: invalid video path for {key}: {path!r}")
            remote = path if _is_petrel_absolute_path(path) else petrel_join(remote_root, path)
            # The storage alias does not change the bucket/object identity.
            identity = remote.split("s3://", 1)[-1]
            previous = owners.setdefault(identity, episode)
            if previous != episode:
                raise ValueError(
                    f"{context}: shared video carrier with episode={previous} "
                    f"video_key={key} path={path}; each episode requires independent videos"
                )
    if not episode_ids:
        raise ValueError(f"Dataset {dataset_name}: empty episode video index")
    return len(episode_ids)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    remote_root: str
    conf_path: str = PETRELOSS_CONF
    stats_path: str | None = "dataset_stats.json"
    local_stats_path: str | None = None
    local_meta_dir: str | None = None
    path_index_dir: str | None = None
    require_frame_filter: bool = False
    require_independent_episode_videos: bool = False
    local_data_dir: str | None = None
    require_local_data: bool = False
    # Episode videos are local absolute files (path_index video_paths); decoded from disk, never via Petrel.
    local_videos: bool = False
    local_text_embedding_cache_dir: str | None = None
    text_embedding_cache_naming: str = "prompt_sha256"
    context_len: int = 128
    text_encoder_id: str = "wan22ti2v5b"
    prompt_template: str = DEFAULT_PROMPT
    task_index_authority: str = "parquet"
    slow_motion_factor: float = 1.0
    action_gripper_loss_weight: float = 1.0
    action_loss_normalization: str = "legacy_per_sample"
    modalities: dict[str, Any] | None = None
    canonical_adapter: dict[str, Any] | None = None
    format_version: int | None = None
    embodiment: str = "default"
    control_schema: str | None = None
    stats_group: str | None = None
    dataset_weight: float = 1.0
    distribute_weights: bool = False
    action_target_dim: int | None = None
    state_target_dim: int | None = None
    source_name: str | None = None
    segment_action_text: bool = False
    group_id: int = 0


def _action_mode(adapter: dict[str, Any]) -> str:
    """Delta uses the legacy adjacent-step path; relative reads stored H32 chunks."""
    mode = adapter.get("action_mode", "delta")
    if mode not in {"delta", "relative"}:
        raise ValueError(f"Unsupported action_mode={mode!r}; expected delta or relative")
    if "action_source" in adapter:
        raise ValueError("action_source is no longer configurable; the loader reads stored chunks")
    if adapter.get("action_pose_semantics") == "frozen_ego_chunk_start":
        raise ValueError("Use action_mode: relative for frozen-camera chunks")
    return mode


class PetrelLeRobotDataset(torch.utils.data.Dataset):
    """Map-style remote reader for one LeRobot v2.1/v3.0-style dataset."""

    def __init__(
        self,
        spec: DatasetSpec,
        *,
        episodes: list[int] | None = None,
        num_frames: int = 33,
        action_size: int | None = None,
        global_sample_stride: int = 1,
        path_index: list[dict[str, Any]] | None = None,
        use_path_index_cache: bool = True,
    ):
        self.spec = spec
        self._client: PetrelClient | None = None
        self.name = spec.name
        self.prompt_template = spec.prompt_template
        self.task_index_authority = str(spec.task_index_authority)
        if self.task_index_authority not in {"parquet", "episode_metadata"}:
            raise ValueError(
                f"Dataset {self.name} has unsupported task_index_authority="
                f"{self.task_index_authority!r}; use 'parquet' or 'episode_metadata'."
            )
        self.slow_motion_factor = float(spec.slow_motion_factor)
        self.remote_root = spec.remote_root.rstrip("/")
        self.modalities = spec.modalities or {}
        self.canonical_adapter = spec.canonical_adapter or {}
        _action_mode(self.canonical_adapter)
        self.action_translation_frame = str(
            self.canonical_adapter.get("action_translation_frame", "source")
        ).strip().lower()
        if self.action_translation_frame not in {
            "source",
            "source_eef_local",
            "start_observation_common",
        }:
            raise ValueError(
                f"Dataset {self.name} has unsupported action_translation_frame="
                f"{self.action_translation_frame!r}."
            )
        self.action_loss_normalization = str(
            spec.action_loss_normalization
        ).strip().lower()
        if self.action_loss_normalization not in {
            "legacy_per_sample",
            "weighted_valid_cells",
        }:
            raise ValueError(
                f"Dataset {self.name} has unsupported action_loss_normalization="
                f"{self.action_loss_normalization!r}."
            )
        if (
            self.action_translation_frame == "start_observation_common"
            and self.canonical_adapter.get("source_layout")
            != "wrist_only_compact_v1"
        ):
            raise ValueError(
                f"Dataset {self.name} start_observation_common action conversion "
                "requires source_layout=wrist_only_compact_v1."
            )
        video_cfg = self.modalities.get("video")
        if isinstance(video_cfg, dict):
            self.video_timestamp_source = str(
                video_cfg.get("timestamp_source", "timestamp")
            ).strip().lower()
        else:
            self.video_timestamp_source = "timestamp"
        if self.video_timestamp_source not in {"timestamp", "frame_index"}:
            raise ValueError(
                f"Dataset {self.name} has unsupported video timestamp_source="
                f"{self.video_timestamp_source!r}; use 'timestamp' or 'frame_index'."
            )
        self.canonical_dim = _canonical_adapter_dim(self.canonical_adapter)
        self.use_canonical_adapter = self.canonical_dim is not None
        self.state_keys = _modality_keys(self.modalities, "state", "observation.state")
        self.action_keys = _modality_keys(self.modalities, "action", "action")
        self.state_keys_config = list(self.state_keys)
        self.action_keys_config = list(self.action_keys)
        self.state_key = self.state_keys[0]
        self.action_key = self.action_keys[0]
        self.timestamp_key = _modality_key(self.modalities, "timestamp", "timestamp")
        self.frame_index_key = _modality_key(self.modalities, "frame_index", "frame_index")
        self.task_index_key = _modality_key(self.modalities, "task_index", "task_index")
        self.video_key = _modality_key(self.modalities, "video", "")
        self.video_keys_config = _modality_keys(self.modalities, "video", "")
        self.camera_types = _parse_camera_types_config(self.modalities, self.name)
        self.camera_geometry = _parse_camera_geometry_config(self.modalities, self.name)
        self.camera_intrinsics_overlay = (
            _load_camera_intrinsics_overlay(
                self.camera_geometry["intrinsics_overlay"], self.camera_geometry["video_key"], self.name
            )
            if self.camera_geometry is not None and "intrinsics_overlay" in self.camera_geometry
            else None
        )
        self.num_frames_per_sample = int(num_frames)
        self.action_size = int(action_size if action_size is not None else num_frames - 1)
        self.global_sample_stride = int(global_sample_stride)
        if self.slow_motion_factor < 1.0:
            raise ValueError(
                f"Dataset {self.name} slow_motion_factor must be >= 1.0, "
                f"got {self.slow_motion_factor}."
            )
        if self.slow_motion_factor != 1.0:
            if self.global_sample_stride != 1:
                raise ValueError(
                    f"Dataset {self.name} slow motion requires global_sample_stride=1, "
                    f"got {self.global_sample_stride}."
                )
            if self.canonical_adapter.get("source_layout") != "wrist_only_compact_v1":
                raise ValueError(
                    f"Dataset {self.name} slow motion currently requires "
                    "canonical_adapter.source_layout=wrist_only_compact_v1."
                )
        self._v3_data_file_range_cache: dict[int, tuple[int, int] | None] = {}
        self._v3_data_file_range_cache_max = 1024
        self.use_path_index_cache = bool(use_path_index_cache)
        self._loaded_path_index_dir: Path | None = None
        self.frame_filter_clean_segments: dict[int, tuple[tuple[int, int], ...]] = {}
        # Optional half-open ranges of *training-window starts*.  Unlike
        # clean_segments these are tied to a concrete window contract and may
        # exclude actionless/static windows inside an otherwise clean episode.
        self.frame_filter_valid_start_ranges: dict[
            int, tuple[tuple[int, int], ...]
        ] = {}
        self.frame_filter_valid_start_windows: dict[
            int, dict[str, int | float]
        ] = {}
        self.frame_filter_path: Path | None = None
        self.require_frame_filter = bool(spec.require_frame_filter)

        t0 = time.perf_counter()
        self.info = self._read_json("meta/info.json")
        self.info = _shape_tuple_inplace(self.info)
        self.format_major = self._detect_format_major()
        available_video_keys = [key for key, ft in self.info.get("features", {}).items() if ft.get("dtype") == "video"]
        configured_video_keys = [key for key in self.video_keys_config if key]
        if configured_video_keys:
            missing_video_keys = [key for key in configured_video_keys if key not in available_video_keys]
            if missing_video_keys:
                raise KeyError(
                    f"Dataset {self.name} configured video keys not found in meta/info.json: "
                    f"missing={missing_video_keys}, available={available_video_keys}"
                )
            self.video_keys = configured_video_keys
        else:
            self.video_keys = available_video_keys
        if not self.video_key and self.video_keys:
            self.video_key = self.video_keys[0]
        self.fps = float(self.info.get("fps", 30.0))
        self.chunks_size = int(self.info.get("chunks_size", 1000))
        self._resolve_feature_keys()
        self.state_dim = _feature_dims(self.info, self.state_keys)
        self.action_dim = _feature_dims(self.info, self.action_keys)
        camera_contract = self.info.get("relative_chunk_contract", self.info.get("camera_chunk_contract", {}))
        if (camera_contract.get("action_semantics") in {"wam.frozen_ego_chunk_start/v1", "wam.source_reference_chunk_start/v1"}
                and not self._uses_frozen_camera_chunks()):
            raise ValueError("Stored frozen-camera chunks require action_mode: relative")
        if self._uses_frozen_camera_chunks():
            if self.canonical_adapter.get('relative_action_transform') not in (None, 'per_frame_camera', 'eef_local'):
                raise ValueError('Unknown explicit relative action transform')
            from wam.datasets.frozen_ego_action import validate_relative_contract
            validate_relative_contract(
                self.info, self.canonical_adapter, fps=self.fps,
                slow_motion_factor=self.slow_motion_factor, action_size=self.action_size,
                global_sample_stride=self.global_sample_stride, action_key=self.action_key,
            )
            self.action_dim = 14
        if self.use_canonical_adapter:
            self.state_target_dim = int(self.canonical_dim)
            self.action_target_dim = int(self.canonical_dim)
        else:
            self.state_target_dim = int(spec.state_target_dim) if spec.state_target_dim is not None else self.state_dim
            self.action_target_dim = int(spec.action_target_dim) if spec.action_target_dim is not None else self.action_dim
        _profile_record(
            "dataset.read_info",
            time.perf_counter() - t0,
            dataset=self.name,
            version=self.info.get("codebase_version"),
            format_major=self.format_major,
            state_key="+".join(self.state_keys),
            action_key="+".join(self.action_keys),
        )
        t0 = time.perf_counter()
        self.tasks = self._read_tasks()
        self.task_to_index = {task: task_index for task_index, task in self.tasks.items()}
        _profile_record("dataset.read_tasks", time.perf_counter() - t0, dataset=self.name, count=len(self.tasks))
        self.segment_action_text_enabled = self._should_use_segment_action_text()
        self.subtask_action_segments: dict[int, tuple[tuple[int, int, str], ...]] = {}

        loaded_path_index = path_index if path_index is not None else self._load_local_path_index()
        if loaded_path_index is not None:
            self._apply_path_index(loaded_path_index, episodes=episodes)
            self._validate_required_frame_filter()
            self._load_subtask_action_segments()
            _profile_record("dataset.path_index_hit", 0.0, dataset=self.name)
            return

        # A local LeRobot dataset can build its path index from meta/episodes.jsonl.
        # The separate frame filter still controls which training windows are admissible.
        if self.require_frame_filter and not (
            Path(self.remote_root).is_absolute()
            and any(path.is_file() for path in self._frame_filter_paths())
        ):
            candidates = ", ".join(str(path) for path in self._path_index_paths())
            raise FileNotFoundError(
                f"Dataset {self.name} requires the precomputed filtered path index, "
                f"but path_index.jsonl was not loaded. candidates=[{candidates}]"
            )

        t0 = time.perf_counter()
        self.episodes_dict = self._read_episodes()
        _profile_record("dataset.read_episodes", time.perf_counter() - t0, dataset=self.name, count=len(self.episodes_dict))

        path_index = self.export_path_index()
        self._write_local_path_index(path_index)
        self._apply_path_index(path_index, episodes=episodes)
        self._validate_required_frame_filter()
        self._load_subtask_action_segments()

    def _path_index_paths(self) -> list[Path]:
        if not self.use_path_index_cache or not self.spec.path_index_dir:
            return []
        return [path / "path_index.jsonl" for path in _local_path_candidates(self.spec.path_index_dir)]

    def _path_index_path(self) -> Path | None:
        paths = self._path_index_paths()
        return paths[0] if paths else None

    def _path_index_row_is_usable(self, row: dict[str, Any]) -> bool:
        if "episode_index" not in row:
            return False
        if "frame_count" not in row and "length" not in row:
            return False
        if not row.get("data_path"):
            return False
        video_paths = row.get("video_paths")
        if self.video_keys and not isinstance(video_paths, dict):
            return False
        return all(key in video_paths for key in self.video_keys)

    def _load_local_path_index(self) -> list[dict[str, Any]] | None:
        for cache_path in self._path_index_paths():
            if not _is_file_accessible(cache_path):
                continue
            rows: list[dict[str, Any]] = []
            try:
                with cache_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if not isinstance(row, dict) or not self._path_index_row_is_usable(row):
                            return None
                        rows.append(row)
            except Exception:
                continue
            self._loaded_path_index_dir = cache_path.parent
            return rows or None
        return None

    def _frame_filter_paths(self) -> list[Path]:
        roots: list[Path] = []
        if self._loaded_path_index_dir is not None:
            roots.append(self._loaded_path_index_dir)
        roots.extend(path.parent for path in self._path_index_paths())
        out: list[Path] = []
        seen: set[str] = set()
        for root in roots:
            for name in FRAME_FILTER_FILENAMES:
                path = root / name
                key = str(path)
                if key in seen:
                    continue
                seen.add(key)
                out.append(path)
        return out

    def _validate_required_frame_filter(self) -> None:
        if not self.require_frame_filter:
            return
        if self.frame_filter_path is None:
            candidates = ", ".join(str(path) for path in self._frame_filter_paths())
            raise FileNotFoundError(
                f"Dataset {self.name} requires a frame filter from path_index_new, "
                f"but none was loaded. candidates=[{candidates}]"
            )
        # An intentionally empty sidecar means that the whole leaf dataset was
        # rejected by filtering.  The loader already maps that case to zero
        # valid starts.  A *partially* populated sidecar must cover every
        # selected episode, otherwise omitted episodes would silently fall
        # back to their unfiltered full ranges.
        missing_episodes = []
        if self.frame_filter_clean_segments:
            missing_episodes = sorted(
                set(map(int, self.selected_episodes))
                - set(map(int, self.frame_filter_clean_segments))
            )
        if missing_episodes:
            preview = missing_episodes[:8]
            raise ValueError(
                f"Dataset {self.name} frame filter is incomplete: "
                f"missing {len(missing_episodes)}/{len(self.selected_episodes)} selected episodes "
                f"in {self.frame_filter_path}; first={preview}"
            )
        if self.frame_filter_valid_start_ranges:
            missing_start_ranges = sorted(
                set(map(int, self.selected_episodes))
                - set(map(int, self.frame_filter_valid_start_ranges))
            )
            if missing_start_ranges:
                raise ValueError(
                    f"Dataset {self.name} valid-start filter is incomplete: "
                    f"missing {len(missing_start_ranges)}/{len(self.selected_episodes)} "
                    f"selected episodes in {self.frame_filter_path}; "
                    f"first={missing_start_ranges[:8]}"
                )
            missing_window_contract = sorted(
                set(map(int, self.frame_filter_valid_start_ranges))
                - set(map(int, self.frame_filter_valid_start_windows))
            )
            if missing_window_contract:
                raise ValueError(
                    f"Dataset {self.name} valid-start ranges lack their window "
                    f"contract in {self.frame_filter_path}; "
                    f"first={missing_window_contract[:8]}"
                )
            incompatible = []
            for episode_index, window in self.frame_filter_valid_start_windows.items():
                physical_span = int(window.get("physical_window_span", -1))
                if physical_span != int(self.max_delta_index):
                    incompatible.append((int(episode_index), physical_span))
            if incompatible:
                raise ValueError(
                    f"Dataset {self.name} valid-start ranges were generated for "
                    f"a different physical window span than {self.max_delta_index}; "
                    f"first={incompatible[:8]}. Recompute valid_start_ranges from "
                    "clean_segments for this training window."
                )

    @staticmethod
    def _normalize_clean_segments(raw_segments: Any, episode_len: int) -> tuple[tuple[int, int], ...]:
        length = max(0, int(episode_len))
        if raw_segments in (None, ""):
            return ((0, length),) if length > 0 else tuple()
        if not isinstance(raw_segments, (list, tuple)):
            return ((0, length),) if length > 0 else tuple()

        segments: list[tuple[int, int]] = []
        for segment in raw_segments:
            if not isinstance(segment, (list, tuple)) or len(segment) != 2:
                continue
            start = max(0, min(length, int(segment[0])))
            end = max(0, min(length, int(segment[1])))
            if end > start:
                segments.append((start, end))
        if not segments:
            return tuple()
        segments.sort()

        merged: list[tuple[int, int]] = []
        for start, end in segments:
            if not merged or start > merged[-1][1]:
                merged.append((start, end))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        return tuple(merged)

    def _load_local_frame_filter(self) -> None:
        self.frame_filter_clean_segments = {}
        self.frame_filter_valid_start_ranges = {}
        self.frame_filter_valid_start_windows = {}
        self.frame_filter_path = None
        for filter_path in self._frame_filter_paths():
            if not _is_file_accessible(filter_path):
                continue
            loaded: dict[int, tuple[tuple[int, int], ...]] = {}
            loaded_starts: dict[int, tuple[tuple[int, int], ...]] = {}
            loaded_windows: dict[int, dict[str, int | float]] = {}
            try:
                with filter_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if not isinstance(row, dict) or "episode_index" not in row:
                            continue
                        episode_index = int(row["episode_index"])
                        episode = self.episodes_dict.get(episode_index)
                        if episode is None:
                            continue
                        episode_len = int(episode["length"])
                        segments = self._normalize_clean_segments(row.get("clean_segments"), episode_len)
                        loaded[episode_index] = segments
                        if "valid_start_ranges" in row:
                            loaded_starts[episode_index] = self._normalize_clean_segments(
                                row.get("valid_start_ranges"), episode_len
                            )
                            raw_window = row.get("valid_start_window")
                            if isinstance(raw_window, dict):
                                loaded_windows[episode_index] = {
                                    str(key): (
                                        int(value)
                                        if isinstance(value, int)
                                        else float(value)
                                    )
                                    for key, value in raw_window.items()
                                    if isinstance(value, (int, float))
                                    and not isinstance(value, bool)
                                }
            except Exception:
                continue
            self.frame_filter_clean_segments = loaded
            self.frame_filter_valid_start_ranges = loaded_starts
            self.frame_filter_valid_start_windows = loaded_windows
            self.frame_filter_path = filter_path
            _profile_record(
                "dataset.frame_filter_hit",
                0.0,
                dataset=self.name,
                path=str(filter_path),
                episodes=len(loaded),
            )
            return

    def _write_local_path_index(self, rows: list[dict[str, Any]]) -> None:
        for cache_path in self._path_index_paths():
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    "w",
                    encoding="utf-8",
                    dir=cache_path.parent,
                    prefix=cache_path.name + ".tmp.",
                    delete=False,
                ) as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    tmp_path = Path(handle.name)
                tmp_path.replace(cache_path)
                _profile_record("dataset.path_index_write", 0.0, dataset=self.name, path=str(cache_path), episodes=len(rows))
                return
            except Exception:
                continue

    def _apply_path_index(self, rows: list[dict[str, Any]], *, episodes: list[int] | None = None) -> None:
        if self.spec.require_independent_episode_videos:
            validate_independent_episode_videos(
                rows, video_keys=self.video_keys, dataset_name=self.name,
                remote_root=self.remote_root,
            )
        episodes_dict: dict[int, dict[str, Any]] = {}
        for row in rows:
            episode_index = int(row["episode_index"])
            item: dict[str, Any] = {
                "episode_index": episode_index,
                "length": int(row.get("frame_count", row.get("length"))),
                "data_path": str(row["data_path"]),
                "video_paths": {str(key): str(value) for key, value in dict(row.get("video_paths") or {}).items()},
            }
            for key in (
                "task_index",
                "data_from_index",
                "data_to_index",
                "data_file_ordinal",
                "data_row_group",
                "start_frame",
                "source_episode_index",
                "source_start_frame",
            ):
                if key in row:
                    item[key] = int(row[key])
            if row.get("source_locator"):
                item["source_locator"] = row["source_locator"]
            if isinstance(row.get("video_timestamp_offsets"), dict):
                item["video_timestamp_offsets"] = {
                    str(key): float(value) for key, value in row["video_timestamp_offsets"].items()
                }
            episodes_dict[episode_index] = item
        self.episodes_dict = episodes_dict
        self.selected_episodes = list(episodes) if episodes is not None else sorted(self.episodes_dict)
        self.episode_lengths = [int(self.episodes_dict[ep]["length"]) for ep in self.selected_episodes]
        self.cumulative_lengths = np.cumsum(self.episode_lengths).tolist()
        self.trajectory_ids = np.asarray(self.selected_episodes, dtype=np.int64)
        self.trajectory_lengths = np.asarray(self.episode_lengths, dtype=np.int64)
        # ``action_size`` actions require their right endpoint, so an H32
        # action window spans 32 logical steps.  Slow-motion wrist data maps
        # those logical steps to fractional source time (H32/slow2 -> 16 raw
        # frame transitions).  This single physical span is shared by start
        # eligibility and clean-segment clipping.
        self.max_delta_index = self._physical_window_span()
        self._load_local_frame_filter()

    def _physical_window_span(self) -> int:
        logical_span = max(self.num_frames_per_sample - 1, self.action_size)
        return int(math.ceil(logical_span / self.slow_motion_factor)) * int(
            self.global_sample_stride
        )

    def source_episode_index(self, episode_index: int) -> int:
        episode = self.episodes_dict.get(int(episode_index))
        if isinstance(episode, dict) and "source_episode_index" in episode:
            return int(episode["source_episode_index"])
        return int(episode_index)

    def episode_start_frame(self, episode_index: int) -> int:
        episode = self.episodes_dict.get(int(episode_index))
        if isinstance(episode, dict):
            return max(0, int(episode.get("start_frame", 0) or 0))
        return 0

    def source_frame_index(self, episode_index: int, frame_idx: int) -> int:
        return self.episode_start_frame(int(episode_index)) + int(frame_idx)

    def source_frame_indices(self, episode_index: int, frame_indices: list[int] | torch.Tensor) -> list[int]:
        start = self.episode_start_frame(int(episode_index))
        if isinstance(frame_indices, torch.Tensor):
            values = frame_indices.detach().to(device="cpu", dtype=torch.long).tolist()
        else:
            values = list(frame_indices)
        return [start + int(value) for value in values]

    def _should_use_segment_action_text(self) -> bool:
        """Per-segment instructions from meta/episodes_lang_mem.jsonl, for datasets that set the flag."""
        return bool(self.spec.segment_action_text)

    def _load_subtask_action_segments(self) -> None:
        self.subtask_action_segments = {}
        if not bool(getattr(self, "segment_action_text_enabled", False)):
            return
        try:
            records = self._read_jsonl("meta/episodes_lang_mem.jsonl")
        except FileNotFoundError:
            return
        except Exception:
            return

        loaded: dict[int, tuple[tuple[int, int, str], ...]] = {}
        for row in records:
            if not isinstance(row, dict) or "episode_index" not in row:
                continue
            segments: list[tuple[int, int, str]] = []
            for segment in row.get("action_config") or []:
                if not isinstance(segment, dict):
                    continue
                text = str(segment.get("action_text") or "").strip()
                if not text:
                    continue
                try:
                    start = int(segment.get("start_frame"))
                    end = int(segment.get("end_frame"))
                except Exception:
                    continue
                if end > start:
                    segments.append((start, end, text))
            if segments:
                segments.sort(key=lambda item: (item[0], item[1]))
                loaded[int(row["episode_index"])] = tuple(segments)
        self.subtask_action_segments = loaded
        _profile_record(
            "dataset.subtask_action_segments",
            0.0,
            dataset=self.name,
            episodes=len(loaded),
        )

    def _subtask_segments_for_episode(self, episode_index: int) -> tuple[tuple[int, int, str], ...]:
        if not self.subtask_action_segments:
            return tuple()
        source_episode = self.source_episode_index(int(episode_index))
        return self.subtask_action_segments.get(int(source_episode), tuple())

    def _subtask_for_source_frame(self, episode_index: int, source_frame_idx: int) -> tuple[int, int, str] | None:
        segments = self._subtask_segments_for_episode(int(episode_index))
        if not segments:
            return None
        frame = int(source_frame_idx)
        for start, end, text in segments:
            if start <= frame < end:
                return start, end, text
        return None

    def _valid_start_intervals_for_episode(
        self,
        episode_index: int,
        episode_len: int,
        allow_padding_at_end: bool = False,
        *,
        extra_span: int = 0,
        apply_valid_start_filter: bool = True,
    ) -> tuple[tuple[int, int], ...]:
        episode_len = max(0, int(episode_len))
        if episode_len <= 0:
            return tuple()
        if self.frame_filter_path is not None and not self.frame_filter_clean_segments:
            return tuple()

        segments = self._subtask_segments_for_episode(int(episode_index))
        has_frame_filter = int(episode_index) in self.frame_filter_clean_segments
        has_valid_start_filter = (
            apply_valid_start_filter
            and int(episode_index)
            in getattr(self, "frame_filter_valid_start_ranges", {})
        )
        required_delta = (
            0 if allow_padding_at_end else int(self.max_delta_index)
        ) + max(0, int(extra_span))
        if not segments and not has_frame_filter and not has_valid_start_filter:
            max_start = episode_len - 1 - required_delta
            return ((0, int(max_start)),) if max_start >= 0 else tuple()

        source_start = self.episode_start_frame(int(episode_index))
        if segments:
            task_intervals = [
                (
                    max(0, int(seg_start) - source_start),
                    min(episode_len, int(seg_end) - source_start),
                )
                for seg_start, seg_end, _ in segments
            ]
        else:
            task_intervals = [(0, episode_len)]

        clean_segments = self.clean_segments_for_episode(int(episode_index), episode_len)
        intervals: list[tuple[int, int]] = []
        for task_start, task_end in task_intervals:
            for clean_start, clean_end in clean_segments:
                local_start = max(int(task_start), int(clean_start))
                local_end = min(int(task_end), int(clean_end))
                max_start = local_end - 1 - required_delta
                if max_start >= local_start:
                    intervals.append((local_start, max_start))
        if has_valid_start_filter:
            # valid_start_ranges are half-open ranges of starts that already
            # satisfy the production action-validity/motion policy for one
            # model window.  A block sampler additionally requires every
            # shifted start through ``extra_span`` to remain in the same
            # contiguous valid-start range.
            active_intervals: list[tuple[int, int]] = []
            valid_ranges = getattr(self, "frame_filter_valid_start_ranges", {})[
                int(episode_index)
            ]
            for interval_start, interval_end in intervals:
                for valid_start, valid_end in valid_ranges:
                    start = max(int(interval_start), int(valid_start))
                    end = min(
                        int(interval_end),
                        int(valid_end) - 1 - max(0, int(extra_span)),
                    )
                    if end >= start:
                        active_intervals.append((start, end))
            intervals = active_intervals
        return tuple(intervals)

    def _window_segment_end(
        self,
        episode_index: int,
        episode_len: int,
        frame_idx: int,
    ) -> int:
        for start, end in self._valid_start_intervals_for_episode(
            episode_index,
            episode_len,
            True,
            apply_valid_start_filter=False,
        ):
            if start <= frame_idx <= end:
                return end + 1
        raise IndexError(
            f"frame {frame_idx} is outside every valid segment in episode {episode_index}"
        )

    def sample_valid_start_for_trajectory_pos(
        self,
        trajectory_pos: int,
        rng: np.random.Generator,
        allow_padding_at_end: bool = False,
        *,
        extra_span: int = 0,
    ) -> int | None:
        episode_index = int(self.trajectory_ids[int(trajectory_pos)])
        episode_len = int(self.trajectory_lengths[int(trajectory_pos)])
        intervals = self._valid_start_intervals_for_episode(
            episode_index,
            episode_len,
            allow_padding_at_end,
            extra_span=extra_span,
        )
        if not intervals:
            return None
        counts = np.asarray([end - start + 1 for start, end in intervals], dtype=np.float64)
        seg_idx = int(rng.choice(len(intervals), p=counts / counts.sum()))
        start, end = intervals[seg_idx]
        return int(rng.integers(int(start), int(end) + 1))

    def valid_start_for_trajectory_rank(
        self,
        trajectory_pos: int,
        rank: int,
        allow_padding_at_end: bool = False,
        *,
        extra_span: int = 0,
    ) -> int:
        """Map a dense valid-window rank to its filtered episode frame.

        This is the deterministic counterpart of
        :meth:`sample_valid_start_for_trajectory_pos` and is used by the
        coverage sampler to visit filtered starts without replacement.
        """
        episode_index = int(self.trajectory_ids[int(trajectory_pos)])
        episode_len = int(self.trajectory_lengths[int(trajectory_pos)])
        intervals = self._valid_start_intervals_for_episode(
            episode_index,
            episode_len,
            allow_padding_at_end,
            extra_span=extra_span,
        )
        remaining = int(rank)
        if remaining < 0:
            raise IndexError(f"valid-start rank must be non-negative, got {rank}")
        for start, end in intervals:
            count = int(end) - int(start) + 1
            if remaining < count:
                return int(start) + remaining
            remaining -= count
        total = sum(int(end) - int(start) + 1 for start, end in intervals)
        raise IndexError(
            f"valid-start rank {rank} is out of range for dataset={self.name} "
            f"trajectory_pos={trajectory_pos}, count={total}"
        )

    def clean_segments_for_episode(
        self,
        episode_index: int,
        episode_len: int | None = None,
    ) -> tuple[tuple[int, int], ...]:
        episode_index = int(episode_index)
        if episode_len is None:
            episode_len = int(self.episodes_dict[episode_index]["length"])
        segments = self.frame_filter_clean_segments.get(episode_index)
        if segments is None:
            if self.frame_filter_path is not None and not self.frame_filter_clean_segments:
                return tuple()
            length = max(0, int(episode_len))
            return ((0, length),) if length > 0 else tuple()
        return segments

    def clean_frame_mask(
        self,
        episode_index: int,
        frame_indices: list[int] | torch.Tensor,
        *,
        episode_len: int | None = None,
    ) -> torch.Tensor:
        if isinstance(frame_indices, torch.Tensor):
            indices = frame_indices.detach().to(device="cpu", dtype=torch.long)
        else:
            indices = torch.as_tensor(frame_indices, dtype=torch.long)
        mask = torch.zeros(indices.shape, dtype=torch.bool)
        for start, end in self.clean_segments_for_episode(episode_index, episode_len):
            mask |= (indices >= int(start)) & (indices < int(end))
        return mask

    def _episode_task_index_from_metadata(self, episode: dict[str, Any]) -> int | None:
        for key in ("task_index", "tasks_index", "task_indices"):
            value = self._scalar(episode.get(key))
            if value is not None:
                return int(value)

        tasks = episode.get("tasks")
        task: str | None = None
        if isinstance(tasks, str):
            task = tasks
        elif isinstance(tasks, (list, tuple)) and tasks:
            task = str(tasks[0])
        if task is None:
            return None
        return int(self.task_to_index[task]) if task in self.task_to_index else None

    def _path_index_row(self, episode_index: int, episode: dict[str, Any]) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "episode_index": int(episode_index),
            "frame_count": int(episode["length"]),
            "start_frame": 0,
            "data_path": self._remote_path(self._data_rel_path(int(episode_index))),
            "video_paths": {
                key: self._remote_path(self._video_rel_path(int(episode_index), key))
                for key in self.video_keys
            },
        }
        for key in ("source_episode_index", "source_start_frame", "source_locator"):
            if key in episode:
                entry[key] = episode[key]
        task_index = self._episode_task_index_from_metadata(episode)
        if task_index is not None:
            entry["task_index"] = task_index
        if self.is_v3:
            bounds = self._v3_episode_data_bounds(int(episode_index))
            if bounds is not None:
                entry["data_from_index"] = int(bounds[0])
                entry["data_to_index"] = int(bounds[1])
            entry["data_file_ordinal"] = int(self._v3_data_file_ordinal_from_episode(int(episode_index)))
            video_offsets: dict[str, float] = {}
            for key in self.video_keys:
                offset = self._video_timestamp_offset(int(episode_index), key)
                if offset:
                    video_offsets[key] = float(offset)
            if video_offsets:
                entry["video_timestamp_offsets"] = video_offsets
        return entry

    def export_path_index(self) -> list[dict[str, Any]]:
        return [self._path_index_row(int(key), self.episodes_dict[key]) for key in sorted(self.episodes_dict)]

    @property
    def client(self) -> PetrelClient:
        if self._client is None:
            self._client = PetrelClient(self.spec.conf_path)
        return self._client

    @property
    def is_v3(self) -> bool:
        return self.format_major >= 3

    def _detect_format_major(self) -> int:
        if self.spec.format_version is not None:
            return int(self.spec.format_version)
        version = str(self.info.get("codebase_version", "v2.1")).strip().lower().lstrip("v")
        try:
            return int(version.split(".", 1)[0])
        except ValueError:
            return 2

    def set_target_dims(self, *, action_target_dim: int | None = None, state_target_dim: int | None = None) -> None:
        if action_target_dim is not None:
            self.action_target_dim = int(action_target_dim)
        if state_target_dim is not None:
            self.state_target_dim = int(state_target_dim)

    def _feature_sort_key(self, key: str) -> tuple[int, int, str]:
        lowered = key.lower()
        if ".left_" in lowered or lowered.endswith(".left") or "left" in lowered:
            side = 0
        elif ".right_" in lowered or lowered.endswith(".right") or "right" in lowered:
            side = 1
        else:
            side = 2
        if "joint" in lowered or "qpos" in lowered or "arm" in lowered:
            kind = 0
        elif "end_effector" in lowered or "eef" in lowered or ".ee" in lowered:
            kind = 1
        elif "gripper" in lowered:
            kind = 2
        else:
            kind = 3
        return side, kind, lowered

    def _infer_vector_keys(self, name: str, candidates: tuple[str, ...]) -> list[str]:
        features = self.info.get("features", {})
        for key in candidates:
            if key in features and _is_numeric_feature(self.info, key):
                return [key]

        skip_tokens = ("timestamp", "frame_index", "episode_index", "task_index", "index")
        keys: list[str] = []
        if name == "action":
            prefixes = ("action", "actions")
        else:
            prefixes = ("observation.state", "observation.states", "states", "state")

        for key in features:
            lowered = key.lower()
            if any(token == lowered or lowered.endswith("." + token) for token in skip_tokens):
                continue
            if not _is_numeric_feature(self.info, key):
                continue
            if any(lowered == prefix or lowered.startswith(prefix + ".") for prefix in prefixes):
                keys.append(key)

        if keys:
            return sorted(keys, key=self._feature_sort_key)

        lowered_name = name.lower()
        for key in features:
            lower_key = key.lower()
            if lowered_name in lower_key and _is_numeric_feature(self.info, key):
                return [key]
        return []

    def _resolve_feature_key(self, name: str, current: str, candidates: tuple[str, ...]) -> str:
        features = self.info.get("features", {})
        if current in features:
            return current
        if not _modality_is_auto(self.modalities, name) and current not in ("", "auto"):
            return current
        inferred = self._infer_vector_keys(name, candidates)
        return inferred[0] if inferred else current

    def _resolve_vector_keys(self, name: str, current: list[str], candidates: tuple[str, ...]) -> list[str]:
        features = self.info.get("features", {})
        if current and all(key in features for key in current):
            return current
        if not _modality_is_auto(self.modalities, name) and current and current != [""]:
            return current
        inferred = self._infer_vector_keys(name, candidates)
        return inferred or current

    def _resolve_feature_keys(self) -> None:
        self.state_keys = self._resolve_vector_keys(
            "state",
            self.state_keys,
            (
                "observation.state",
                "observation.states",
                "observation.robot_state",
                "observation.joint_state",
                "observation.ee_state",
            ),
        )
        self.action_keys = self._resolve_vector_keys("action", self.action_keys, ("action", "actions"))
        self.state_key = self.state_keys[0]
        self.action_key = self.action_keys[0]
        self.timestamp_key = self._resolve_feature_key("timestamp", self.timestamp_key, ("timestamp",))
        self.frame_index_key = self._resolve_feature_key("frame_index", self.frame_index_key, ("frame_index",))
        self.task_index_key = self._resolve_feature_key("task_index", self.task_index_key, ("task_index",))

    def _remote_path(self, rel_or_abs_path: str) -> str:
        text = str(rel_or_abs_path)
        if os.path.isabs(self.remote_root) and os.path.isabs(text):
            return text
        if _is_petrel_absolute_path(text):
            # Some portable path-index sidecars retain the producer cluster's
            # hyphenated alias (for example ``wam-model:``), while the A800
            # Petrel config exposes the same cluster as ``wam_model:``.  Use
            # the DatasetSpec root as the authority only for this punctuation-
            # equivalent alias; never rewrite unrelated absolute remotes.
            configured_alias = str(self.remote_root).split(":", 1)[0]
            indexed_alias = text.split(":", 1)[0]
            if (
                indexed_alias != configured_alias
                and indexed_alias.replace("-", "_")
                == configured_alias.replace("-", "_")
            ):
                return configured_alias + ":" + text.split(":", 1)[1]
            return text
        return petrel_join(self.remote_root, text)

    def _local_meta_paths(self, rel_path: str) -> list[Path]:
        if not self.spec.local_meta_dir or not str(rel_path).startswith("meta/"):
            return []
        suffix = str(rel_path)[len("meta/") :]
        return [path / suffix for path in _local_path_candidates(self.spec.local_meta_dir)]

    def _local_meta_path(self, rel_path: str) -> Path | None:
        paths = self._local_meta_paths(rel_path)
        return paths[0] if paths else None

    def _read_bytes(self, rel_path: str) -> bytes:
        local_paths = self._local_meta_paths(rel_path)
        for local_path in local_paths:
            if not _is_file_accessible(local_path):
                continue
            t0 = time.perf_counter()
            raw = local_path.read_bytes()
            _profile_record("local_meta.read_bytes", time.perf_counter() - t0, bytes=len(raw), path=local_path.name)
            return raw

        path = self._remote_path(rel_path)
        raw = Path(path).read_bytes() if os.path.isabs(path) else self.client.get_bytes(path)
        for local_path in local_paths:
            t0 = time.perf_counter()
            try:
                local_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
                tmp_path.write_bytes(raw)
                tmp_path.replace(local_path)
                _profile_record("local_meta.write_bytes", time.perf_counter() - t0, bytes=len(raw), path=local_path.name)
                break
            except Exception:
                continue
        return raw

    def _read_json(self, rel_path: str) -> dict[str, Any]:
        return _json_loads(self._read_bytes(rel_path))

    def load_dataset_stats(self) -> dict[str, Any]:
        local_stats_path = Path(self.spec.local_stats_path).expanduser() if self.spec.local_stats_path else None
        local_stats_paths = _local_path_candidates(local_stats_path)
        for candidate in local_stats_paths:
            if _is_file_accessible(candidate):
                return json.loads(candidate.read_text(encoding="utf-8"))

        if not self.spec.stats_path:
            if self.is_v3:
                stats = _json_loads(self._read_bytes("meta/stats.json"))
            else:
                raise FileNotFoundError(f"dataset {self.name} has no stats_path or local_stats_path configured")
        else:
            stats_path = str(self.spec.stats_path)
            if "://" not in stats_path:
                local_candidate = None
                for candidate in _local_path_candidates(stats_path):
                    if _is_file_accessible(candidate):
                        local_candidate = candidate
                        break
                if local_candidate is not None:
                    stats = json.loads(local_candidate.read_text(encoding="utf-8"))
                else:
                    stats = _json_loads(self._read_bytes(stats_path))
            else:
                stats = _json_loads(self._read_bytes(stats_path))

        for candidate in local_stats_paths:
            try:
                candidate.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = candidate.with_suffix(candidate.suffix + ".tmp")
                tmp_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                tmp_path.replace(candidate)
                break
            except Exception:
                continue
        return stats

    def _read_jsonl(self, rel_path: str) -> list[dict[str, Any]]:
        return _jsonl_loads(self._read_bytes(rel_path))

    @staticmethod
    def _task_text_from_metadata(item: dict[str, Any]) -> str | None:
        def normalize(value: Any) -> str | None:
            if value is None:
                return None
            if isinstance(value, float) and math.isnan(value):
                return None
            if isinstance(value, (list, tuple)):
                for child in value:
                    text = normalize(child)
                    if text:
                        return text
                return None
            if isinstance(value, dict):
                for key in ("task", "instruction", "language_instruction", "prompt", "description", "text"):
                    text = normalize(value.get(key))
                    if text:
                        return text
                return None
            text = str(value).strip()
            if not text or text.lower() in {"none", "null", "nan"}:
                return None
            return text

        for key in (
            "task",
            "language_instruction",
            "instruction",
            "prompt",
            "description",
            "text",
            "__index_level_0__",
        ):
            text = normalize(item.get(key))
            if text:
                return text
        return None

    def _fallback_task_text(self) -> str:
        return ""

    def _read_tasks(self) -> dict[int, str]:
        if self.is_v3:
            try:
                raw = self._read_bytes(V3_TASKS_PATH)
            except FileNotFoundError:
                records = self._read_jsonl("meta/tasks.jsonl")
            else:
                t0 = time.perf_counter()
                table = pq.read_table(BytesIO(raw))
                records = table.to_pylist()
                _profile_record("tasks.read_parquet", time.perf_counter() - t0, records=len(records), bytes=len(raw))
        else:
            records = self._read_jsonl("meta/tasks.jsonl")

        t0 = time.perf_counter()
        out: dict[int, str] = {}
        self.task_text_cache_filenames: dict[int, str] = {}
        for item in records:
            if "task_index" not in item:
                raise KeyError(f"task metadata row missing task_index: keys={list(item)}")
            task = self._task_text_from_metadata(item)
            task_index = int(item["task_index"])
            if task is None:
                task = self._fallback_task_text()
            out[task_index] = task
            if self.spec.text_embedding_cache_naming == "task_metadata":
                filename = item.get("text_cache_filename")
                suffix = f".t5_len{int(self.spec.context_len)}.{self.spec.text_encoder_id}.pt"
                if (
                    not isinstance(filename, str)
                    or not filename.endswith(suffix)
                    or Path(filename).name != filename
                    or "\\" in filename
                    or "\x00" in filename
                ):
                    raise ValueError(f"task {task_index} has invalid text_cache_filename: {filename!r}")
                previous = self.task_text_cache_filenames.get(task_index)
                if previous is not None and previous != filename:
                    raise ValueError(f"task {task_index} has conflicting text cache filenames")
                self.task_text_cache_filenames[task_index] = filename
        out = dict(sorted(out.items()))
        _profile_record("tasks.sort_index", time.perf_counter() - t0, records=len(records))
        return out

    def _text_embedding_cache_filename(
        self,
        prompt: str,
        *,
        task_index: int | None = None,
    ) -> str:
        if self.spec.text_embedding_cache_naming == "task_metadata":
            if task_index is None:
                raise ValueError("task_metadata cache naming requires a task index")
            return self.task_text_cache_filenames[int(task_index)]
        if self.spec.text_embedding_cache_naming == "task_index":
            if task_index is None:
                raise ValueError("task_index cache naming requires a task index")
            stem = f"task_{int(task_index):06d}"
        elif self.spec.text_embedding_cache_naming == "prompt_sha256":
            stem = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        else:
            raise ValueError(
                "unsupported text embedding cache naming: "
                f"{self.spec.text_embedding_cache_naming}"
            )
        return (
            f"{stem}.t5_len{int(self.spec.context_len)}."
            f"{self.spec.text_encoder_id}.pt"
        )

    def _text_embedding_cache_paths(
        self,
        prompt: str,
        *,
        task_index: int | None = None,
    ) -> list[Path]:
        if not self.spec.local_text_embedding_cache_dir:
            raise ValueError(f"dataset {self.name} has no local_text_embedding_cache_dir configured")
        filename = self._text_embedding_cache_filename(
            prompt,
            task_index=task_index,
        )
        return [path / filename for path in _local_path_candidates(self.spec.local_text_embedding_cache_dir)]

    def _text_embedding_cache_path(
        self,
        prompt: str,
        *,
        task_index: int | None = None,
    ) -> Path:
        paths = self._text_embedding_cache_paths(
            prompt,
            task_index=task_index,
        )
        for path in paths:
            if _is_file_accessible(path):
                return path
        return paths[0]

    def iter_text_tasks_for_cache(self) -> list[str]:
        tasks: list[str] = []
        seen: set[str] = set()
        for task in self.tasks.values():
            text = str(task).strip()
            if text and text not in seen:
                seen.add(text)
                tasks.append(text)
        for segments in self.subtask_action_segments.values():
            for _, _, task in segments:
                text = str(task).strip()
                if text and text not in seen:
                    seen.add(text)
                    tasks.append(text)
        return tasks

    def _get_cached_text_context(
        self,
        prompt: str,
        *,
        task_index: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cache_path = self._text_embedding_cache_path(
            prompt,
            task_index=task_index,
        )
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "See the text-cache format in docs/data.md and set local_text_embedding_cache_dir to its directory."
            )
        t0 = time.perf_counter()
        payload = torch.load(cache_path, map_location="cpu")
        _profile_record("text_cache.torch_load", time.perf_counter() - t0, path=cache_path.name)
        context = payload["context"].clone()
        context_mask = payload["mask"].bool().clone()
        if context.ndim != 2:
            raise ValueError(f"Cached `context` must be 2D [L, D], got {tuple(context.shape)} in {cache_path}")
        if context_mask.ndim != 1:
            raise ValueError(f"Cached `mask` must be 1D [L], got {tuple(context_mask.shape)} in {cache_path}")
        if context.shape[0] != int(self.spec.context_len):
            raise ValueError(f"Cached context_len mismatch: expected {self.spec.context_len}, got {context.shape[0]} in {cache_path}")
        if context_mask.shape[0] != int(self.spec.context_len):
            raise ValueError(f"Cached mask_len mismatch: expected {self.spec.context_len}, got {context_mask.shape[0]} in {cache_path}")
        context[~context_mask] = 0.0
        return context, torch.ones_like(context_mask)

    def _read_episodes(self) -> dict[int, dict[str, Any]]:
        if self.is_v3:
            records = self._read_v3_episode_records()
        else:
            records = self._read_jsonl("meta/episodes.jsonl")
        t0 = time.perf_counter()
        out = {int(item["episode_index"]): item for item in sorted(records, key=lambda x: int(x["episode_index"]))}
        _profile_record("episodes.sort_index", time.perf_counter() - t0, records=len(records))
        return out

    def _read_v3_episode_records(self) -> list[dict[str, Any]]:
        target = int(self.info.get("total_episodes") or 0)
        template = str(self.info.get("episodes_path") or V3_EPISODES_PATH)
        records: list[dict[str, Any]] = []
        file_ordinal = 0
        while True:
            if target > 0 and len(records) >= target:
                break
            if target > 0 and file_ordinal >= target:
                raise FileNotFoundError(
                    f"Could not collect all v3 episode metadata for {self.name}: "
                    f"got {len(records)}/{target} records before scanning {file_ordinal} files"
                )
            chunk_index = file_ordinal // self.chunks_size
            file_index = file_ordinal % self.chunks_size
            rel_path = template.format(chunk_index=chunk_index, file_index=file_index, episode_chunk=chunk_index)
            try:
                raw = self._read_bytes(rel_path)
            except FileNotFoundError:
                if records and target == 0:
                    break
                if records and target > 0 and len(records) >= target:
                    break
                raise
            t0 = time.perf_counter()
            table = pq.read_table(BytesIO(raw))
            chunk_records = table.to_pylist()
            records.extend(chunk_records)
            _profile_record(
                "episodes.read_parquet",
                time.perf_counter() - t0,
                records=len(chunk_records),
                bytes=len(raw),
                file=rel_path.rsplit("/", 1)[-1],
            )
            file_ordinal += 1
        return records[:target] if target > 0 else records

    @staticmethod
    def _scalar(value: Any, default: Any = None) -> Any:
        if value is None:
            return default
        if isinstance(value, (list, tuple)):
            return value[0] if value else default
        if isinstance(value, np.ndarray):
            return value.reshape(-1)[0].item() if value.size else default
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                return value
        return value

    def _episode_chunk(self, episode_index: int) -> int:
        return int(episode_index) // self.chunks_size

    def _v3_data_rel_path_for_file_ordinal(self, episode_index: int, file_ordinal: int) -> str:
        template = self.info["data_path"]
        file_ordinal = max(0, int(file_ordinal))
        chunk_index = file_ordinal // self.chunks_size
        file_index = file_ordinal % self.chunks_size
        return template.format(
            chunk_index=chunk_index,
            file_index=file_index,
            episode_chunk=chunk_index,
            episode_index=episode_index,
        )

    def _v3_episode_data_bounds(self, episode_index: int) -> tuple[int, int] | None:
        episode = self.episodes_dict[int(episode_index)]
        if "data_from_index" in episode and "data_to_index" in episode:
            return int(episode["data_from_index"]), int(episode["data_to_index"])
        start = self._scalar(episode.get("dataset_from_index"), episode.get("data/from_index", episode.get("data/from")))
        end = self._scalar(episode.get("dataset_to_index"), episode.get("data/to_index", episode.get("data/to")))
        if start is None or end is None:
            return None
        return int(start), int(end)

    def _cache_v3_data_file_range(self, file_ordinal: int, value: tuple[int, int] | None) -> None:
        self._v3_data_file_range_cache[int(file_ordinal)] = value
        while len(self._v3_data_file_range_cache) > self._v3_data_file_range_cache_max:
            self._v3_data_file_range_cache.pop(next(iter(self._v3_data_file_range_cache)))

    def _v3_data_file_ordinal_from_episode(self, episode_index: int) -> int:
        episode = self.episodes_dict[int(episode_index)]
        if "data_file_ordinal" in episode:
            return int(episode["data_file_ordinal"])
        chunk_index = int(self._scalar(episode.get("data/chunk_index"), 0))
        file_index = int(self._scalar(episode.get("data/file_index"), 0))
        return chunk_index * self.chunks_size + file_index

    def _v3_data_file_index_range(self, episode_index: int, file_ordinal: int) -> tuple[int, int] | None:
        file_ordinal = int(file_ordinal)
        if file_ordinal in self._v3_data_file_range_cache:
            return self._v3_data_file_range_cache[file_ordinal]
        rel_path = self._v3_data_rel_path_for_file_ordinal(episode_index, file_ordinal)
        try:
            raw = self._read_bytes(rel_path)
        except FileNotFoundError:
            self._cache_v3_data_file_range(file_ordinal, None)
            return None
        parquet_file = pq.ParquetFile(BytesIO(raw))
        if "index" not in parquet_file.schema_arrow.names:
            self._cache_v3_data_file_range(file_ordinal, None)
            return None
        table = parquet_file.read(columns=["index"])
        if table.num_rows == 0:
            self._cache_v3_data_file_range(file_ordinal, None)
            return None
        values = table["index"].to_numpy(zero_copy_only=False)
        out = (int(values.min()), int(values.max()) + 1)
        self._cache_v3_data_file_range(file_ordinal, out)
        return out

    def _v3_find_data_rel_path_by_index_range(self, episode_index: int, *, max_scan_files: int = 128) -> str | None:
        bounds = self._v3_episode_data_bounds(episode_index)
        if bounds is None:
            return None
        start, end = bounds
        base_ordinal = self._v3_data_file_ordinal_from_episode(episode_index)
        for file_ordinal in range(base_ordinal, base_ordinal + max_scan_files):
            file_range = self._v3_data_file_index_range(episode_index, file_ordinal)
            if file_range is None:
                if file_ordinal > base_ordinal:
                    break
                continue
            low, high = file_range
            if high <= start:
                continue
            if low >= end:
                break
            return self._v3_data_rel_path_for_file_ordinal(episode_index, file_ordinal)
        return None

    def _data_rel_path(self, episode_index: int) -> str:
        episode = self.episodes_dict.get(int(episode_index))
        if isinstance(episode, dict):
            if episode.get("data_path"):
                return str(episode["data_path"])
            if episode.get("data_rel_path"):
                return str(episode["data_rel_path"])
        template = self.info["data_path"]
        if self.is_v3:
            if episode is None:
                raise KeyError(f"Missing episode metadata for {episode_index}")
            chunk_index = int(self._scalar(episode.get("data/chunk_index"), 0))
            file_index = int(self._scalar(episode.get("data/file_index"), 0))
            return template.format(
                chunk_index=chunk_index,
                file_index=file_index,
                episode_chunk=chunk_index,
                episode_index=episode_index,
            )
        return template.format(episode_chunk=self._episode_chunk(episode_index), episode_index=episode_index)

    def _local_data_path(self, rel_or_remote_path: str) -> Path | None:
        if not self.spec.local_data_dir:
            return None
        path = str(rel_or_remote_path)
        remote_prefix = self.remote_root.rstrip("/") + "/"
        if path.startswith(remote_prefix):
            path = path[len(remote_prefix) :]
        elif _is_petrel_absolute_path(path):
            # A local data cache is scoped to one dataset root.  Refuse to
            # reinterpret an unrelated absolute remote path under that root.
            return None
        return Path(self.spec.local_data_dir).expanduser() / path.lstrip("/")

    def _video_rel_path(self, episode_index: int, video_key: str) -> str:
        episode = self.episodes_dict.get(int(episode_index))
        if isinstance(episode, dict):
            paths = episode.get("video_paths")
            if isinstance(paths, dict) and video_key in paths:
                return str(paths[video_key])
            rel_paths = episode.get("video_rel_paths")
            if isinstance(rel_paths, dict) and video_key in rel_paths:
                return str(rel_paths[video_key])
        template = self.info["video_path"]
        if self.is_v3:
            if episode is None:
                raise KeyError(f"Missing episode metadata for {episode_index}")
            chunk_index = int(self._scalar(episode.get(f"videos/{video_key}/chunk_index"), episode.get("video/chunk_index", 0)))
            file_index = int(self._scalar(episode.get(f"videos/{video_key}/file_index"), episode.get("video/file_index", 0)))
            return template.format(
                chunk_index=chunk_index,
                file_index=file_index,
                episode_chunk=chunk_index,
                episode_index=episode_index,
                video_key=video_key,
            )
        return template.format(
            episode_chunk=self._episode_chunk(episode_index),
            episode_index=episode_index,
            video_key=video_key,
        )

    def _needed_parquet_columns(self) -> list[str]:
        columns = [
            *self.state_keys,
            *self.action_keys,
            *_adapter_columns(self.canonical_adapter),
            self.timestamp_key,
            self.frame_index_key,
            self.task_index_key,
        ]
        if self.is_v3:
            columns.extend(["episode_index", "index"])
        semantics = self.canonical_adapter.get("required_semantics")
        if isinstance(semantics, dict):
            columns.append(str(semantics.get("key", "ego_coordinate_semantics")))
        if self.camera_geometry is not None:
            columns.extend([self.camera_geometry["pose_column"], self.camera_geometry["valid_column"]])
            for key in ("intrinsics_column", "intrinsics_valid_column"):
                if key in self.camera_geometry:
                    columns.append(self.camera_geometry[key])
        joint = self.canonical_adapter.get("stored_joint_chunks")
        if joint is not None:
            if not isinstance(joint, dict) or any(not isinstance(joint.get(k), str) or not joint[k] for k in ("action_key", "action_validity_key")):
                raise ValueError("stored_joint_chunks requires explicit action and validity keys")
            columns.extend([joint["action_key"], joint["action_validity_key"]])
            if "state_key" in joint or "state_validity_key" in joint:
                columns.extend([joint["state_key"], joint["state_validity_key"]])
        out: list[str] = []
        for col in columns:
            if col and col not in out:
                out.append(col)
        return out

    def _filter_episode_table(self, table: Any, episode_index: int) -> Any:
        if not self.is_v3:
            return table

        source_episode_index = self.source_episode_index(int(episode_index))
        bounds = self._v3_episode_data_bounds(int(episode_index))
        if bounds is not None and "index" in table.column_names:
            start, end = bounds
            mask = pc.and_(pc.greater_equal(table["index"], int(start)), pc.less(table["index"], int(end)))
            filtered = table.filter(mask)
            if filtered.num_rows > 0:
                return filtered

        if "episode_index" in table.column_names:
            return table.filter(pc.equal(table["episode_index"], int(source_episode_index)))
        return table

    def _load_episode_parquet(self, episode_index: int) -> dict[str, torch.Tensor | list[Any]]:
        rel_path = self._data_rel_path(episode_index)

        def read_filtered_table(path: str) -> tuple[Any, int, int]:
            local_path = self._local_data_path(path)
            direct_local_path = Path(path).expanduser()
            raw: bytes | None = None
            t0 = time.perf_counter()
            if _is_file_accessible(direct_local_path):
                parquet_file = pq.ParquetFile(direct_local_path)
                num_bytes = int(direct_local_path.stat().st_size)
            elif local_path is not None and _is_file_accessible(local_path):
                parquet_file = pq.ParquetFile(local_path)
                num_bytes = int(local_path.stat().st_size)
            else:
                if self.spec.require_local_data:
                    raise FileNotFoundError(
                        f"Dataset {self.name} requires local parquet data, but cache miss: "
                        f"remote={path} local={local_path}"
                    )
                raw = self._read_bytes(path)
                parquet_file = pq.ParquetFile(BytesIO(raw))
                num_bytes = len(raw)
            available_columns = set(parquet_file.schema_arrow.names)
            columns = [col for col in self._needed_parquet_columns() if col in available_columns]
            _profile_record(
                "parquet.open",
                time.perf_counter() - t0,
                episode=episode_index,
                bytes=num_bytes,
                columns=len(columns),
                path=path,
            )
            t0 = time.perf_counter()
            episode = self.episodes_dict[int(episode_index)]
            row_group = episode.get("data_row_group")
            if row_group is None:
                table = parquet_file.read(columns=columns)
                table = self._filter_episode_table(table, int(episode_index))
            else:
                row_group = int(row_group)
                if row_group < 0 or row_group >= parquet_file.num_row_groups:
                    raise IndexError(
                        f"Dataset {self.name} episode {episode_index} requests "
                        f"row_group={row_group}, but {path} has "
                        f"{parquet_file.num_row_groups} row groups."
                    )
                table = parquet_file.read_row_group(row_group, columns=columns)
            _profile_record(
                "parquet.read_table",
                time.perf_counter() - t0,
                episode=episode_index,
                bytes=num_bytes,
                columns=len(columns),
                rows=table.num_rows,
                path=path,
            )
            return table, num_bytes, len(columns)

        table, _, _ = read_filtered_table(rel_path)
        if table.num_rows == 0 and self.is_v3:
            resolved_rel_path = self._v3_find_data_rel_path_by_index_range(int(episode_index))
            if resolved_rel_path and resolved_rel_path != rel_path:
                rel_path = resolved_rel_path
                table, _, _ = read_filtered_table(rel_path)

        if table.num_rows == 0:
            raise RuntimeError(f"No rows for episode {episode_index} in {rel_path}")
        t0 = time.perf_counter()
        data = _table_to_tensors(table)
        if self.camera_geometry is not None:
            geometry = self.camera_geometry
            for column in (geometry["pose_column"], geometry["valid_column"]):
                if column not in data:
                    raise KeyError(
                        f"Dataset {self.name} episode {episode_index} declares camera_geometry "
                        f"but parquet {rel_path} lacks column {column!r}."
                    )
            video_path = (self.episodes_dict.get(int(episode_index)) or {}).get("video_paths", {}).get(
                geometry["video_key"]
            )
            data[CAMERA_INTRINSICS_PARQUET_KEY] = _resolve_episode_intrinsics(  # type: ignore[assignment]
                table.schema, geometry, self.camera_intrinsics_overlay, video_path,
                where=f"Dataset {self.name} episode {episode_index} parquet {rel_path}",
                data=data,
                video_wh=(
                    _video_feature_wh(self.info, geometry["video_key"], self.name)
                    if "intrinsics_column" in geometry else None
                ),
            )
        semantics = self.canonical_adapter.get("required_semantics")
        if isinstance(semantics, dict):
            key = str(semantics.get("key", "ego_coordinate_semantics"))
            expected = str(semantics.get("value", ""))
            values = data.get(key)
            observed = set(map(str, values)) if isinstance(values, list) else set()
            if observed != {expected}:
                raise ValueError(
                    f"Dataset {self.name} episode {episode_index} semantics mismatch: "
                    f"key={key!r} expected={expected!r} observed={sorted(observed)!r}."
                )
        _profile_record("parquet.to_tensors", time.perf_counter() - t0, episode=episode_index, rows=table.num_rows)
        return data

    def _open_episode_video(
        self, episode_index: int, video_key: str
    ) -> PetrelRangeReader | io.BufferedReader:
        rel_path = self._video_rel_path(episode_index, video_key)
        if self.spec.local_videos:
            return _open_local_video(rel_path, where=f"Dataset {self.name} episode {episode_index} {video_key!r}")
        path = self._remote_path(rel_path)
        if os.path.isabs(path):
            return open(path, "rb")
        return PetrelRangeReader(self.client, path)

    def _episode_task(self, episode_index: int, frame_idx: int, parquet: dict[str, torch.Tensor | list[Any]]) -> tuple[int, str]:
        subtask = self._subtask_for_source_frame(int(episode_index), int(frame_idx))
        if subtask is not None:
            _, _, task = subtask
            return int(self.task_to_index.get(task, -1)), task

        episode = self.episodes_dict[int(episode_index)]
        if self.task_index_authority == "episode_metadata":
            value = episode.get("task_index")
            if value is not None:
                task_index = int(self._scalar(value))
                return task_index, self.tasks[task_index]
            if self.task_index_key in parquet:
                task_index = int(_select_rows(parquet, self.task_index_key, [frame_idx])[0].item())
                return task_index, self.tasks[task_index]
        else:
            if self.task_index_key in parquet:
                task_index = int(_select_rows(parquet, self.task_index_key, [frame_idx])[0].item())
                return task_index, self.tasks[task_index]
            value = episode.get("task_index")
            if value is not None:
                task_index = int(self._scalar(value))
                return task_index, self.tasks[task_index]

        task = episode.get("task")
        if isinstance(task, str):
            return int(self.task_to_index.get(task, -1)), task
        for key in ("tasks_index", "task_indices"):
            value = self._scalar(episode.get(key))
            if value is not None:
                task_index = int(value)
                return task_index, self.tasks[task_index]

        tasks = episode.get("tasks")
        if isinstance(tasks, str):
            return int(self.task_to_index.get(tasks, -1)), tasks
        if isinstance(tasks, (list, tuple)) and tasks:
            task = str(tasks[0])
            return int(self.task_to_index.get(task, -1)), task
        raise KeyError(f"Could not resolve task for episode {episode_index}")

    def _video_timestamp_offset(self, episode_index: int, video_key: str) -> float:
        episode = self.episodes_dict[int(episode_index)]
        offsets = episode.get("video_timestamp_offsets")
        if isinstance(offsets, dict) and video_key in offsets:
            return float(offsets[video_key])
        if not self.is_v3:
            return 0.0
        for key in (f"videos/{video_key}/from_timestamp", f"videos/{video_key}/start_timestamp", "from_timestamp"):
            value = self._scalar(episode.get(key))
            if value is not None:
                return float(value)
        return 0.0

    def resolve_video_timestamps(
        self,
        item: dict[str, Any],
        video_key: str,
        sample_indices: list[int] | tuple[int, ...] | None = None,
    ) -> list[float]:
        """Resolve video-relative timestamps without changing frame semantics.

        Most sources contain usable episode-relative timestamps and retain the
        historical ``timestamp`` behavior.  A few converted sources explicitly
        opt into ``frame_index`` because their parquet timestamp was stored as a
        float32 Unix epoch: sub-second increments were destroyed and seeking by
        that value scans the whole MP4.  For those sources ``frame_index / fps``
        is the authoritative LeRobot frame mapping.
        """

        if self.video_timestamp_source == "frame_index":
            frame_index_key = (
                "retimed_frame_index"
                if "retimed_frame_index" in item
                else "frame_index"
            )
            if frame_index_key not in item:
                raise KeyError(
                    f"Dataset {self.name} requires frame_index for video decode."
                )
            frame_indices = [
                float(x) for x in item[frame_index_key].reshape(-1).tolist()
            ]
            timestamps = [idx / float(self.fps) for idx in frame_indices]
        elif "timestamp" in item:
            timestamps = [
                float(x) for x in item["timestamp"].reshape(-1).tolist()
            ]
        else:
            frame_indices = [
                int(x) for x in item["frame_index"].reshape(-1).tolist()
            ]
            timestamps = [idx / float(self.fps) for idx in frame_indices]

        if sample_indices is not None:
            timestamps = [
                timestamps[int(idx)]
                for idx in sample_indices
                if 0 <= int(idx) < len(timestamps)
            ]
        offset = self._video_timestamp_offset(
            int(item["episode_index"].item()), video_key
        )
        if offset:
            timestamps = [offset + ts for ts in timestamps]
        return timestamps

    def _canonical_action_guard_mask(
        self,
        action: torch.Tensor,
        action_dim_is_pad: torch.Tensor,
    ) -> torch.Tensor:
        """Return a per-cell mask for physically discontinuous EEF targets.

        Guards are opt-in per adapter.  They operate on canonical physical
        delta poses before normalization, so ordinary Euler/rotation-vector
        branch changes near pi cannot trigger them unless the SO(3) geodesic
        delta itself is large.  Masked rows are zeroed by the existing packing
        path and excluded from every action loss.
        """

        guard = self.canonical_adapter.get("action_guard")
        mask = torch.zeros_like(action, dtype=torch.bool)
        if not isinstance(guard, dict):
            return mask
        max_translation = guard.get("max_eef_translation_norm_m")
        max_rotation = guard.get("max_eef_rotation_norm_rad")
        if max_translation is None and max_rotation is None:
            return mask

        slots = self.canonical_adapter.get("slots")
        if not isinstance(slots, dict):
            return mask
        mask_gripper = bool(guard.get("mask_gripper_with_pose", False))
        for slot in slots.values():
            if not isinstance(slot, dict):
                continue
            ee = slot.get("ee") or slot.get("pose")
            if not isinstance(ee, dict) or ee.get("pad") is True:
                continue
            target_slice = ee.get("action_target_slice") or ee.get("target_slice")
            if not isinstance(target_slice, (list, tuple)) or len(target_slice) != 2:
                continue
            start, end = map(int, target_slice)
            if end - start < 6 or bool(action_dim_is_pad[start:end].all().item()):
                continue
            delta = action[..., start : start + 6]
            hand_mask = torch.zeros(action.shape[0], dtype=torch.bool, device=action.device)
            if max_translation is not None:
                hand_mask |= delta[..., :3].norm(dim=-1) > float(max_translation)
            if max_rotation is not None:
                # Rotation vectors are the SO(3) logarithm of the relative
                # rotation.  Their norm is the geodesic angle in [0, pi], so
                # Euler +/-pi wrapping cannot create a false discontinuity.
                hand_mask |= delta[..., 3:6].norm(dim=-1) > float(max_rotation)
            mask[:, start : start + 6] |= hand_mask[:, None]
            if mask_gripper:
                gripper = slot.get("gripper")
                if isinstance(gripper, dict) and gripper.get("pad") is not True:
                    gripper_slice = gripper.get("action_target_slice") or gripper.get("target_slice")
                    if isinstance(gripper_slice, (list, tuple)) and len(gripper_slice) == 2:
                        gripper_start, gripper_end = map(int, gripper_slice)
                        mask[:, gripper_start:gripper_end] |= hand_mask[:, None]
        return mask

    def _global_to_episode_frame(self, idx: int) -> tuple[int, int]:
        if idx < 0 or idx >= len(self):
            raise IndexError(f"index {idx} out of bounds for dataset length {len(self)}")
        pos = bisect.bisect_right(self.cumulative_lengths, idx)
        start = 0 if pos == 0 else self.cumulative_lengths[pos - 1]
        return self.selected_episodes[pos], idx - start

    def _query_indices(self, frame_idx: int, episode_len: int, horizon: int) -> tuple[list[int], torch.Tensor]:
        raw = [frame_idx + i * self.global_sample_stride for i in range(horizon)]
        clamped = [max(0, min(episode_len - 1, i)) for i in raw]
        is_pad = torch.as_tensor([i < 0 or i >= episode_len for i in raw], dtype=torch.bool)
        return clamped, is_pad

    def _query_indices_batch(
        self,
        starts: torch.Tensor,
        episode_len: int,
        horizon: int,
    ) -> tuple[list[int], torch.Tensor]:
        offsets = torch.arange(int(horizon), dtype=torch.long) * int(self.global_sample_stride)
        raw = starts.to(torch.long)[:, None] + offsets[None, :]
        is_pad = (raw < 0) | (raw >= int(episode_len))
        clamped = raw.clamp(min=0, max=max(0, int(episode_len) - 1))
        return clamped.reshape(-1).tolist(), is_pad

    def _slow_motion_time_query(
        self,
        starts: torch.Tensor,
        segment_end: int,
        horizon: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        steps = torch.arange(int(horizon), dtype=torch.float64)
        raw = starts.to(torch.float64)[:, None] + steps[None, :] / self.slow_motion_factor
        is_pad = (raw < 0.0) | (raw > float(segment_end - 1))
        clamped = raw.clamp(min=0.0, max=float(segment_end - 1))
        lower = torch.floor(clamped).to(torch.long)
        alpha = clamped - lower.to(torch.float64)
        alpha = torch.where(alpha.abs() < 1e-10, torch.zeros_like(alpha), alpha)
        upper = lower + (alpha > 0.0).to(torch.long)
        return raw, clamped, lower, upper, alpha.to(torch.float32), is_pad

    def _project_retimed_wrist_states(
        self,
        parquet: dict[str, torch.Tensor | list[Any]],
        episode_index: int,
        lower: torch.Tensor,
        upper: torch.Tensor,
        alpha: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        source_lower = self.source_frame_indices(episode_index, lower)
        source_upper = self.source_frame_indices(episode_index, upper)
        current, state_dim_is_pad, current_mask = self._canonical_project_with_validity(
            parquet, source_lower, "state"
        )
        future, _, future_mask = self._canonical_project_with_validity(
            parquet, source_upper, "state"
        )
        if current_mask is None or future_mask is None:
            raise ValueError(
                f"Dataset {self.name} slow motion requires exact state validity."
            )

        blend = alpha.reshape(-1, 1).to(current.dtype)
        state = torch.lerp(current, future, blend)
        slots = self.canonical_adapter["slots"]
        for slot in slots.values():
            pose = slot["pose"]
            start, end = map(int, pose["state_target_slice"])
            state[:, start:end] = _interpolate_xyz_rot6d_pose(
                current[:, start:end], future[:, start:end], blend
            )
        return state, state_dim_is_pad, current_mask & future_mask

    def _project_retimed_wrist_actions(
        self,
        parquet: dict[str, torch.Tensor | list[Any]],
        episode_index: int,
        first_local: torch.Tensor,
        second_local: torch.Tensor,
        alpha_start: torch.Tensor,
        alpha_end: torch.Tensor,
        start_state: torch.Tensor,
        end_state: torch.Tensor,
        start_state_mask: torch.Tensor,
        end_state_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        first_source = self.source_frame_indices(episode_index, first_local)
        second_source = self.source_frame_indices(episode_index, second_local)
        first, action_dim_is_pad, first_mask = self._canonical_project_with_validity(
            parquet,
            first_source,
            "action",
            convert_wrist_action_translation=False,
            regenerate_state_delta_common=False,
        )
        second, _, second_mask = self._canonical_project_with_validity(
            parquet,
            second_source,
            "action",
            convert_wrist_action_translation=False,
            regenerate_state_delta_common=False,
        )
        if first_mask is None or second_mask is None:
            raise ValueError(
                f"Dataset {self.name} slow motion requires exact action validity."
            )

        crosses = second_local != first_local
        needs_second = crosses & (alpha_end > 0.0)
        action = first.clone()
        action_mask = first_mask & torch.where(
            needs_second[:, None], second_mask, torch.ones_like(second_mask)
        )
        alpha_start_column = alpha_start[:, None].to(action.dtype)
        alpha_end_column = alpha_end[:, None].to(action.dtype)

        slots = self.canonical_adapter["slots"]
        action_pose_semantics = str(
            self.canonical_adapter.get("action_pose_semantics", "stored_delta")
        ).strip().lower()
        for slot in slots.values():
            pose = slot["pose"]
            state_pose_start, state_pose_end = map(
                int, pose["state_target_slice"]
            )
            action_pose_start, action_pose_end = map(
                int, pose["action_target_slice"]
            )
            if action_pose_semantics == "state_delta_common":
                current_pose = _xyz_rot6d_to_xyz_rotvec(
                    start_state[:, state_pose_start:state_pose_end]
                )
                future_pose = _xyz_rot6d_to_xyz_rotvec(
                    end_state[:, state_pose_start:state_pose_end]
                )
                action[:, action_pose_start:action_pose_end] = (
                    _pose_delta_world_from_transformed_xyz_rotvec(
                        current_pose, future_pose
                    )
                )
            elif action_pose_semantics == "stored_delta":
                action[:, action_pose_start:action_pose_end] = (
                    _fractional_eef_action_delta(
                        first[:, action_pose_start:action_pose_end],
                        second[:, action_pose_start:action_pose_end],
                        alpha_start_column,
                        alpha_end_column,
                        crosses,
                    )
                )
            else:
                raise ValueError(
                    f"Dataset {self.name} has unsupported action_pose_semantics="
                    f"{action_pose_semantics!r}."
                )
            pose_valid = (
                start_state_mask[:, state_pose_start:state_pose_end].all(dim=-1)
                & end_state_mask[:, state_pose_start:state_pose_end].all(dim=-1)
            )
            action_mask[:, action_pose_start:action_pose_end] &= pose_valid[:, None]

            gripper = slot["gripper"]
            state_gripper_start, state_gripper_end = map(
                int, gripper["state_target_slice"]
            )
            action_gripper_start, action_gripper_end = map(
                int, gripper["action_target_slice"]
            )
            action[:, action_gripper_start:action_gripper_end] = end_state[
                :, state_gripper_start:state_gripper_end
            ]
            gripper_valid = (
                start_state_mask[:, state_gripper_start:state_gripper_end].all(dim=-1)
                & end_state_mask[:, state_gripper_start:state_gripper_end].all(dim=-1)
            )
            action_mask[:, action_gripper_start:action_gripper_end] &= gripper_valid[:, None]

        if action_pose_semantics == "stored_delta":
            action, action_mask = self._convert_wrist_action_translation(
                action,
                start_state,
                start_state_mask,
                action_mask,
            )

        return action, action_dim_is_pad, action_mask

    def _uses_frozen_camera_chunks(self) -> bool:
        return _action_mode(self.canonical_adapter) == "relative"

    def _overlay_stored_joint_chunks(self, parquet, episode_index, starts, episode_len,
                                     state, state_mask, state_pad, state_dims,
                                     action, action_mask, action_pad, action_dims):
        """Place absolute left/right arm angles in the corresponding state and action slots."""
        spec = self.canonical_adapter.get("stored_joint_chunks")
        if spec is None:
            return
        if self.canonical_dim != 80 or self.action_size != 32:
            raise ValueError("Stored SKEL chunks require canonical80/H32")
        anchors = self.source_frame_indices(episode_index, starts)
        joint = _select_rows(parquet, spec["action_key"], anchors)
        original_mask = _select_rows(parquet, spec["action_validity_key"], anchors)
        shape = (int(starts.numel()), 32, 14)
        if (not isinstance(joint, torch.Tensor) or tuple(joint.shape) != shape
                or not isinstance(original_mask, torch.Tensor) or tuple(original_mask.shape) != shape
                or original_mask.dtype != torch.bool):
            raise ValueError("Stored SKEL values and boolean masks must be [anchors,32,14]")
        if "state_key" in spec:
            current = _select_rows(parquet, spec["state_key"], anchors)  # (B, 14), at t
            current_mask = _select_rows(parquet, spec["state_validity_key"], anchors)
        else:
            # Older releases store only future absolute angles. In the preceding row,
            # target k ends at t when k + 1 equals the number of steps per source frame.
            steps_per_frame = int(self.slow_motion_factor)
            if steps_per_frame != self.slow_motion_factor or not 1 <= steps_per_frame <= self.action_size:
                raise ValueError("Provide SKEL state columns for a non-integral or out-of-chunk source frame")
            previous = (starts - 1).clamp_min(0)
            rows = self.source_frame_indices(episode_index, previous)
            current = parquet[spec["action_key"]][rows, steps_per_frame - 1]
            current_mask = parquet[spec["action_validity_key"]][rows, steps_per_frame - 1]
            has_previous = torch.zeros_like(starts, dtype=torch.bool)
            for first, last in self._valid_start_intervals_for_episode(
                episode_index, episode_len, allow_padding_at_end=True, apply_valid_start_filter=False,
            ):
                has_previous |= (starts > first) & (starts <= last)
            current_mask = current_mask & has_previous[:, None]
        if current.shape != (len(starts), 14) or current_mask.shape != current.shape or current_mask.dtype != torch.bool:
            raise ValueError("Current SKEL angles and boolean masks must be [anchors,14]")
        if not (torch.isfinite(joint[original_mask]).all() and torch.isfinite(current[current_mask]).all()):
            raise ValueError("Nonfinite declared-valid SKEL angle")

        clean = self.clean_frame_mask(episode_index, starts.tolist(), episode_len=episode_len)
        current_mask = current_mask & (clean & ~state_pad[:, 0])[:, None]
        valid = original_mask & ~action_pad[..., None]
        state_joints = torch.cat((current[:, None], joint), dim=1)  # (B, 1+H, 14)
        state_valid = torch.cat((current_mask[:, None], valid), dim=1) & ~state_pad[..., None]
        for source_start, target_start in ((0, 0), (7, 40)):
            target = slice(target_start, target_start + 7)
            source = slice(source_start, source_start + 7)
            if not bool(action_dims[target].all()) or not bool(state_dims[target].all()):
                raise ValueError("Stored SKEL chunks overlap an existing action/state slot")
            action[..., target] = joint[..., source]
            action_mask[..., target] = valid[..., source]
            action_dims[target] = ~valid[..., source].any(dim=(0, 1))
            state[..., target] = state_joints[..., source]
            state_mask[..., target] = state_valid[..., source]
            state_dims[target] = ~state_valid[..., source].any(dim=(0, 1))

    def _frozen_camera_windows(self, parquet, episode_index, starts, segment_end, episode_len):
        """Read one stored [H,14] anchor row and project it to [H,80]."""
        raw_times, source_times, lower, upper, alpha, state_pad = self._slow_motion_time_query(
            starts, segment_end, self.num_frames_per_sample
        )
        n = int(starts.numel())
        state, state_dims, state_mask = self._project_retimed_wrist_states(
            parquet, episode_index, lower.reshape(-1), upper.reshape(-1), alpha.reshape(-1)
        )
        state = state.reshape(n, self.num_frames_per_sample, -1)
        state_mask = state_mask.reshape_as(state)
        state_mask &= ~state_pad[..., None]
        anchors = self.source_frame_indices(episode_index, starts)
        raw_action = _select_rows(parquet, self.action_key, anchors)
        raw_mask = _select_rows(parquet, "action_mask", anchors)
        if (not isinstance(raw_action, torch.Tensor) or raw_action.shape != (n, self.action_size, 14)
                or not isinstance(raw_mask, torch.Tensor) or raw_mask.shape != raw_action.shape):
            raise ValueError("Precomputed action and mask must be [anchors,H,14]")
        raw_action = raw_action.to(torch.float32)
        raw_mask = raw_mask.to(torch.bool)
        if not bool(torch.isfinite(raw_action[raw_mask]).all()):
            raise ValueError("Nonfinite valid precomputed camera action")
        raw_action, raw_mask = raw_action.clone(), raw_mask.clone()
        if self.num_frames_per_sample < self.action_size + 1:
            raise ValueError("Frozen camera windows require the anchor and H target times")
        endpoint_lower = lower[:, 1:self.action_size+1]
        endpoint_upper = upper[:, 1:self.action_size+1]
        clean = self.clean_frame_mask(episode_index, endpoint_lower.reshape(-1).tolist(), episode_len=episode_len)
        clean &= self.clean_frame_mask(episode_index, endpoint_upper.reshape(-1).tolist(), episode_len=episode_len)
        action_pad = state_pad[:, :1] | state_pad[:, 1:self.action_size+1] | ~clean.reshape(n, self.action_size)
        raw_mask &= ~action_pad[..., None]
        action = raw_action.new_zeros(n, self.action_size, self.canonical_dim)
        action_mask = torch.zeros_like(action, dtype=torch.bool)
        action_dims = torch.ones(self.canonical_dim, dtype=torch.bool)
        for slot in self.canonical_adapter["slots"].values():
            for name in ("pose", "gripper"):
                component = slot[name]
                left, right = map(int, component["action_raw_slice"])
                out_left, out_right = map(int, component["action_target_slice"])
                if right-left != out_right-out_left:
                    raise ValueError("Camera chunk projection widths differ")
                action[..., out_left:out_right] = raw_action[..., left:right]
                action_mask[..., out_left:out_right] = raw_mask[..., left:right]
                action_dims[out_left:out_right] = False
        self._overlay_stored_joint_chunks(parquet, episode_index, starts, episode_len,
                                         state, state_mask, state_pad, state_dims,
                                         action, action_mask, action_pad, action_dims)
        action[~action_mask] = 0
        state[~state_mask] = 0
        if self.canonical_adapter.get('relative_action_transform') == 'per_frame_camera':
            from .per_frame_ego_action import per_frame_relative
            starts = [int(slot['pose']['state_target_slice'][0])
                      for slot in self.canonical_adapter['slots'].values()]
            action = per_frame_relative(state, state_mask, action, action_mask, starts)
        elif self.canonical_adapter.get('relative_action_transform') == 'eef_local':
            # The chunk-start state must be the stored anchor row itself (no retiming blend).
            if bool((alpha[:, 0] != 0).any()) or not torch.equal(lower[:, 0], starts.to(lower.dtype)):
                raise ValueError('EEF-local labels require integer anchor-aligned chunk starts')
            from .eef_local_ego_action import eef_local_relative
            pose_starts = [int(slot['pose']['state_target_slice'][0])
                           for slot in self.canonical_adapter['slots'].values()]
            action = eef_local_relative(state, state_mask, action, action_mask, pose_starts)
        return {"source_times": source_times, "lower": lower, "upper": upper, "alpha": alpha,
                "state": state, "state_mask": state_mask, "state_is_pad": state_pad,
                "state_dim_is_pad": state_dims, "action": action, "action_mask": action_mask,
                "action_is_pad": action_pad, "action_dim_is_pad": action_dims}

    def _slow_motion_canonical_windows(
        self,
        parquet: dict[str, torch.Tensor | list[Any]],
        episode_index: int,
        starts: torch.Tensor,
        segment_end: int,
        episode_len: int,
    ) -> dict[str, torch.Tensor]:
        _, source_times, lower, upper, alpha, state_pad = self._slow_motion_time_query(
            starts, segment_end, self.num_frames_per_sample
        )
        num_windows = int(starts.numel())
        state, state_dim_is_pad, state_mask = self._project_retimed_wrist_states(
            parquet,
            episode_index,
            lower.reshape(-1),
            upper.reshape(-1),
            alpha.reshape(-1),
        )
        state = state.reshape(num_windows, self.num_frames_per_sample, -1)
        state_mask = state_mask.reshape(num_windows, self.num_frames_per_sample, -1)

        first_local = lower[:, : self.action_size]
        second_local = lower[:, 1 : self.action_size + 1]
        action, action_dim_is_pad, action_mask = self._project_retimed_wrist_actions(
            parquet,
            episode_index,
            first_local.reshape(-1),
            second_local.reshape(-1),
            alpha[:, : self.action_size].reshape(-1),
            alpha[:, 1 : self.action_size + 1].reshape(-1),
            state[:, : self.action_size].reshape(-1, state.shape[-1]),
            state[:, 1 : self.action_size + 1].reshape(-1, state.shape[-1]),
            state_mask[:, : self.action_size].reshape(-1, state_mask.shape[-1]),
            state_mask[:, 1 : self.action_size + 1].reshape(-1, state_mask.shape[-1]),
        )
        action = action.reshape(num_windows, self.action_size, -1)
        action_mask = action_mask.reshape(num_windows, self.action_size, -1)
        action_pad = state_pad[:, : self.action_size] | state_pad[:, 1 : self.action_size + 1]

        first_next = (first_local + 1).clamp(max=segment_end - 1)
        second_next = (second_local + 1).clamp(max=segment_end - 1)
        first_clean = self.clean_frame_mask(
            episode_index, first_local.reshape(-1).tolist(), episode_len=episode_len
        ) & self.clean_frame_mask(
            episode_index, first_next.reshape(-1).tolist(), episode_len=episode_len
        )
        second_clean = self.clean_frame_mask(
            episode_index, second_local.reshape(-1).tolist(), episode_len=episode_len
        ) & self.clean_frame_mask(
            episode_index, second_next.reshape(-1).tolist(), episode_len=episode_len
        )
        needs_second = (second_local != first_local) & (
            alpha[:, 1 : self.action_size + 1] > 0.0
        )
        action_clean = first_clean.reshape_as(action_pad) & (
            ~needs_second | second_clean.reshape_as(action_pad)
        )
        action_pad |= ~action_clean

        return {
            "source_times": source_times,
            "lower": lower,
            "upper": upper,
            "alpha": alpha,
            "state": state,
            "state_mask": state_mask,
            "state_is_pad": state_pad,
            "state_dim_is_pad": state_dim_is_pad,
            "action": action,
            "action_mask": action_mask,
            "action_is_pad": action_pad,
            "action_dim_is_pad": action_dim_is_pad,
        }

    def _interpolate_parquet_column(
        self,
        parquet: dict[str, torch.Tensor | list[Any]],
        key: str,
        episode_index: int,
        lower: torch.Tensor,
        upper: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        current = _select_rows(
            parquet, key, self.source_frame_indices(episode_index, lower)
        )
        future = _select_rows(
            parquet, key, self.source_frame_indices(episode_index, upper)
        )
        if not isinstance(current, torch.Tensor) or not isinstance(future, torch.Tensor):
            raise TypeError(f"Column {key!r} must be numeric for slow motion.")
        blend = alpha.to(torch.float64)
        while blend.ndim < current.ndim:
            blend = blend.unsqueeze(-1)
        return torch.lerp(current.to(torch.float64), future.to(torch.float64), blend)

    def _slow_motion_unique_stat_rows(
        self,
        parquet: dict[str, torch.Tensor | list[Any]],
        episode_index: int,
        starts: torch.Tensor,
        segment_end: int,
        episode_len: int,
        *,
        include_state: bool,
    ) -> dict[str, torch.Tensor | None]:
        _, _, lower, upper, alpha, state_pad = self._slow_motion_time_query(
            starts, segment_end, self.num_frames_per_sample
        )
        num_windows = int(starts.numel())
        out: dict[str, torch.Tensor | None] = {
            "num_windows": torch.tensor(num_windows, dtype=torch.long)
        }

        if include_state:
            state_steps = torch.arange(self.num_frames_per_sample, dtype=torch.long)
            state_steps = state_steps[None, :].expand(num_windows, -1)
            state_signatures = torch.stack((lower, upper, state_steps), dim=-1)
            unique_state, state_weights = torch.unique(
                state_signatures[~state_pad],
                dim=0,
                return_counts=True,
            )
            state_alpha = alpha[0].index_select(0, unique_state[:, 2])
            state, state_dim_is_pad, state_mask = self._project_retimed_wrist_states(
                parquet,
                episode_index,
                unique_state[:, 0],
                unique_state[:, 1],
                state_alpha,
            )
            state_time_is_pad = ~torch.isfinite(state).all(dim=-1)
            state = torch.nan_to_num(state)
            state_mask &= ~state_time_is_pad[:, None]
            state_mask &= ~state_dim_is_pad[None, :]
            state[~state_mask] = 0.0
            out.update(
                {
                    "state": state,
                    "state_mask": state_mask,
                    "state_is_pad": state_time_is_pad,
                    "state_dim_is_pad": state_dim_is_pad,
                    "state_weights": state_weights,
                }
            )

        first_local = lower[:, : self.action_size]
        second_local = lower[:, 1 : self.action_size + 1]
        action_pad = state_pad[:, : self.action_size] | state_pad[:, 1 : self.action_size + 1]
        first_next = (first_local + 1).clamp(max=segment_end - 1)
        second_next = (second_local + 1).clamp(max=segment_end - 1)
        first_clean = self.clean_frame_mask(
            episode_index, first_local.reshape(-1).tolist(), episode_len=episode_len
        ) & self.clean_frame_mask(
            episode_index, first_next.reshape(-1).tolist(), episode_len=episode_len
        )
        second_clean = self.clean_frame_mask(
            episode_index, second_local.reshape(-1).tolist(), episode_len=episode_len
        ) & self.clean_frame_mask(
            episode_index, second_next.reshape(-1).tolist(), episode_len=episode_len
        )
        needs_second = (second_local != first_local) & (
            alpha[:, 1 : self.action_size + 1] > 0.0
        )
        action_clean = first_clean.reshape_as(action_pad) & (
            ~needs_second | second_clean.reshape_as(action_pad)
        )
        action_pad |= ~action_clean

        action_steps = torch.arange(self.action_size, dtype=torch.long)
        action_steps = action_steps[None, :].expand(num_windows, -1)
        action_signatures = torch.stack(
            (first_local, second_local, action_steps), dim=-1
        )
        unique_action, action_weights = torch.unique(
            action_signatures[~action_pad],
            dim=0,
            return_counts=True,
        )
        action_step = unique_action[:, 2]
        alpha_start = alpha[0].index_select(0, action_step)
        alpha_end = alpha[0].index_select(0, action_step + 1)
        start_upper = unique_action[:, 0] + (alpha_start > 0.0).to(torch.long)
        end_upper = unique_action[:, 1] + (alpha_end > 0.0).to(torch.long)
        start_state, _, start_state_mask = self._project_retimed_wrist_states(
            parquet,
            episode_index,
            unique_action[:, 0],
            start_upper,
            alpha_start,
        )
        end_state, _, end_state_mask = self._project_retimed_wrist_states(
            parquet,
            episode_index,
            unique_action[:, 1],
            end_upper,
            alpha_end,
        )
        action, action_dim_is_pad, action_mask = self._project_retimed_wrist_actions(
            parquet,
            episode_index,
            unique_action[:, 0],
            unique_action[:, 1],
            alpha_start,
            alpha_end,
            start_state,
            end_state,
            start_state_mask,
            end_state_mask,
        )
        action_guard_mask = self._canonical_action_guard_mask(
            action, action_dim_is_pad
        )
        action_time_is_pad = ~torch.isfinite(action).all(dim=-1).cpu()
        action = torch.nan_to_num(action)
        action_mask &= ~action_guard_mask
        action_mask &= ~action_time_is_pad[:, None]
        action_mask &= ~action_dim_is_pad[None, :]
        action[~action_mask] = 0.0
        pair_indices = torch.stack(
            (
                torch.as_tensor(
                    self.source_frame_indices(episode_index, unique_action[:, 0]),
                    dtype=torch.long,
                ),
                torch.as_tensor(
                    self.source_frame_indices(episode_index, unique_action[:, 1]),
                    dtype=torch.long,
                ),
            ),
            dim=-1,
        )
        out.update(
            {
                "action": action,
                "action_mask": action_mask,
                "action_is_pad": action_time_is_pad,
                "action_dim_is_pad": action_dim_is_pad,
                "action_weights": action_weights,
                "action_pair_indices": pair_indices,
            }
        )
        return out

    def _canonical_component_tensor(
        self,
        parquet: dict[str, torch.Tensor | list[Any]],
        component: dict[str, Any],
        indices: list[int],
        kind: str,
    ) -> torch.Tensor | None:
        key = component.get(f"{kind}_key") or component.get("key")
        if not key:
            return None
        value = _select_feature(parquet, str(key), indices, _component_raw_slice(component, kind))
        scale = component.get(f"{kind}_scale")
        offset = component.get(f"{kind}_offset")
        if scale is not None:
            value = value * torch.as_tensor(scale, dtype=value.dtype, device=value.device)
        if offset is not None:
            value = value + torch.as_tensor(offset, dtype=value.dtype, device=value.device)
        return value

    def _canonical_pose_input(self, component: dict[str, Any], kind: str) -> str:
        return str(
            component.get(f"{kind}_pose_input")
            or component.get("pose_input")
            or self.canonical_adapter.get(f"{kind}_pose_input")
            or (self.canonical_adapter.get("action_pose_input") if kind == "action" else None)
            or self.canonical_adapter.get("pose_input")
            or "xyz_rotvec"
        )

    def _canonical_frame_transform(self, component: dict[str, Any], kind: str) -> dict[str, Any]:
        return _merge_frame_transform(self.canonical_adapter, component, kind)

    def _canonical_transform_pose(
        self,
        pose: torch.Tensor,
        component: dict[str, Any],
        kind: str,
        pose_input: str,
        *,
        is_delta: bool | None = None,
    ) -> torch.Tensor:
        if is_delta is None:
            is_delta = _pose_is_delta(kind, pose_input, self.canonical_adapter, component)
        return _transform_xyz_rotvec_pose(
            pose,
            self._canonical_frame_transform(component, kind),
            is_delta=bool(is_delta),
        )

    def _canonical_absolute_pose_from_component(
        self,
        parquet: dict[str, torch.Tensor | list[Any]],
        component: dict[str, Any],
        indices: list[int],
        kind: str,
    ) -> torch.Tensor | None:
        pose_input = self._canonical_pose_input(component, kind)
        fk = component.get("fk")
        if isinstance(fk, dict):
            key = fk.get(f"{kind}_joint_key") or fk.get("joint_key")
            if not key:
                return None
            raw_slice = fk.get(f"{kind}_raw_slice") or fk.get("raw_slice")
            joint_values = _select_feature(parquet, str(key), indices, raw_slice)
            pose = _urdf_fk_xyz_rotvec(joint_values, fk)
            return self._canonical_transform_pose(
                pose,
                component,
                kind,
                "xyz_rotvec",
                is_delta=False,
            )

        direct = self._canonical_component_tensor(parquet, component, indices, kind)
        if direct is not None:
            pose = _pose_to_xyz_rotvec(direct, pose_input)
            return self._canonical_transform_pose(pose, component, kind, pose_input, is_delta=False)

        pos_key = component.get(f"{kind}_position_key") or component.get("position_key")
        rot_key = (
            component.get(f"{kind}_rotation_key")
            or component.get(f"{kind}_orientation_key")
            or component.get("rotation_key")
            or component.get("orientation_key")
        )
        if not pos_key or not rot_key:
            return None

        pos_slice = component.get(f"{kind}_position_slice") or component.get("position_slice")
        rot_slice = (
            component.get(f"{kind}_rotation_slice")
            or component.get(f"{kind}_orientation_slice")
            or component.get("rotation_slice")
            or component.get("orientation_slice")
        )
        pos = _select_feature(parquet, str(pos_key), indices, pos_slice)
        rot = _select_feature(parquet, str(rot_key), indices, rot_slice)
        if pos.shape[-1] != 3:
            raise ValueError(f"Canonical ee position expects 3 dims from {pos_key!r}, got {pos.shape[-1]}")
        if rot.shape[-1] == 4:
            rotvec = _quat_to_rotvec_xyzw(rot) if "xyzw" in pose_input else _quat_to_rotvec_wxyz(rot)
        elif rot.shape[-1] == 3:
            rotvec = _rpy_to_rotvec(rot)
        else:
            raise ValueError(f"Canonical ee rotation expects 3 or 4 dims from {rot_key!r}, got {rot.shape[-1]}")
        pose = torch.cat([pos, rotvec], dim=-1)
        return self._canonical_transform_pose(pose, component, kind, pose_input, is_delta=False)

    def _canonical_pose_from_component(
        self,
        parquet: dict[str, torch.Tensor | list[Any]],
        component: dict[str, Any],
        indices: list[int],
        kind: str,
        next_indices: list[int] | None = None,
    ) -> torch.Tensor | None:
        pose_input = self._canonical_pose_input(component, kind)
        selected_indices = indices
        if kind == "action" and component.get("action_from_next_action"):
            if next_indices is None:
                raise ValueError(f"canonical_adapter for {self.name} uses action_from_next_action without next_indices")
            selected_indices = next_indices

        if kind == "action":
            if component.get("action_from_state_delta"):
                if next_indices is None:
                    raise ValueError(f"canonical_adapter for {self.name} uses action_from_state_delta without next_indices")
                current_pose = self._canonical_absolute_pose_from_component(parquet, component, indices, "state")
                future_pose = self._canonical_absolute_pose_from_component(parquet, component, next_indices, "state")
                if current_pose is None or future_pose is None:
                    return None
                pose = _pose_delta_world_from_transformed_xyz_rotvec(current_pose, future_pose)
                return _format_xyz_rotvec_pose(pose, _pose_output_format(kind, self.canonical_adapter, component))

            semantic = _pose_semantics(kind, self.canonical_adapter, component)
            if semantic in {"absolute", "absolute_target", "target", "target_pose"}:
                current_pose = self._canonical_absolute_pose_from_component(parquet, component, indices, "state")
                target_pose = self._canonical_absolute_pose_from_component(parquet, component, selected_indices, "action")
                if current_pose is None or target_pose is None:
                    return None
                pose = _pose_delta_world_from_transformed_xyz_rotvec(current_pose, target_pose)
                return _format_xyz_rotvec_pose(pose, _pose_output_format(kind, self.canonical_adapter, component))

            state_delta_key = component.get("state_delta_key")
            if state_delta_key:
                if next_indices is None:
                    raise ValueError(f"canonical_adapter for {self.name} uses state_delta_key without next_indices")
                current = _select_feature(parquet, str(state_delta_key), indices, _component_raw_slice(component, "state"))
                future = _select_feature(parquet, str(state_delta_key), next_indices, _component_raw_slice(component, "state"))
                pose = _pose_delta_xyz_rotvec(current, future, pose_input)
                pose = self._canonical_transform_pose(pose, component, kind, pose_input, is_delta=True)
                return _format_xyz_rotvec_pose(pose, _pose_output_format(kind, self.canonical_adapter, component))

            state_future_key = component.get("state_future_key")
            if state_future_key:
                if next_indices is None:
                    raise ValueError(f"canonical_adapter for {self.name} uses state_future_key without next_indices")
                future = _select_feature(parquet, str(state_future_key), next_indices, _component_raw_slice(component, "state"))
                pose = _pose_to_xyz_rotvec(future, pose_input)
                pose = self._canonical_transform_pose(pose, component, kind, pose_input, is_delta=False)
                return _format_xyz_rotvec_pose(pose, _pose_output_format(kind, self.canonical_adapter, component))

        if isinstance(component.get("fk"), dict):
            pose = self._canonical_absolute_pose_from_component(
                parquet,
                component,
                selected_indices,
                kind,
            )
            if pose is None:
                return None
            return _format_xyz_rotvec_pose(
                pose,
                _pose_output_format(kind, self.canonical_adapter, component),
            )

        direct = self._canonical_component_tensor(parquet, component, selected_indices, kind)
        if direct is not None:
            pose = _pose_to_xyz_rotvec(direct, pose_input)
            pose = self._canonical_transform_pose(pose, component, kind, pose_input)
            return _format_xyz_rotvec_pose(pose, _pose_output_format(kind, self.canonical_adapter, component))

        pos_key = component.get(f"{kind}_position_key") or component.get("position_key")
        rot_key = (
            component.get(f"{kind}_rotation_key")
            or component.get(f"{kind}_orientation_key")
            or component.get("rotation_key")
            or component.get("orientation_key")
        )
        if not pos_key or not rot_key:
            return None

        pos_slice = component.get(f"{kind}_position_slice") or component.get("position_slice")
        rot_slice = (
            component.get(f"{kind}_rotation_slice")
            or component.get(f"{kind}_orientation_slice")
            or component.get("rotation_slice")
            or component.get("orientation_slice")
        )
        pos = _select_feature(parquet, str(pos_key), selected_indices, pos_slice)
        rot = _select_feature(parquet, str(rot_key), selected_indices, rot_slice)
        if pos.shape[-1] != 3:
            raise ValueError(f"Canonical ee position expects 3 dims from {pos_key!r}, got {pos.shape[-1]}")
        if rot.shape[-1] == 4:
            pose_input = str(self.canonical_adapter.get("pose_input") or "split_xyz_xyzw")
            rotvec = _quat_to_rotvec_xyzw(rot) if "xyzw" in pose_input else _quat_to_rotvec_wxyz(rot)
        elif rot.shape[-1] == 3:
            rotvec = _rpy_to_rotvec(rot)
        else:
            raise ValueError(f"Canonical ee rotation expects 3 or 4 dims from {rot_key!r}, got {rot.shape[-1]}")
        pose = torch.cat([pos, rotvec], dim=-1)
        pose = self._canonical_transform_pose(pose, component, kind, pose_input)
        return _format_xyz_rotvec_pose(pose, _pose_output_format(kind, self.canonical_adapter, component))

    def _canonical_project(
        self,
        parquet: dict[str, torch.Tensor | list[Any]],
        indices: list[int],
        kind: str,
        next_indices: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, dim_mask, _ = self._canonical_project_with_validity(
            parquet,
            indices,
            kind,
            next_indices,
        )
        return out, dim_mask

    def _action_dimension_loss_weight(self) -> torch.Tensor:
        weight = torch.ones(int(self.canonical_dim), dtype=torch.float32)
        for slot in self.canonical_adapter["slots"].values():
            gripper = slot.get("gripper")
            if gripper is None:
                continue
            target_slice = (
                gripper.get("action_target_slice") or gripper["target_slice"]
            )
            start, end = map(int, target_slice)
            weight[start:end] = self.spec.action_gripper_loss_weight
        return weight

    def _canonical_project_with_validity(
        self,
        parquet: dict[str, torch.Tensor | list[Any]],
        indices: list[int],
        kind: str,
        next_indices: list[int] | None = None,
        *,
        convert_wrist_action_translation: bool = True,
        regenerate_state_delta_common: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not self.use_canonical_adapter:
            raise RuntimeError("canonical projection requested without canonical_adapter")
        dim = int(self.canonical_dim)
        out = torch.zeros((len(indices), dim), dtype=torch.float32)
        dim_mask = torch.ones(dim, dtype=torch.bool)
        exact_validity = torch.zeros((len(indices), dim), dtype=torch.bool)
        slots = self.canonical_adapter.get("slots")
        if not isinstance(slots, dict):
            raise ValueError(f"canonical_adapter for {self.name} is missing slots")

        has_exact_validity = any(
            isinstance(component, dict)
            and bool(
                component.get(f"{kind}_validity_key")
                or component.get("validity_key")
            )
            for slot_cfg in slots.values()
            if isinstance(slot_cfg, dict)
            for component in slot_cfg.values()
        )

        skip_component_keys = {
            "pad",
            "target_slice",
            "state_target_slice",
            "action_target_slice",
            "notes",
            "note",
        }
        for slot_name, slot_cfg in slots.items():
            if not isinstance(slot_cfg, dict) or slot_cfg.get("pad") is True:
                continue
            for component_name, component in slot_cfg.items():
                if component_name in skip_component_keys:
                    continue
                component = slot_cfg.get(component_name)
                if not isinstance(component, dict) or component.get("pad") is True:
                    continue
                if component.get(f"{kind}_enabled", True) is False:
                    continue
                target_slice = component.get(f"{kind}_target_slice") or component.get("target_slice")
                if target_slice is None:
                    continue
                if component_name == "ee":
                    values = self._canonical_pose_from_component(parquet, component, indices, kind, next_indices)
                elif kind == "action" and component.get("action_from_next_state"):
                    if next_indices is None:
                        raise ValueError(f"canonical_adapter for {self.name} uses action_from_next_state without next_indices")
                    values = self._canonical_component_tensor(parquet, component, next_indices, "state")
                elif kind == "action" and component.get("action_from_next_action"):
                    if next_indices is None:
                        raise ValueError(f"canonical_adapter for {self.name} uses action_from_next_action without next_indices")
                    values = self._canonical_component_tensor(parquet, component, next_indices, "action")
                else:
                    values = self._canonical_component_tensor(parquet, component, indices, kind)
                if values is None:
                    continue
                _assign_target(out, dim_mask, target_slice, values)
                if has_exact_validity:
                    validity_key = component.get(
                        f"{kind}_validity_key"
                    ) or component.get("validity_key")
                    if validity_key:
                        validity_slice = (
                            component.get(f"{kind}_validity_raw_slice")
                            or component.get("validity_raw_slice")
                            or _component_raw_slice(component, kind)
                        )
                        selected = _select_rows(parquet, str(validity_key), indices)
                        if not isinstance(selected, torch.Tensor):
                            raise TypeError(
                                f"Column {validity_key!r} is not numeric and cannot be used as validity."
                            )
                        validity = _slice_last_dim(
                            selected, validity_slice
                        ).to(torch.bool)
                    else:
                        validity = torch.ones_like(values, dtype=torch.bool)
                    validity_dim_mask = torch.ones(dim, dtype=torch.bool)
                    _assign_target(
                        exact_validity,
                        validity_dim_mask,
                        target_slice,
                        validity,
                    )
        validity = exact_validity if has_exact_validity else None
        if (
            kind == "action"
            and str(
                self.canonical_adapter.get(
                    "action_pose_semantics", "stored_delta"
                )
            ).strip().lower()
            == "state_delta_common"
            and regenerate_state_delta_common
        ):
            if next_indices is None:
                raise ValueError(
                    f"Dataset {self.name} state_delta_common action semantics "
                    "requires next_indices."
                )
            start_state, _, start_state_validity = self._canonical_project_with_validity(
                parquet, indices, "state"
            )
            end_state, _, end_state_validity = self._canonical_project_with_validity(
                parquet, next_indices, "state"
            )
            out, validity = self._replace_wrist_actions_from_states(
                out,
                start_state,
                end_state,
                start_state_validity,
                end_state_validity,
                validity,
            )
        elif (
            kind == "action"
            and convert_wrist_action_translation
            and getattr(
                self,
                "action_translation_frame",
                str(
                    self.canonical_adapter.get(
                        "action_translation_frame", "source"
                    )
                ).strip().lower(),
            )
            == "start_observation_common"
        ):
            start_state, _, start_state_validity = self._canonical_project_with_validity(
                parquet,
                indices,
                "state",
            )
            out, validity = self._convert_wrist_action_translation(
                out,
                start_state,
                start_state_validity,
                validity,
            )
        return out, dim_mask, validity

    def _replace_wrist_actions_from_states(
        self,
        action: torch.Tensor,
        start_state: torch.Tensor,
        end_state: torch.Tensor,
        start_state_validity: torch.Tensor | None,
        end_state_validity: torch.Tensor | None,
        action_validity: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Generate robot-semantic pose actions from absolute common-frame states."""

        slots = self.canonical_adapter.get("slots")
        if not isinstance(slots, dict):
            raise ValueError(f"canonical_adapter for {self.name} is missing slots")
        converted = action.clone()
        converted_validity = (
            None if action_validity is None else action_validity.clone()
        )
        for slot_name, slot in slots.items():
            if not isinstance(slot, dict) or slot.get("pad") is True:
                continue
            pose = slot.get("pose")
            if not isinstance(pose, dict) or pose.get("pad") is True:
                continue
            state_slice = pose.get("state_target_slice") or pose.get("target_slice")
            action_slice = pose.get("action_target_slice") or pose.get("target_slice")
            if (
                not isinstance(state_slice, (list, tuple))
                or len(state_slice) != 2
                or not isinstance(action_slice, (list, tuple))
                or len(action_slice) != 2
            ):
                raise ValueError(
                    f"Dataset {self.name} slot {slot_name!r} lacks pose slices."
                )
            state_start, state_end = map(int, state_slice)
            action_start, action_end = map(int, action_slice)
            current_pose = _xyz_rot6d_to_xyz_rotvec(
                start_state[:, state_start:state_end]
            )
            future_pose = _xyz_rot6d_to_xyz_rotvec(
                end_state[:, state_start:state_end]
            )
            converted[:, action_start:action_end] = (
                _pose_delta_world_from_transformed_xyz_rotvec(
                    current_pose, future_pose
                )
            )
            if (
                converted_validity is not None
                and start_state_validity is not None
                and end_state_validity is not None
            ):
                pose_valid = (
                    start_state_validity[:, state_start:state_end].all(dim=-1)
                    & end_state_validity[:, state_start:state_end].all(dim=-1)
                )
                converted_validity[:, action_start:action_end] &= pose_valid[:, None]
        return converted, converted_validity

    def _convert_wrist_action_translation(
        self,
        action: torch.Tensor,
        start_state: torch.Tensor,
        start_state_validity: torch.Tensor | None,
        action_validity: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply the production compact-wrist translation contract once."""

        action_translation_frame = getattr(
            self,
            "action_translation_frame",
            str(
                self.canonical_adapter.get("action_translation_frame", "source")
            ).strip().lower(),
        )
        if action_translation_frame != "start_observation_common":
            return action, action_validity
        slots = self.canonical_adapter.get("slots")
        if not isinstance(slots, dict):
            raise ValueError(f"canonical_adapter for {self.name} is missing slots")
        converted = action.clone()
        converted_validity = (
            None if action_validity is None else action_validity.clone()
        )
        for slot_name, slot in slots.items():
            if not isinstance(slot, dict) or slot.get("pad") is True:
                continue
            pose = slot.get("pose")
            if not isinstance(pose, dict) or pose.get("pad") is True:
                continue
            state_slice = pose.get("state_target_slice") or pose.get("target_slice")
            action_slice = pose.get("action_target_slice") or pose.get("target_slice")
            if (
                not isinstance(state_slice, (list, tuple))
                or len(state_slice) != 2
                or not isinstance(action_slice, (list, tuple))
                or len(action_slice) != 2
            ):
                raise ValueError(
                    f"Dataset {self.name} slot {slot_name!r} requires state/action "
                    "target slices for start_observation_common conversion."
                )
            state_start, state_end = map(int, state_slice)
            action_start, action_end = map(int, action_slice)
            converted[:, action_start:action_end] = _eef_local_translation_to_common(
                converted[:, action_start:action_end],
                start_state[:, state_start:state_end],
            )
            if converted_validity is not None and start_state_validity is not None:
                pose_valid = start_state_validity[:, state_start:state_end].all(
                    dim=-1
                )
                converted_validity[:, action_start:action_end] &= pose_valid[:, None]
        return converted, converted_validity

    def _canonical_action_delta_from_states(
        self,
        current_state: torch.Tensor,
        future_state: torch.Tensor,
        dim_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise RuntimeError(
            "_canonical_action_delta_from_states is deprecated. "
            "Use _canonical_project(..., kind='action') so state/action slices can differ."
        )

    def __len__(self) -> int:
        return int(sum(self.episode_lengths))

    def valid_start_counts(self, allow_padding_at_end: bool = False) -> np.ndarray:
        cache = getattr(self, "_valid_start_counts_cache", None)
        if cache is None:
            cache = {}
            self._valid_start_counts_cache = cache
        cache_key = bool(allow_padding_at_end)
        if cache_key in cache:
            return cache[cache_key]

        if not self.subtask_action_segments and self.frame_filter_path is None:
            if allow_padding_at_end:
                counts = np.maximum(self.trajectory_lengths, 0).astype(np.int64)
            else:
                counts = np.maximum(
                    self.trajectory_lengths - int(self.max_delta_index), 0
                ).astype(np.int64)
        else:
            counts = []
            for trajectory_pos, episode_index in enumerate(self.trajectory_ids):
                episode_len = int(self.trajectory_lengths[int(trajectory_pos)])
                intervals = self._valid_start_intervals_for_episode(
                    int(episode_index),
                    episode_len,
                    allow_padding_at_end,
                )
                counts.append(sum(end - start + 1 for start, end in intervals))
            counts = np.asarray(counts, dtype=np.int64)
        cache[cache_key] = counts
        return counts

    def max_start_for_trajectory_pos(self, trajectory_pos: int, allow_padding_at_end: bool = False) -> int:
        if not self.subtask_action_segments and self.frame_filter_path is None:
            length = int(self.trajectory_lengths[int(trajectory_pos)])
            if allow_padding_at_end:
                return length - 1
            return length - 1 - int(self.max_delta_index)
        episode_index = int(self.trajectory_ids[int(trajectory_pos)])
        episode_len = int(self.trajectory_lengths[int(trajectory_pos)])
        intervals = self._valid_start_intervals_for_episode(
            episode_index,
            episode_len,
            allow_padding_at_end,
        )
        return max((end for _, end in intervals), default=-1)

    def get_episode_data(self, selected_episode_pos: int) -> dict[str, torch.Tensor | list[Any]]:
        episode_index = self.selected_episodes[selected_episode_pos]
        return self._load_episode_parquet(episode_index)

    def get_step_item(
        self,
        episode_index: int,
        frame_idx: int,
        *,
        parquet: dict[str, torch.Tensor | list[Any]] | None = None,
        text_context_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> dict[str, Any]:
        episode_meta_len = int(self.episodes_dict[episode_index]["length"])
        if parquet is None:
            parquet = self._load_episode_parquet(episode_index)
        episode_start = self.episode_start_frame(int(episode_index))
        parquet_rows = _parquet_num_rows(parquet)
        episode_len = min(episode_meta_len, max(0, parquet_rows - episode_start))
        if episode_len <= 0:
            raise RuntimeError(f"Episode {episode_index} has no readable rows.")
        frame_idx = max(0, min(episode_len - 1, int(frame_idx)))

        segment_end = self._window_segment_end(
            int(episode_index), episode_len, frame_idx
        )

        retimed = None
        if self._uses_frozen_camera_chunks() or self.slow_motion_factor != 1.0:
            window_reader = self._frozen_camera_windows if self._uses_frozen_camera_chunks() else self._slow_motion_canonical_windows
            retimed = window_reader(
                parquet,
                int(episode_index),
                torch.tensor([frame_idx], dtype=torch.long),
                segment_end,
                episode_len,
            )
            state = retimed["state"][0]
            action = retimed["action"][0]
            state_pad = retimed["state_is_pad"][0]
            action_pad = retimed["action_is_pad"][0]
            state_dim_is_pad = retimed["state_dim_is_pad"]
            action_dim_is_pad = retimed["action_dim_is_pad"]
            state_mask = retimed["state_mask"][0]
            action_mask = retimed["action_mask"][0]
            nearest_local = torch.floor(retimed["source_times"][0] + 0.5).to(
                torch.long
            )
            source_state_indices = self.source_frame_indices(
                episode_index, nearest_local
            )
        else:
            state_indices, state_pad = self._query_indices(
                frame_idx, segment_end, self.num_frames_per_sample
            )
            action_indices, action_pad = self._query_indices(
                frame_idx, segment_end, self.action_size
            )
            source_state_indices = self.source_frame_indices(episode_index, state_indices)
            source_action_indices = self.source_frame_indices(episode_index, action_indices)
            action_next_raw_indices = [
                idx + self.global_sample_stride for idx in action_indices
            ]
            action_next_pad = torch.as_tensor(
                [idx >= segment_end for idx in action_next_raw_indices],
                dtype=torch.bool,
            )
            action_next_local_indices = [
                min(segment_end - 1, idx) for idx in action_next_raw_indices
            ]
            source_action_next_indices = self.source_frame_indices(episode_index, action_next_local_indices)

            action_clean = self.clean_frame_mask(
                int(episode_index),
                action_indices,
                episode_len=episode_len,
            )
            next_clean = self.clean_frame_mask(
                int(episode_index),
                action_next_local_indices,
                episode_len=episode_len,
            )
            action_pad = action_pad | action_next_pad | ~(action_clean & next_clean)

            if self.use_canonical_adapter:
                state, state_dim_is_pad, state_mask = self._canonical_project_with_validity(
                    parquet, source_state_indices, "state"
                )
                action, action_dim_is_pad, action_mask = self._canonical_project_with_validity(
                    parquet,
                    source_action_indices,
                    "action",
                    source_action_next_indices,
                )
            else:
                state, state_dim_is_pad = _pad_last_dim(_select_rows_concat(parquet, self.state_keys, source_state_indices), self.state_target_dim)
                action, action_dim_is_pad = _pad_last_dim(_select_rows_concat(parquet, self.action_keys, source_action_indices), self.action_target_dim)
                state_mask = None
                action_mask = None

        action_guard_mask = (
            self._canonical_action_guard_mask(action, action_dim_is_pad)
            if self.use_canonical_adapter and not self._uses_frozen_camera_chunks()
            else None
        )
        if action_guard_mask is not None and action_mask is None:
            # Preserve the legacy all-row guard for canonical robot datasets
            # that do not provide exact per-cell validity.  Compact Ego data
            # always has action_mask and therefore uses per-hand cell guards.
            action_pad |= action_guard_mask.any(dim=-1)

        state_nonfinite = ~torch.isfinite(state).all(dim=-1)
        action_nonfinite = ~torch.isfinite(action).all(dim=-1)
        state_pad = state_pad | state_nonfinite
        action_pad = action_pad | action_nonfinite
        state = torch.nan_to_num(state)
        action = torch.nan_to_num(action)
        if state_mask is not None:
            state_mask &= ~state_pad[:, None]
            state_mask &= ~state_dim_is_pad[None, :]
            state[~state_mask] = 0.0
        if action_mask is not None:
            if action_guard_mask is not None:
                action_mask &= ~action_guard_mask
            action_mask &= ~action_pad[:, None]
            action_mask &= ~action_dim_is_pad[None, :]
            action[~action_mask] = 0.0

        item: dict[str, Any] = {
            "dataset_name": self.name,
            "embodiment": self.spec.embodiment,
            "control_schema": self.spec.control_schema or self.spec.embodiment,
            "stats_group": self.spec.stats_group or self.name,
            "canonical_action_layout": self.canonical_adapter.get("layout", ""),
            "episode_index": torch.tensor(episode_index, dtype=torch.long),
            "sample_frame_index": torch.tensor(frame_idx, dtype=torch.long),
            "source_episode_index": torch.tensor(self.source_episode_index(episode_index), dtype=torch.long),
            "source_frame_index": torch.tensor(self.source_frame_index(episode_index, frame_idx), dtype=torch.long),
            "observation.state": state,
            "action": action,
            "observation.state_is_pad": state_pad,
            "action_is_pad": action_pad,
            "observation.state_dim_is_pad": state_dim_is_pad,
            "action_dim_is_pad": action_dim_is_pad,
        }
        if self.spec.action_gripper_loss_weight != 1.0:
            item["action_dim_loss_weight"] = (
                self._action_dimension_loss_weight()
            )
        if self.action_loss_normalization == "weighted_valid_cells":
            item["action_loss_weighted_valid_cells"] = torch.tensor(True)
        if state_mask is not None:
            item["observation.state_mask"] = state_mask
        if action_mask is not None:
            item["action_mask"] = action_mask
        if self.timestamp_key in parquet:
            if retimed is None:
                item["timestamp"] = _select_rows(parquet, self.timestamp_key, source_state_indices)
            else:
                item["timestamp"] = self._interpolate_parquet_column(
                    parquet,
                    self.timestamp_key,
                    int(episode_index),
                    retimed["lower"][0],
                    retimed["upper"][0],
                    retimed["alpha"][0],
                )
        if self.frame_index_key in parquet:
            item["frame_index"] = _select_rows(parquet, self.frame_index_key, source_state_indices)
        else:
            item["frame_index"] = torch.as_tensor(source_state_indices, dtype=torch.long)
        if retimed is not None:
            item["retimed_frame_index"] = (
                retimed["source_times"][0] + float(episode_start)
            )
        if self.camera_types:
            item["camera_types"] = dict(self.camera_types)
        if self.camera_geometry is not None:
            poses = parquet[self.camera_geometry["pose_column"]]
            valid = parquet[self.camera_geometry["valid_column"]]
            if not isinstance(poses, torch.Tensor) or not isinstance(valid, torch.Tensor):
                raise TypeError(f"Dataset {self.name} camera geometry columns must be numeric.")
            item["camera_geometry"] = {
                "video_key": self.camera_geometry["video_key"],
                "world_from_camera_rows": poses.reshape(-1, 4, 4).to(torch.float32),
                "camera_valid_rows": valid.reshape(-1).to(torch.bool),
                "intrinsics": parquet[CAMERA_INTRINSICS_PARQUET_KEY],
                "episode_start_row": int(episode_start),
            }
        task_index, task = self._episode_task(episode_index, self.source_frame_index(episode_index, frame_idx), parquet)
        item["task_index"] = torch.tensor(task_index, dtype=torch.long)
        item["task"] = task
        prompt = self.prompt_template.format(task=task)
        item["prompt"] = prompt
        if self.spec.local_text_embedding_cache_dir:
            cached_context = (
                text_context_cache.get(prompt)
                if text_context_cache is not None
                else None
            )
            if cached_context is None:
                cached_context = self._get_cached_text_context(
                    prompt,
                    task_index=task_index,
                )
                if text_context_cache is not None:
                    text_context_cache[prompt] = cached_context
            context, context_mask = cached_context
            item["context"] = context
            item["context_mask"] = context_mask
        return item

    def iter_episode_stat_batches(
        self,
        episode_index: int,
        *,
        allow_padding_at_end: bool = False,
        max_windows_per_batch: int = 4096,
        max_start: int | None = None,
    ):
        """Yield canonical state/action windows for one episode in vectorized batches.

        This is intentionally image-free and prompt-free; it mirrors get_step_item's
        state/action construction for normalization stats without recomputing
        overlapping windows one start frame at a time.
        """

        episode_meta_len = int(self.episodes_dict[int(episode_index)]["length"])
        parquet = self._load_episode_parquet(int(episode_index))
        episode_start = self.episode_start_frame(int(episode_index))
        episode_len = min(episode_meta_len, max(0, _parquet_num_rows(parquet) - episode_start))
        if episode_len <= 0:
            raise RuntimeError(f"Episode {episode_index} has no readable rows.")

        valid_intervals = self._valid_start_intervals_for_episode(
            int(episode_index),
            episode_len,
            allow_padding_at_end,
        )
        if max_start is not None:
            limit = min(int(max_start), episode_len - 1)
            valid_intervals = tuple(
                (int(start), min(int(end), limit))
                for start, end in valid_intervals
                if int(start) <= limit
            )
        if not valid_intervals:
            return

        batch_size = max(1, int(max_windows_per_batch))
        for interval_start, interval_end in valid_intervals:
            segment_end = self._window_segment_end(
                int(episode_index), episode_len, int(interval_start)
            )
            for start0 in range(int(interval_start), int(interval_end) + 1, batch_size):
                start1 = min(int(interval_end) + 1, start0 + batch_size)
                starts = torch.arange(start0, start1, dtype=torch.long)
                num_windows = int(starts.numel())

                if self._uses_frozen_camera_chunks():
                    window = self._frozen_camera_windows(parquet, int(episode_index), starts, segment_end, episode_len)
                    yield {
                        "dataset_name": self.name, "stats_group": self.spec.stats_group or self.name,
                        "episode_index": torch.full((num_windows,), int(episode_index), dtype=torch.long),
                        "sample_frame_index": starts,
                        "observation.state": window["state"][:, :1],
                        "observation.state_mask": window["state_mask"][:, :1],
                        "observation.state_is_pad": window["state_is_pad"][:, :1],
                        "observation.state_dim_is_pad": window["state_dim_is_pad"],
                        "action": window["action"], "action_mask": window["action_mask"],
                        "action_is_pad": window["action_is_pad"], "action_dim_is_pad": window["action_dim_is_pad"],
                        "_stats_num_samples": num_windows,
                    }
                    continue
                if self.slow_motion_factor != 1.0:
                    retimed_stats = self._slow_motion_unique_stat_rows(
                        parquet,
                        int(episode_index),
                        starts,
                        segment_end,
                        episode_len,
                        include_state=True,
                    )
                    yield {
                        "dataset_name": self.name,
                        "stats_group": self.spec.stats_group or self.name,
                        "episode_index": torch.full(
                            (num_windows,), int(episode_index), dtype=torch.long
                        ),
                        "sample_frame_index": starts,
                        "observation.state": retimed_stats["state"],
                        "action": retimed_stats["action"],
                        "observation.state_is_pad": retimed_stats["state_is_pad"],
                        "action_is_pad": retimed_stats["action_is_pad"],
                        "observation.state_dim_is_pad": retimed_stats["state_dim_is_pad"],
                        "action_dim_is_pad": retimed_stats["action_dim_is_pad"],
                        "observation.state_mask": retimed_stats["state_mask"],
                        "action_mask": retimed_stats["action_mask"],
                        "_stats_state_row_weights": retimed_stats["state_weights"],
                        "_stats_action_row_weights": retimed_stats["action_weights"],
                        "_stats_num_samples": num_windows,
                    }
                    continue

                state_indices, state_pad = self._query_indices_batch(
                    starts, segment_end, self.num_frames_per_sample
                )
                action_indices, action_pad = self._query_indices_batch(
                    starts, segment_end, self.action_size
                )
                source_state_indices = self.source_frame_indices(int(episode_index), state_indices)
                source_action_indices = self.source_frame_indices(int(episode_index), action_indices)
                action_next_raw = torch.as_tensor(
                    action_indices, dtype=torch.long
                ).add(int(self.global_sample_stride))
                action_next_pad = action_next_raw.ge(segment_end).reshape_as(
                    action_pad
                )
                action_next_indices = action_next_raw.clamp(
                    max=segment_end - 1
                ).tolist()
                source_action_next_indices = self.source_frame_indices(int(episode_index), action_next_indices)
                action_clean = self.clean_frame_mask(int(episode_index), action_indices, episode_len=episode_len)
                next_clean = self.clean_frame_mask(int(episode_index), action_next_indices, episode_len=episode_len)
                action_pad = action_pad | action_next_pad | ~(
                    action_clean.reshape_as(action_pad)
                    & next_clean.reshape_as(action_pad)
                )

                if self.use_canonical_adapter:
                    # Adjacent windows repeat almost every state/action row.
                    # Project each distinct source row (or action/next-action
                    # pair) once and attach its exact multiplicity.  The stats
                    # accumulator consumes these weights, so count, moments,
                    # extrema and reservoir quantiles are identical to the
                    # expanded window stream without doing ~16x redundant EEF
                    # rotation conversions.
                    state_source = np.asarray(source_state_indices, dtype=np.int64)
                    state_valid = ~state_pad.reshape(-1).detach().cpu().numpy().astype(bool)
                    unique_state, state_weights = np.unique(
                        state_source[state_valid],
                        return_counts=True,
                    )
                    state, state_dim_is_pad, state_mask = self._canonical_project_with_validity(
                        parquet,
                        unique_state.tolist(),
                        "state",
                    )

                    action_source = np.asarray(source_action_indices, dtype=np.int64)
                    action_next_source = np.asarray(source_action_next_indices, dtype=np.int64)
                    action_valid = ~action_pad.reshape(-1).detach().cpu().numpy().astype(bool)
                    action_pairs = np.stack(
                        [action_source[action_valid], action_next_source[action_valid]],
                        axis=1,
                    )
                    unique_action_pairs, action_weights = np.unique(
                        action_pairs,
                        axis=0,
                        return_counts=True,
                    )
                    action, action_dim_is_pad, action_mask = self._canonical_project_with_validity(
                        parquet,
                        unique_action_pairs[:, 0].tolist(),
                        "action",
                        unique_action_pairs[:, 1].tolist(),
                    )
                    state_row_weights = torch.as_tensor(state_weights, dtype=torch.long)
                    action_row_weights = torch.as_tensor(action_weights, dtype=torch.long)
                    state_time_is_pad = torch.zeros(len(state_weights), dtype=torch.bool)
                    action_guard_mask = self._canonical_action_guard_mask(
                        action, action_dim_is_pad
                    )
                    action_time_is_pad = ~torch.isfinite(action).all(dim=-1).cpu()
                    if action_mask is None:
                        action_time_is_pad |= action_guard_mask.any(dim=-1).cpu()
                    else:
                        action_mask &= ~action_guard_mask
                else:
                    state_flat, state_dim_is_pad = _pad_last_dim(
                        _select_rows_concat(parquet, self.state_keys, source_state_indices),
                        self.state_target_dim,
                    )
                    action_flat, action_dim_is_pad = _pad_last_dim(
                        _select_rows_concat(parquet, self.action_keys, source_action_indices),
                        self.action_target_dim,
                    )
                    state = state_flat.reshape(num_windows, self.num_frames_per_sample, -1)
                    action = action_flat.reshape(num_windows, self.action_size, -1)
                    state_row_weights = None
                    action_row_weights = None
                    state_time_is_pad = state_pad
                    action_time_is_pad = action_pad
                    state_mask = None
                    action_mask = None

                batch = {
                    "dataset_name": self.name,
                    "stats_group": self.spec.stats_group or self.name,
                    "episode_index": torch.full((num_windows,), int(episode_index), dtype=torch.long),
                    "sample_frame_index": starts,
                    "observation.state": state,
                    "action": action,
                    "observation.state_is_pad": state_time_is_pad,
                    "action_is_pad": action_time_is_pad,
                    "observation.state_dim_is_pad": state_dim_is_pad,
                    "action_dim_is_pad": action_dim_is_pad,
                    "_stats_state_row_weights": state_row_weights,
                    "_stats_action_row_weights": action_row_weights,
                    "_stats_num_samples": num_windows,
                }
                if state_mask is not None:
                    batch["observation.state_mask"] = state_mask
                if action_mask is not None:
                    batch["action_mask"] = action_mask
                yield batch

    def iter_episode_action_stat_batches(
        self,
        episode_index: int,
        *,
        allow_padding_at_end: bool = False,
        max_windows_per_batch: int = 4096,
        max_start: int | None = None,
    ):
        """Yield only canonical action rows for full-data statistics.

        This follows the action half of :meth:`iter_episode_stat_batches`
        exactly, including filtered-frame segments, the configured source
        stride, canonical EEF conversion, and the physical action guard.  It
        deliberately avoids projecting state and never touches video or text.

        Canonical action/source pairs are deduplicated within each window
        batch. ``_stats_action_row_weights`` is their exact multiplicity in
        the expanded training-window stream, so downstream moments and guard
        rates remain identical to explicitly materializing every H32 window.
        """

        if self._uses_frozen_camera_chunks():
            for batch in self.iter_episode_stat_batches(
                episode_index, allow_padding_at_end=allow_padding_at_end,
                max_windows_per_batch=max_windows_per_batch, max_start=max_start,
            ):
                yield {key: value for key, value in batch.items() if not key.startswith("observation.state")}
            return

        episode_meta_len = int(self.episodes_dict[int(episode_index)]["length"])
        parquet = self._load_episode_parquet(int(episode_index))
        episode_start = self.episode_start_frame(int(episode_index))
        episode_len = min(
            episode_meta_len,
            max(0, _parquet_num_rows(parquet) - episode_start),
        )
        if episode_len <= 0:
            raise RuntimeError(f"Episode {episode_index} has no readable rows.")

        valid_intervals = self._valid_start_intervals_for_episode(
            int(episode_index),
            episode_len,
            allow_padding_at_end,
        )
        if max_start is not None:
            limit = min(int(max_start), episode_len - 1)
            valid_intervals = tuple(
                (int(start), min(int(end), limit))
                for start, end in valid_intervals
                if int(start) <= limit
            )
        if not valid_intervals:
            return

        batch_size = max(1, int(max_windows_per_batch))
        for interval_start, interval_end in valid_intervals:
            segment_end = self._window_segment_end(
                int(episode_index), episode_len, int(interval_start)
            )
            for start0 in range(int(interval_start), int(interval_end) + 1, batch_size):
                start1 = min(int(interval_end) + 1, start0 + batch_size)
                starts = torch.arange(start0, start1, dtype=torch.long)
                num_windows = int(starts.numel())

                if self.slow_motion_factor != 1.0:
                    retimed_stats = self._slow_motion_unique_stat_rows(
                        parquet,
                        int(episode_index),
                        starts,
                        segment_end,
                        episode_len,
                        include_state=False,
                    )
                    yield {
                        "dataset_name": self.name,
                        "stats_group": self.spec.stats_group or self.name,
                        "episode_index": int(episode_index),
                        "action": retimed_stats["action"],
                        "action_is_pad": retimed_stats["action_is_pad"],
                        "action_dim_is_pad": retimed_stats["action_dim_is_pad"],
                        "action_mask": retimed_stats["action_mask"],
                        "_stats_action_row_weights": retimed_stats["action_weights"],
                        "_stats_action_pair_indices": retimed_stats["action_pair_indices"],
                        "_stats_num_samples": num_windows,
                    }
                    continue

                action_indices, action_pad = self._query_indices_batch(
                    starts, segment_end, self.action_size
                )
                source_action_indices = self.source_frame_indices(
                    int(episode_index), action_indices
                )
                action_next_raw = torch.as_tensor(
                    action_indices, dtype=torch.long
                ).add(int(self.global_sample_stride))
                action_next_pad = action_next_raw.ge(segment_end).reshape_as(
                    action_pad
                )
                action_next_indices = action_next_raw.clamp(
                    max=segment_end - 1
                ).tolist()
                source_action_next_indices = self.source_frame_indices(
                    int(episode_index), action_next_indices
                )
                action_clean = self.clean_frame_mask(
                    int(episode_index), action_indices, episode_len=episode_len
                )
                next_clean = self.clean_frame_mask(
                    int(episode_index), action_next_indices, episode_len=episode_len
                )
                action_pad = action_pad | action_next_pad | ~(
                    action_clean.reshape_as(action_pad)
                    & next_clean.reshape_as(action_pad)
                )

                action_source = np.asarray(
                    source_action_indices, dtype=np.int64
                )
                action_next_source = np.asarray(
                    source_action_next_indices, dtype=np.int64
                )

                if self.use_canonical_adapter:
                    action_valid = ~action_pad.reshape(-1).detach().cpu().numpy().astype(bool)
                    action_pairs = np.stack(
                        [
                            action_source[action_valid],
                            action_next_source[action_valid],
                        ],
                        axis=1,
                    )
                    unique_action_pairs, action_weights = np.unique(
                        action_pairs,
                        axis=0,
                        return_counts=True,
                    )
                    action, action_dim_is_pad, action_mask = self._canonical_project_with_validity(
                        parquet,
                        unique_action_pairs[:, 0].tolist(),
                        "action",
                        unique_action_pairs[:, 1].tolist(),
                    )
                    action_row_weights = torch.as_tensor(
                        action_weights, dtype=torch.long
                    )
                    action_guard_mask = self._canonical_action_guard_mask(
                        action, action_dim_is_pad
                    )
                    action_time_is_pad = torch.zeros(
                        action.shape[0], dtype=torch.bool
                    )
                    if action_mask is None:
                        action_time_is_pad |= action_guard_mask.any(dim=-1).cpu()
                    else:
                        action_mask &= ~action_guard_mask
                    pair_indices = torch.as_tensor(
                        unique_action_pairs, dtype=torch.long
                    )
                else:
                    action_flat, action_dim_is_pad = _pad_last_dim(
                        _select_rows_concat(
                            parquet, self.action_keys, source_action_indices
                        ),
                        self.action_target_dim,
                    )
                    action = action_flat.reshape(
                        num_windows, self.action_size, -1
                    )
                    action_time_is_pad = action_pad
                    action_row_weights = None
                    action_mask = None
                    pair_indices = torch.as_tensor(
                        np.stack(
                            [action_source, action_next_source], axis=-1
                        ).reshape(-1, 2),
                        dtype=torch.long,
                    )

                batch = {
                    "dataset_name": self.name,
                    "stats_group": self.spec.stats_group or self.name,
                    "episode_index": int(episode_index),
                    "action": action,
                    "action_is_pad": action_time_is_pad,
                    "action_dim_is_pad": action_dim_is_pad,
                    "_stats_action_row_weights": action_row_weights,
                    "_stats_action_pair_indices": pair_indices,
                    "_stats_num_samples": num_windows,
                }
                if action_mask is not None:
                    batch["action_mask"] = action_mask
                yield batch

    def __getitem__(self, idx: int) -> dict[str, Any]:
        episode_index, frame_idx = self._global_to_episode_frame(int(idx))
        return self.get_step_item(episode_index, frame_idx)

    def get_video_for_item(
        self,
        item: dict[str, Any],
        video_key: str | None = None,
        sample_indices: list[int] | tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if not self.video_keys:
            raise RuntimeError("dataset has no video keys")
        video_key = video_key or self.video_key or self.video_keys[0]
        episode_index = int(item["episode_index"].item())
        timestamps = self.resolve_video_timestamps(
            item, video_key, sample_indices
        )
        with self._open_episode_video(episode_index, video_key) as source:
            return _decode_mp4_lerobot(source, timestamps, fps=self.fps)


def safe_hash(input_tuple: tuple[Any, ...]) -> int:
    digest = hashlib.sha256(repr(input_tuple).encode("utf-8")).hexdigest()
    return int(digest, 16) & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF


class MixedPetrelLeRobotDataset(torch.utils.data.Dataset):
    """Map dataset mixture over several LeRobot datasets.

    During training, each global index deterministically samples:
      1. a dataset according to dataset_sampling_weights;
      2. an episode according to trajectory_sampling_weights;
      3. a valid start frame in that episode.

    Weights, repeats and the deterministic epoch sampling are described on the arguments below.
    """

    def __init__(
        self,
        datasets: list[PetrelLeRobotDataset],
        dataset_weights: list[float] | None = None,
        *,
        training: bool = True,
        balance_dataset_weights: bool = False,
        balance_trajectory_weights: bool = True,
        seed: int = 42,
        allow_padding_at_end: bool = False,
        epoch_length: int | None = None,
        eval_episodes_per_dataset: int | None = None,
        eval_frames_per_episode: int | None = None,
        eval_frame_policy: str = "first",
        eval_scope: str = "dataset",
        eval_segments_per_source: int | None = None,
        eval_total_samples: int | None = None,
        eval_fixed_samples: list[dict[str, Any]] | None = None,
        eval_fixed_per_dataset: bool = False,
        eval_fixed_episode_pos: int | None = 0,
        eval_fixed_frame_index: int = 0,
        eval_exclude_from_training: str | None = None,
        validation_steps: list[tuple[int, int, int]] | None = None,
        training_block_size: int = 1,
        training_batch_size_per_rank: int | None = None,
        training_frame_stride: int = 1,
        training_sampling_strategy: str = "random_with_replacement",
        episode_block_tile_size: int = 64,
        bucket_wave_steps: int = 16,
        bucket_wave_apply_dataset_weights: bool = False,
        coverage_min_samples_per_dataset: int = 0,
    ):
        if not datasets:
            raise ValueError("at least one dataset is required")
        self.datasets = datasets
        self.training = bool(training)
        self.balance_dataset_weights = bool(balance_dataset_weights)
        self.balance_trajectory_weights = bool(balance_trajectory_weights)
        self.seed = int(seed)
        self.allow_padding_at_end = bool(allow_padding_at_end)
        self.training_block_size = max(1, int(training_block_size)) if self.training else 1
        self.training_batch_size_per_rank = max(
            self.training_block_size,
            int(training_batch_size_per_rank or self.training_block_size),
        )
        if self.training_batch_size_per_rank % self.training_block_size:
            raise ValueError(
                "training_batch_size_per_rank must be divisible by "
                f"training_block_size, got {self.training_batch_size_per_rank} "
                f"and {self.training_block_size}"
            )
        self.training_frame_stride = max(1, int(training_frame_stride))
        self.training_sampling_strategy = str(training_sampling_strategy).strip().lower()
        self.episode_block_tile_size = max(1, int(episode_block_tile_size))
        self.bucket_wave_steps = max(1, int(bucket_wave_steps))
        # The legacy bucket-wave traversal is capacity-proportional and does
        # not use dataset_sampling_weights.  Keep that exact behavior by
        # default; the world-aligned Ego release opts into hard no-replacement
        # quotas so its six source-family proportions are intentional.
        self.bucket_wave_apply_dataset_weights = bool(
            bucket_wave_apply_dataset_weights
        )
        self.coverage_min_samples_per_dataset = max(
            0, int(coverage_min_samples_per_dataset)
        )
        if self.training_sampling_strategy not in {
            "random_with_replacement",
            "coverage_without_replacement",
            "frame_block_without_replacement",
            "episode_block_without_replacement",
            "episode_tiled_without_replacement",
            "decode_bucket_tiled_without_replacement",
            "bucket_wave_without_replacement",
        }:
            raise ValueError(
                "training_sampling_strategy must be random_with_replacement, "
                "coverage_without_replacement, frame_block_without_replacement, "
                "episode_block_without_replacement, episode_tiled_without_replacement, "
                "decode_bucket_tiled_without_replacement, "
                "or bucket_wave_without_replacement, "
                f"got {training_sampling_strategy!r}"
            )
        if self.training_sampling_strategy == "coverage_without_replacement" and self.training_block_size != 1:
            raise ValueError(
                "coverage_without_replacement requires training_block_size=1; "
                "contiguous block sampling has different capacity constraints"
            )
        self.prefer_sequential_indices = self.training and (
            self.training_block_size > 1
            or self.training_sampling_strategy in {
                "frame_block_without_replacement",
                "episode_block_without_replacement",
                "episode_tiled_without_replacement",
                "decode_bucket_tiled_without_replacement",
                "bucket_wave_without_replacement",
            }
        )
        if (
            self.training_sampling_strategy in {
                "episode_tiled_without_replacement",
                "decode_bucket_tiled_without_replacement",
            }
            and self.episode_block_tile_size % self.training_block_size
        ):
            raise ValueError(
                "episode_block_tile_size must be divisible by training_block_size "
                "for exact tiled coverage, got "
                f"{self.episode_block_tile_size} and {self.training_block_size}"
            )
        # multiprocessing.Value is inherited by persistent DataLoader workers.
        # Updating the epoch in the trainer therefore changes worker-side
        # sampling immediately instead of leaving every worker at epoch zero.
        self._shared_epoch = mp.Value("q", 0, lock=True)
        max_action_dim = max((int(ds.action_dim or 0) for ds in datasets), default=0) or None
        max_state_dim = max((int(ds.state_dim or 0) for ds in datasets), default=0) or None
        for ds in datasets:
            ds.set_target_dims(
                action_target_dim=ds.action_target_dim or max_action_dim,
                state_target_dim=ds.state_target_dim or max_state_dim,
            )
        exclude_mode = str(eval_exclude_from_training or "none").lower()
        reserve_panel = self.training and exclude_mode not in {"", "none", "false", "off"}
        eval_candidate_steps = validation_steps
        if eval_candidate_steps is None and (not self.training or reserve_panel):
            if eval_fixed_samples:
                eval_candidate_steps = self._build_fixed_eval_steps(eval_fixed_samples)
            elif eval_fixed_per_dataset:
                eval_candidate_steps = self._build_per_dataset_fixed_eval_steps(
                    episode_pos=eval_fixed_episode_pos, frame_index=eval_fixed_frame_index,
                )
            elif (eval_episodes_per_dataset is not None or eval_frames_per_episode is not None
                  or eval_segments_per_source is not None or eval_total_samples is not None
                  or str(eval_scope or "dataset").lower() != "dataset"):
                # Allocate the panel from the entire corpus, before removing any training episodes.
                lengths = np.asarray([len(ds) for ds in datasets], dtype=np.float64)
                panel_weights = np.ones(len(datasets)) if dataset_weights is None else np.asarray(dataset_weights)
                panel_weights = panel_weights * (lengths if self.balance_dataset_weights else lengths > 0)
                eval_candidate_steps = self._build_eval_steps(
                    episodes_per_dataset=eval_episodes_per_dataset, frames_per_episode=eval_frames_per_episode,
                    frame_policy=eval_frame_policy, scope=eval_scope, segments_per_source=eval_segments_per_source,
                    total_samples=eval_total_samples, dataset_weights=panel_weights,
                )
        if eval_candidate_steps == [] or (reserve_panel and eval_candidate_steps is None):
            raise ValueError("Requested validation subset contains no windows")
        self.reserved_validation_steps = eval_candidate_steps if reserve_panel else None
        self.excluded_eval_steps: set[tuple[int, int, int]] = set()
        self.excluded_eval_episodes: set[tuple[int, int]] = set()
        if reserve_panel:
            if exclude_mode in {"episode", "episodes", "trajectory", "trajectories"}:
                # Multiple logical episodes can be cuts of the same original recording.
                def recording(ds, ep):
                    locator = ds.episodes_dict[ep].get("source_locator")
                    return ("locator", locator) if locator else (ds.remote_root, ds.source_episode_index(ep))

                held_out = {recording(datasets[i], ep) for i, ep, _ in eval_candidate_steps}
                self.excluded_eval_episodes = {
                    (i, int(ep)) for i, ds in enumerate(datasets) for ep in ds.trajectory_ids
                    if recording(ds, int(ep)) in held_out
                }
            elif exclude_mode in {"sample", "samples", "step", "steps"}:
                self.excluded_eval_steps = set(eval_candidate_steps)
            else:
                raise ValueError(f"Unsupported eval_exclude_from_training={eval_exclude_from_training!r}; use episode/sample/none")

        self.excluded_start_ranks: dict[tuple[int, int], list[int]] = {}
        for ds_pos, ep, frame in sorted(self.excluded_eval_steps):
            ds = datasets[ds_pos]
            bounds = ds._valid_start_intervals_for_episode(
                ep, ds.episodes_dict[ep]["length"], self.allow_padding_at_end,
            )
            rank = 0
            for lo, hi in bounds:
                if lo <= frame <= hi:
                    self.excluded_start_ranks.setdefault((ds_pos, ep), []).append(rank + frame - lo)
                    break
                rank += hi - lo + 1

        if self.training:
            self.dataset_lengths = np.asarray(
                [int(self._training_valid_start_counts(ds_pos).sum()) for ds_pos in range(len(datasets))],
                dtype=np.float64,
            )
        else:
            self.dataset_lengths = np.asarray([len(ds) for ds in datasets], dtype=np.float64)
        weights = np.asarray(dataset_weights if dataset_weights is not None else [1.0] * len(datasets), dtype=np.float64)
        if weights.shape != self.dataset_lengths.shape:
            raise ValueError(f"dataset_weights shape {weights.shape} does not match datasets {self.dataset_lengths.shape}")
        weights = weights * (self.dataset_lengths > 0)
        if self.balance_dataset_weights:
            weights = weights * self.dataset_lengths
        if float(weights.sum()) <= 0:
            raise ValueError("dataset sampling weights must sum to a positive value")
        self.dataset_sampling_weights = weights / weights.sum()

        self.trajectory_sampling_weights: list[np.ndarray] = []
        if self.training_sampling_strategy not in {
            "frame_block_without_replacement",
            "episode_block_without_replacement",
            "episode_tiled_without_replacement",
            "decode_bucket_tiled_without_replacement",
            "bucket_wave_without_replacement",
        }:
            for ds_pos, ds in enumerate(datasets):
                valid_start_counts = self._training_valid_start_counts(ds_pos).astype(np.float64) if self.training else ds.valid_start_counts(self.allow_padding_at_end).astype(np.float64)
                traj_weights = (valid_start_counts > 0).astype(np.float64)
                if self.balance_trajectory_weights:
                    traj_weights *= valid_start_counts
                if float(traj_weights.sum()) <= 0:
                    if self.training:
                        self.trajectory_sampling_weights.append(np.zeros(len(ds.trajectory_ids), dtype=np.float64))
                        continue
                    raise ValueError(f"dataset {ds.name} has no valid trajectories")
                self.trajectory_sampling_weights.append(traj_weights / traj_weights.sum())

        default_epoch_length = int((self.dataset_lengths * self.dataset_sampling_weights).sum()) if self.training else int(self.dataset_lengths.sum())
        self.epoch_length = int(epoch_length) if epoch_length is not None else max(default_epoch_length, 1)
        self.coverage_dataset_quotas: np.ndarray | None = None
        self.coverage_cumulative_quotas: list[int] | None = None
        self.coverage_trajectory_cumulative_counts: list[list[int]] | None = None
        self.coverage_affine_params: list[tuple[int, int]] | None = None
        if self.training and self.training_sampling_strategy == "coverage_without_replacement":
            self._init_coverage_sampling()
        self.frame_block_total_samples = 0
        self.frame_block_dataset_cumulative_counts: np.ndarray | None = None
        self.frame_block_trajectory_cumulative_counts: list[np.ndarray] | None = None
        self._frame_block_affine_cache: dict[int, tuple[int, int]] = {}
        self.frame_block_world_size = max(
            1, int(os.environ.get("WORLD_SIZE", "1"))
        )
        self.frame_block_group_width = min(4, self.frame_block_world_size)
        if self.training and self.training_sampling_strategy == "frame_block_without_replacement":
            self._init_frame_block_sampling()
            if epoch_length is None:
                global_batch_size = (
                    self.training_block_size * self.frame_block_world_size
                )
                full_global_batches = (
                    self.frame_block_total_samples // global_batch_size
                )
                self.epoch_length = (
                    full_global_batches * global_batch_size
                    if full_global_batches > 0
                    else self.frame_block_total_samples
                )
        self.episode_block_total_samples = 0
        self.episode_block_dropped_samples = 0
        self.episode_block_candidate_blocks = 0
        self.episode_block_full_blocks = 0
        self.episode_block_residual_samples = 0
        self.episode_block_dataset_full_cumulative = np.empty(0, dtype=np.int64)
        self.episode_block_dataset_residual_cumulative = np.empty(0, dtype=np.int64)
        self.episode_block_trajectory_full_cumulative: list[np.ndarray] = []
        self.episode_block_trajectory_residual_cumulative: list[np.ndarray] = []
        self.episode_block_valid_counts: list[np.ndarray] = []
        self._episode_block_affine_cache: dict[int, tuple[int, int]] = {}
        if (
            self.training
            and self.training_sampling_strategy in {
                "episode_block_without_replacement",
                "episode_tiled_without_replacement",
            }
        ):
            self._init_episode_block_sampling(epoch_length)
        self.decode_bucket_keys: list[tuple[Any, ...]] = []
        self.decode_bucket_dataset_positions: list[np.ndarray] = []
        self.decode_bucket_dataset_full_cumulative: list[np.ndarray] = []
        self.decode_bucket_dataset_residual_cumulative: list[np.ndarray] = []
        self.decode_bucket_batch_cumulative = np.empty(0, dtype=np.int64)
        self.decode_bucket_episode_full_blocks = np.empty(0, dtype=np.int64)
        self.decode_bucket_full_blocks = np.empty(0, dtype=np.int64)
        self.decode_bucket_usable_blocks = np.empty(0, dtype=np.int64)
        self.decode_bucket_candidate_batches = 0
        self.decode_bucket_total_samples = 0
        self.decode_bucket_dropped_samples = 0
        self._decode_bucket_batch_affine_cache: dict[int, tuple[int, int]] = {}
        self._decode_bucket_block_affine_cache: dict[
            tuple[int, int], tuple[int, int]
        ] = {}
        if (
            self.training
            and self.training_sampling_strategy
            == "decode_bucket_tiled_without_replacement"
        ):
            self._init_decode_bucket_tiled_sampling(epoch_length)
        self.bucket_wave_world_size = max(
            1, int(os.environ.get("WORLD_SIZE", "1"))
        )
        self.bucket_wave_rank = int(os.environ.get("RANK", "0"))
        self.bucket_wave_local_world_size = max(
            1,
            int(
                os.environ.get(
                    "LOCAL_WORLD_SIZE",
                    os.environ.get(
                        "PROC_PER_NODE", str(self.bucket_wave_world_size)
                    ),
                )
            ),
        )
        if self.bucket_wave_world_size % self.bucket_wave_local_world_size:
            raise ValueError(
                "WORLD_SIZE must be divisible by LOCAL_WORLD_SIZE for "
                "node-source wave sampling"
            )
        self.bucket_wave_num_nodes = (
            self.bucket_wave_world_size // self.bucket_wave_local_world_size
        )
        self.bucket_wave_total_samples = 0
        self.bucket_wave_dropped_samples = 0
        self.bucket_wave_dataset_positions: list[np.ndarray] = []
        self.bucket_wave_dataset_cumulative_counts: list[np.ndarray] = []
        self.bucket_wave_trajectory_cumulative_counts: list[np.ndarray] = []
        self.bucket_wave_dataset_capacities = np.zeros(
            len(self.datasets), dtype=np.int64
        )
        self.bucket_wave_dataset_quotas = np.zeros(
            len(self.datasets), dtype=np.int64
        )
        self.bucket_wave_ids = np.empty(
            (0, self.bucket_wave_num_nodes), dtype=np.int32
        )
        self.bucket_wave_offsets = np.empty(
            (0, self.bucket_wave_num_nodes), dtype=np.int64
        )
        self.bucket_wave_num_steps = np.empty(0, dtype=np.int32)
        self.bucket_wave_cumulative_steps = np.empty(0, dtype=np.int64)
        if (
            self.training
            and self.training_sampling_strategy
            == "bucket_wave_without_replacement"
        ):
            self._init_bucket_wave_sampling(epoch_length)
        self.cumulative_lengths = np.cumsum(self.dataset_lengths.astype(np.int64)).tolist()
        self.eval_steps = None if self.training else eval_candidate_steps

    def set_epoch(self, epoch: int) -> None:
        with self._shared_epoch.get_lock():
            self._shared_epoch.value = int(epoch)

    @property
    def epoch(self) -> int:
        with self._shared_epoch.get_lock():
            return int(self._shared_epoch.value)

    @staticmethod
    def _allocate_coverage_quotas(
        weights: np.ndarray,
        capacities: np.ndarray,
        total: int,
        minimum_per_positive: int = 0,
    ) -> np.ndarray:
        """Largest-remainder allocation with hard per-dataset capacities."""
        capacities = capacities.astype(np.int64, copy=True)
        quotas = np.zeros_like(capacities)
        minimum_per_positive = max(0, int(minimum_per_positive))
        if minimum_per_positive:
            positive = (capacities > 0) & (weights > 0)
            quotas[positive] = np.minimum(
                capacities[positive], minimum_per_positive
            )
        remaining = int(total) - int(quotas.sum())
        if remaining < 0 or remaining > int(capacities.sum()):
            raise ValueError(
                f"coverage epoch_length={total} cannot satisfy minimum_per_positive="
                f"{minimum_per_positive} within total filtered capacity={int(capacities.sum())}"
            )
        while remaining > 0:
            room = capacities - quotas
            active = (room > 0) & (weights > 0)
            if not bool(active.any()):
                raise ValueError(
                    f"could not allocate {remaining} coverage samples within filtered capacities"
                )
            active_weights = np.where(active, weights, 0.0)
            raw = active_weights / float(active_weights.sum()) * float(remaining)
            base = np.minimum(np.floor(raw).astype(np.int64), room)
            added = int(base.sum())
            if added > 0:
                quotas += base
                remaining -= added
                continue
            fractions = raw - np.floor(raw)
            order = sorted(
                np.flatnonzero(active).tolist(),
                key=lambda idx: (-float(fractions[idx]), -float(weights[idx]), int(idx)),
            )
            take = min(remaining, len(order))
            quotas[np.asarray(order[:take], dtype=np.int64)] += 1
            remaining -= take
        return quotas

    @staticmethod
    def _coprime_affine_multiplier(size: int, seed_value: int) -> int:
        size = int(size)
        if size <= 1:
            return 1
        candidate = int(seed_value % size) or 1
        for _ in range(size):
            if math.gcd(candidate, size) == 1:
                return candidate
            candidate += 1
            if candidate >= size:
                candidate = 1
        raise RuntimeError(f"failed to find affine multiplier coprime to {size}")

    def _init_coverage_sampling(self) -> None:
        capacities = self.dataset_lengths.astype(np.int64)
        quotas = self._allocate_coverage_quotas(
            self.dataset_sampling_weights,
            capacities,
            self.epoch_length,
            self.coverage_min_samples_per_dataset,
        )
        self.coverage_dataset_quotas = quotas
        self.coverage_cumulative_quotas = np.cumsum(quotas).astype(np.int64).tolist()
        self.coverage_trajectory_cumulative_counts = []
        self.coverage_affine_params = []
        for ds_pos, ds in enumerate(self.datasets):
            counts = self._training_valid_start_counts(ds_pos).astype(np.int64)
            self.coverage_trajectory_cumulative_counts.append(
                np.cumsum(counts).astype(np.int64).tolist()
            )
            capacity = int(capacities[ds_pos])
            a = self._coprime_affine_multiplier(
                capacity,
                safe_hash((self.seed, ds.name, "coverage_affine_multiplier")),
            )
            b = int(safe_hash((self.seed, ds.name, "coverage_affine_offset")) % max(capacity, 1))
            self.coverage_affine_params.append((a, b))

    def _sample_coverage_training_step(self, index: int) -> tuple[int, int, int]:
        assert self.coverage_dataset_quotas is not None
        assert self.coverage_cumulative_quotas is not None
        assert self.coverage_trajectory_cumulative_counts is not None
        assert self.coverage_affine_params is not None
        if index < 0 or index >= self.epoch_length:
            raise IndexError(f"coverage sample index {index} out of range 0..{self.epoch_length - 1}")
        ds_pos = bisect.bisect_right(self.coverage_cumulative_quotas, int(index))
        ds_start = 0 if ds_pos == 0 else self.coverage_cumulative_quotas[ds_pos - 1]
        local_rank = int(index) - int(ds_start)
        quota = int(self.coverage_dataset_quotas[ds_pos])
        capacity = int(self.dataset_lengths[ds_pos])
        epoch_position = (self.epoch * quota + local_rank) % capacity
        a, b = self.coverage_affine_params[ds_pos]
        flat_rank = (a * epoch_position + b) % capacity

        trajectory_cumulative = self.coverage_trajectory_cumulative_counts[ds_pos]
        traj_pos = bisect.bisect_right(trajectory_cumulative, flat_rank)
        traj_start = 0 if traj_pos == 0 else trajectory_cumulative[traj_pos - 1]
        rank_in_trajectory = int(flat_rank) - int(traj_start)
        ds = self.datasets[ds_pos]
        episode_index = int(ds.trajectory_ids[traj_pos])
        frame_idx = self._training_frame_from_rank(ds_pos, traj_pos, rank_in_trajectory)
        if self._is_training_excluded(ds_pos, episode_index, frame_idx):
            raise RuntimeError(
                "coverage rank mapping selected an excluded validation sample; "
                "use eval_exclude_from_training=none or regenerate the coverage index"
            )
        return ds_pos, episode_index, frame_idx

    def _init_frame_block_sampling(self) -> None:
        counts_by_dataset = [
            self._training_valid_start_counts(ds_pos).astype(np.int64)
            for ds_pos in range(len(self.datasets))
        ]
        self.frame_block_total_samples = int(
            sum(int(counts.sum()) for counts in counts_by_dataset)
        )
        if self.frame_block_total_samples <= 0:
            raise ValueError("frame-block sampling found no valid training windows")
        self.frame_block_dataset_cumulative_counts = np.cumsum(
            [int(counts.sum()) for counts in counts_by_dataset]
        ).astype(np.int64)
        self.frame_block_trajectory_cumulative_counts = [
            np.cumsum(counts).astype(np.int64)
            for counts in counts_by_dataset
        ]

    def _frame_block_affine_params(self, coverage_cycle: int) -> tuple[int, int]:
        cached = self._frame_block_affine_cache.get(int(coverage_cycle))
        if cached is not None:
            return cached
        full_blocks = self.frame_block_total_samples // self.training_block_size
        full_groups = full_blocks // self.frame_block_group_width
        a = self._coprime_affine_multiplier(
            full_groups,
            safe_hash((self.seed, int(coverage_cycle), "frame_block_multiplier")),
        )
        b = int(
            safe_hash((self.seed, int(coverage_cycle), "frame_block_offset"))
            % max(full_groups, 1)
        )
        if len(self._frame_block_affine_cache) >= 8:
            self._frame_block_affine_cache.clear()
        self._frame_block_affine_cache[int(coverage_cycle)] = (a, b)
        return a, b

    def _sample_frame_block_training_step(self, index: int) -> tuple[int, int, int]:
        assert self.frame_block_dataset_cumulative_counts is not None
        assert self.frame_block_trajectory_cumulative_counts is not None
        if index < 0:
            raise IndexError(f"frame-block sample index must be non-negative, got {index}")

        coverage_cycle, cycle_position = divmod(
            int(index), self.frame_block_total_samples
        )
        block_size = self.training_block_size
        full_blocks = self.frame_block_total_samples // block_size
        full_block_samples = full_blocks * block_size
        if cycle_position < full_block_samples:
            block_id, block_offset = divmod(cycle_position, block_size)
            group_width = self.frame_block_group_width
            full_groups = full_blocks // group_width
            grouped_blocks = full_groups * group_width
            if block_id < grouped_blocks:
                group_id, group_offset = divmod(block_id, group_width)
                a, b = self._frame_block_affine_params(coverage_cycle)
                shuffled_group_id = (a * group_id + b) % full_groups
                shuffled_block_id = (
                    shuffled_group_id * group_width + group_offset
                )
            else:
                shuffled_block_id = block_id
            flat_rank = shuffled_block_id * block_size + block_offset
        else:
            # Keep the one partial block at the end of each complete traversal.
            flat_rank = cycle_position

        ds_pos = int(
            np.searchsorted(
                self.frame_block_dataset_cumulative_counts, flat_rank, side="right"
            )
        )
        ds_start = (
            0
            if ds_pos == 0
            else self.frame_block_dataset_cumulative_counts[ds_pos - 1]
        )
        dataset_rank = int(flat_rank) - int(ds_start)
        trajectory_cumulative = self.frame_block_trajectory_cumulative_counts[ds_pos]
        traj_pos = int(np.searchsorted(trajectory_cumulative, dataset_rank, side="right"))
        traj_start = 0 if traj_pos == 0 else trajectory_cumulative[traj_pos - 1]
        rank_in_trajectory = dataset_rank - int(traj_start)

        ds = self.datasets[ds_pos]
        episode_index = int(ds.trajectory_ids[traj_pos])
        frame_idx = self._training_frame_from_rank(ds_pos, traj_pos, rank_in_trajectory)
        return ds_pos, episode_index, frame_idx

    def _init_episode_block_sampling(self, epoch_length: int | None) -> None:
        block_size = self.training_block_size
        full_blocks_by_dataset: list[int] = []
        residuals_by_dataset: list[int] = []

        for ds_pos in range(len(self.datasets)):
            counts = self._training_valid_start_counts(ds_pos).astype(
                np.int64, copy=True
            )
            if float(self.dataset_sampling_weights[ds_pos]) <= 0:
                counts.fill(0)
            full_blocks = counts // block_size
            residuals = counts % block_size
            self.episode_block_valid_counts.append(counts)
            self.episode_block_trajectory_full_cumulative.append(
                np.cumsum(full_blocks, dtype=np.int64)
            )
            self.episode_block_trajectory_residual_cumulative.append(
                np.cumsum(residuals, dtype=np.int64)
            )
            full_blocks_by_dataset.append(int(full_blocks.sum(dtype=np.int64)))
            residuals_by_dataset.append(int(residuals.sum(dtype=np.int64)))

        self.episode_block_dataset_full_cumulative = np.cumsum(
            full_blocks_by_dataset, dtype=np.int64
        )
        self.episode_block_dataset_residual_cumulative = np.cumsum(
            residuals_by_dataset, dtype=np.int64
        )
        self.episode_block_full_blocks = int(sum(full_blocks_by_dataset))
        self.episode_block_residual_samples = int(sum(residuals_by_dataset))
        residual_blocks = self.episode_block_residual_samples // block_size
        total_blocks = self.episode_block_full_blocks + residual_blocks
        self.episode_block_candidate_blocks = total_blocks
        world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
        blocks_per_rank_batch = (
            self.training_batch_size_per_rank // block_size
        )
        global_batch_blocks = world_size * blocks_per_rank_batch
        usable_blocks = (
            total_blocks // global_batch_blocks
        ) * global_batch_blocks
        if epoch_length is not None:
            requested_blocks = int(epoch_length) // block_size
            requested_blocks = (
                requested_blocks // global_batch_blocks
            ) * global_batch_blocks
            usable_blocks = min(usable_blocks, requested_blocks)
        if usable_blocks <= 0:
            raise ValueError(
                "episode-block sampling found no complete global batch"
            )

        self.episode_block_total_samples = usable_blocks * block_size
        active_windows = int(
            sum(counts.sum(dtype=np.int64) for counts in self.episode_block_valid_counts)
        )
        self.episode_block_dropped_samples = (
            active_windows - self.episode_block_total_samples
        )
        self.epoch_length = self.episode_block_total_samples

    def _episode_block_affine_params(self, coverage_cycle: int) -> tuple[int, int]:
        cached = self._episode_block_affine_cache.get(int(coverage_cycle))
        if cached is not None:
            return cached
        total_blocks = self.episode_block_candidate_blocks
        a = self._coprime_affine_multiplier(
            total_blocks,
            safe_hash(
                (self.seed, int(coverage_cycle), "episode_block_multiplier")
            ),
        )
        b = int(
            safe_hash((self.seed, int(coverage_cycle), "episode_block_offset"))
            % total_blocks
        )
        if len(self._episode_block_affine_cache) >= 8:
            self._episode_block_affine_cache.clear()
        self._episode_block_affine_cache[int(coverage_cycle)] = (a, b)
        return a, b

    def _episode_tiled_rank_in_trajectory(
        self,
        *,
        ds_pos: int,
        traj_pos: int,
        episode_block: int,
        block_offset: int,
        coverage_cycle: int,
    ) -> int:
        """Map a block slot to a dispersed, unique rank in an episode.

        Valid starts are partitioned into fixed-size local tiles.  A block
        takes one start from each of ``training_block_size`` temporal strata
        inside its tile.  The same affine permutation is applied to every
        stratum, so full 64-window tiles have an exact 16/16/16 valid-rank
        spacing for block size four.  The permutation changes each coverage
        cycle while preserving a bijection: every full-block valid start is
        visited exactly once.
        """
        block_size = self.training_block_size
        tile_size = self.episode_block_tile_size
        blocks_per_full_tile = tile_size // block_size
        tile_index, block_in_tile = divmod(
            int(episode_block), blocks_per_full_tile
        )
        count = int(self.episode_block_valid_counts[ds_pos][traj_pos])
        tile_start = tile_index * tile_size
        tile_count = min(tile_size, count - tile_start)
        blocks_in_tile = tile_count // block_size
        if not (0 <= block_in_tile < blocks_in_tile):
            raise IndexError(
                "episode tiled block is out of range: "
                f"dataset={ds_pos} trajectory={traj_pos} block={episode_block} "
                f"tile={tile_index} block_in_tile={block_in_tile} "
                f"blocks_in_tile={blocks_in_tile} count={count}"
            )

        stratum = int(block_offset)
        multiplier = self._coprime_affine_multiplier(
            blocks_in_tile,
            safe_hash(
                (
                    self.seed,
                    int(coverage_cycle),
                    int(ds_pos),
                    int(traj_pos),
                    int(tile_index),
                    "episode_tile_multiplier",
                )
            ),
        )
        offset = int(
            safe_hash(
                (
                    self.seed,
                    int(coverage_cycle),
                    int(ds_pos),
                    int(traj_pos),
                    int(tile_index),
                    "episode_tile_offset",
                )
            )
            % blocks_in_tile
        )
        rank_in_stratum = (
            multiplier * block_in_tile + offset
        ) % blocks_in_tile
        return tile_start + stratum * blocks_in_tile + rank_in_stratum

    def _sample_episode_block_training_step(
        self, index: int
    ) -> tuple[int, int, int]:
        if index < 0:
            raise IndexError(
                f"episode-block sample index must be non-negative, got {index}"
            )
        block_size = self.training_block_size
        blocks_per_cycle = self.episode_block_total_samples // block_size
        global_block, block_offset = divmod(int(index), block_size)
        coverage_cycle, block_position = divmod(global_block, blocks_per_cycle)
        a, b = self._episode_block_affine_params(coverage_cycle)
        shuffled_block = (
            a * block_position + b
        ) % self.episode_block_candidate_blocks

        if shuffled_block < self.episode_block_full_blocks:
            ds_pos = int(
                np.searchsorted(
                    self.episode_block_dataset_full_cumulative,
                    shuffled_block,
                    side="right",
                )
            )
            ds_start = (
                0
                if ds_pos == 0
                else int(self.episode_block_dataset_full_cumulative[ds_pos - 1])
            )
            dataset_block = shuffled_block - ds_start
            trajectory_cumulative = (
                self.episode_block_trajectory_full_cumulative[ds_pos]
            )
            traj_pos = int(
                np.searchsorted(
                    trajectory_cumulative, dataset_block, side="right"
                )
            )
            traj_start = (
                0
                if traj_pos == 0
                else int(trajectory_cumulative[traj_pos - 1])
            )
            episode_block = dataset_block - traj_start
            if (
                self.training_sampling_strategy
                == "episode_tiled_without_replacement"
            ):
                rank_in_trajectory = self._episode_tiled_rank_in_trajectory(
                    ds_pos=ds_pos,
                    traj_pos=traj_pos,
                    episode_block=episode_block,
                    block_offset=block_offset,
                    coverage_cycle=coverage_cycle,
                )
            else:
                rank_in_trajectory = (
                    episode_block * block_size + block_offset
                )
        else:
            residual_block = shuffled_block - self.episode_block_full_blocks
            residual_rank = residual_block * block_size + block_offset
            ds_pos = int(
                np.searchsorted(
                    self.episode_block_dataset_residual_cumulative,
                    residual_rank,
                    side="right",
                )
            )
            ds_start = (
                0
                if ds_pos == 0
                else int(
                    self.episode_block_dataset_residual_cumulative[ds_pos - 1]
                )
            )
            dataset_residual_rank = residual_rank - ds_start
            trajectory_cumulative = (
                self.episode_block_trajectory_residual_cumulative[ds_pos]
            )
            traj_pos = int(
                np.searchsorted(
                    trajectory_cumulative,
                    dataset_residual_rank,
                    side="right",
                )
            )
            traj_start = (
                0
                if traj_pos == 0
                else int(trajectory_cumulative[traj_pos - 1])
            )
            residual_offset = dataset_residual_rank - traj_start
            count = int(self.episode_block_valid_counts[ds_pos][traj_pos])
            rank_in_trajectory = (
                (count // block_size) * block_size + residual_offset
            )

        ds = self.datasets[ds_pos]
        episode_index = int(ds.trajectory_ids[traj_pos])
        frame_idx = self._training_frame_from_rank(ds_pos, traj_pos, rank_in_trajectory)
        return ds_pos, episode_index, frame_idx

    @staticmethod
    def _video_codec_family(codec: Any) -> str:
        name = str(codec or "unknown").lower()
        if name in {"av1", "av01"}:
            return "av1"
        # LeRobot metadata may contain either the bitstream codec name or the
        # FFmpeg encoder name.  libx264 still produces H.264, so keeping it in
        # a separate decode bucket can create a source-local Table30v2 wave.
        if name in {"h264", "avc", "avc1", "libx264"}:
            return "h264"
        if name in {"h265", "hevc", "hev1"}:
            return "hevc"
        return name

    def _dataset_decode_bucket(self, ds: PetrelLeRobotDataset) -> tuple[Any, ...]:
        codecs: list[str] = []
        total_pixels = 0
        for video_key in ds.video_keys:
            feature = ds.info.get("features", {}).get(video_key, {})
            video_info = feature.get("info", {})
            shape = feature.get("shape", ())
            height = int(
                video_info.get(
                    "video.height", shape[0] if len(shape) >= 2 else 1
                )
            )
            width = int(
                video_info.get(
                    "video.width", shape[1] if len(shape) >= 2 else 1
                )
            )
            total_pixels += max(1, height * width)
            codecs.append(
                self._video_codec_family(video_info.get("video.codec"))
            )
        pixel_bin = int(
            round(2.0 * math.log2(max(total_pixels, 1) / (640 * 480)))
        )
        storage = str(ds.remote_root).split(":", 1)[0]
        return (
            len(ds.video_keys),
            storage,
            tuple(sorted(codecs)),
            pixel_bin,
        )

    def _init_decode_bucket_tiled_sampling(
        self, epoch_length: int | None
    ) -> None:
        """Build batch-safe, frame-proportional episode-block traversal.

        A physical per-rank batch may only contain datasets with the same
        decoded tensor shape.  In particular, ``vlm_current_images`` keeps
        one image per source camera.  We therefore form rank batches inside a
        decode bucket, but deliberately do not include source or trajectory
        identity in the bucket key.  Rank batches are then globally shuffled,
        which avoids the source waves used by the legacy bucket sampler.

        Inside each episode, every block is an exact no-replacement set of
        temporally dispersed starts produced by
        ``_episode_tiled_rank_in_trajectory``.  Episode residuals are packed
        together only within the same decode bucket.  Only incomplete bucket
        blocks/batches and the final distributed batch alignment are omitted;
        affine permutations rotate those tails across coverage cycles.
        """
        block_size = self.training_block_size
        blocks_per_rank_batch = (
            self.training_batch_size_per_rank // block_size
        )
        if blocks_per_rank_batch <= 0:
            raise ValueError(
                "decode-bucket tiled sampling requires at least one block "
                "per physical rank batch"
            )

        grouped_positions: dict[tuple[Any, ...], list[int]] = {}
        full_blocks_by_dataset: list[int] = []
        residual_samples_by_dataset: list[int] = []
        active_windows = 0
        for ds_pos, ds in enumerate(self.datasets):
            counts = self._training_valid_start_counts(ds_pos).astype(
                np.int64, copy=True
            )
            if float(self.dataset_sampling_weights[ds_pos]) <= 0:
                counts.fill(0)
            full_blocks = counts // block_size
            self.episode_block_valid_counts.append(counts)
            self.episode_block_trajectory_full_cumulative.append(
                np.cumsum(full_blocks, dtype=np.int64)
            )
            # Keep list positions aligned with datasets for shared diagnostics.
            self.episode_block_trajectory_residual_cumulative.append(
                np.cumsum(counts % block_size, dtype=np.int64)
            )
            dataset_full_blocks = int(full_blocks.sum(dtype=np.int64))
            full_blocks_by_dataset.append(dataset_full_blocks)
            residual_samples_by_dataset.append(
                int((counts % block_size).sum(dtype=np.int64))
            )
            active_windows += int(counts.sum(dtype=np.int64))
            if dataset_full_blocks > 0:
                grouped_positions.setdefault(
                    self._dataset_decode_bucket(ds), []
                ).append(ds_pos)

        bucket_batch_counts: list[int] = []
        bucket_full_blocks: list[int] = []
        bucket_episode_full_blocks: list[int] = []
        for bucket_key in sorted(grouped_positions, key=repr):
            dataset_positions = np.asarray(
                grouped_positions[bucket_key], dtype=np.int32
            )
            dataset_blocks = np.asarray(
                [full_blocks_by_dataset[int(pos)] for pos in dataset_positions],
                dtype=np.int64,
            )
            dataset_residuals = np.asarray(
                [
                    residual_samples_by_dataset[int(pos)]
                    for pos in dataset_positions
                ],
                dtype=np.int64,
            )
            episode_full_blocks = int(dataset_blocks.sum(dtype=np.int64))
            residual_blocks = int(
                dataset_residuals.sum(dtype=np.int64)
            ) // block_size
            total_blocks = episode_full_blocks + residual_blocks
            rank_batches = total_blocks // blocks_per_rank_batch
            if rank_batches <= 0:
                continue
            self.decode_bucket_keys.append(bucket_key)
            self.decode_bucket_dataset_positions.append(dataset_positions)
            self.decode_bucket_dataset_full_cumulative.append(
                np.cumsum(dataset_blocks, dtype=np.int64)
            )
            self.decode_bucket_dataset_residual_cumulative.append(
                np.cumsum(dataset_residuals, dtype=np.int64)
            )
            bucket_episode_full_blocks.append(episode_full_blocks)
            bucket_full_blocks.append(total_blocks)
            bucket_batch_counts.append(rank_batches)

        if not bucket_batch_counts:
            raise ValueError(
                "decode-bucket tiled sampling found no complete rank batch"
            )
        self.decode_bucket_full_blocks = np.asarray(
            bucket_full_blocks, dtype=np.int64
        )
        self.decode_bucket_episode_full_blocks = np.asarray(
            bucket_episode_full_blocks, dtype=np.int64
        )
        self.decode_bucket_usable_blocks = np.asarray(
            bucket_batch_counts, dtype=np.int64
        ) * blocks_per_rank_batch
        self.decode_bucket_batch_cumulative = np.cumsum(
            bucket_batch_counts, dtype=np.int64
        )
        self.decode_bucket_candidate_batches = int(
            self.decode_bucket_batch_cumulative[-1]
        )

        world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
        usable_rank_batches = (
            self.decode_bucket_candidate_batches // world_size
        ) * world_size
        if epoch_length is not None:
            requested_rank_batches = (
                int(epoch_length) // self.training_batch_size_per_rank
            )
            requested_rank_batches = (
                requested_rank_batches // world_size
            ) * world_size
            usable_rank_batches = min(
                usable_rank_batches, requested_rank_batches
            )
        if usable_rank_batches <= 0:
            raise ValueError(
                "decode-bucket tiled sampling found no complete global batch"
            )

        self.decode_bucket_total_samples = (
            usable_rank_batches * self.training_batch_size_per_rank
        )
        self.decode_bucket_dropped_samples = (
            active_windows - self.decode_bucket_total_samples
        )
        # Reuse the generic episode-block counters in logs and audits.
        self.episode_block_candidate_blocks = int(
            self.decode_bucket_full_blocks.sum(dtype=np.int64)
        )
        self.episode_block_full_blocks = self.episode_block_candidate_blocks
        self.episode_block_total_samples = self.decode_bucket_total_samples
        self.episode_block_dropped_samples = self.decode_bucket_dropped_samples
        self.epoch_length = self.decode_bucket_total_samples

    def _decode_bucket_batch_affine_params(
        self, coverage_cycle: int
    ) -> tuple[int, int]:
        cached = self._decode_bucket_batch_affine_cache.get(
            int(coverage_cycle)
        )
        if cached is not None:
            return cached
        total = self.decode_bucket_candidate_batches
        multiplier = self._coprime_affine_multiplier(
            total,
            safe_hash(
                (self.seed, int(coverage_cycle), "decode_bucket_batch_multiplier")
            ),
        )
        offset = int(
            safe_hash(
                (self.seed, int(coverage_cycle), "decode_bucket_batch_offset")
            )
            % total
        )
        if len(self._decode_bucket_batch_affine_cache) >= 8:
            self._decode_bucket_batch_affine_cache.clear()
        self._decode_bucket_batch_affine_cache[int(coverage_cycle)] = (
            multiplier,
            offset,
        )
        return multiplier, offset

    def _decode_bucket_block_affine_params(
        self, bucket_pos: int, coverage_cycle: int
    ) -> tuple[int, int]:
        key = (int(bucket_pos), int(coverage_cycle))
        cached = self._decode_bucket_block_affine_cache.get(key)
        if cached is not None:
            return cached
        total = int(self.decode_bucket_full_blocks[bucket_pos])
        multiplier = self._coprime_affine_multiplier(
            total,
            safe_hash(
                (
                    self.seed,
                    int(coverage_cycle),
                    self.decode_bucket_keys[bucket_pos],
                    "decode_bucket_block_multiplier",
                )
            ),
        )
        offset = int(
            safe_hash(
                (
                    self.seed,
                    int(coverage_cycle),
                    self.decode_bucket_keys[bucket_pos],
                    "decode_bucket_block_offset",
                )
            )
            % total
        )
        if len(self._decode_bucket_block_affine_cache) >= 64:
            self._decode_bucket_block_affine_cache.clear()
        self._decode_bucket_block_affine_cache[key] = (multiplier, offset)
        return multiplier, offset

    def _sample_decode_bucket_tiled_training_step(
        self, index: int
    ) -> tuple[int, int, int]:
        if index < 0:
            raise IndexError(
                f"decode-bucket sample index must be non-negative, got {index}"
            )
        coverage_cycle, cycle_position = divmod(
            int(index), self.decode_bucket_total_samples
        )
        rank_batch, offset_in_rank_batch = divmod(
            cycle_position, self.training_batch_size_per_rank
        )
        shuffled_rank_batch, bucket_pos = (
            self._decode_bucket_position_for_rank_batch(
                rank_batch, coverage_cycle
            )
        )
        bucket_batch_start = (
            0
            if bucket_pos == 0
            else int(self.decode_bucket_batch_cumulative[bucket_pos - 1])
        )
        batch_in_bucket = shuffled_rank_batch - bucket_batch_start
        block_in_rank_batch, block_offset = divmod(
            offset_in_rank_batch, self.training_block_size
        )
        logical_bucket_block = (
            batch_in_bucket
            * (self.training_batch_size_per_rank // self.training_block_size)
            + block_in_rank_batch
        )
        block_multiplier, block_affine_offset = (
            self._decode_bucket_block_affine_params(
                bucket_pos, coverage_cycle
            )
        )
        bucket_block = (
            block_multiplier * logical_bucket_block + block_affine_offset
        ) % int(self.decode_bucket_full_blocks[bucket_pos])

        episode_full_blocks = int(
            self.decode_bucket_episode_full_blocks[bucket_pos]
        )
        if bucket_block < episode_full_blocks:
            dataset_cumulative = self.decode_bucket_dataset_full_cumulative[
                bucket_pos
            ]
            dataset_pos_in_bucket = int(
                np.searchsorted(
                    dataset_cumulative, bucket_block, side="right"
                )
            )
            dataset_block_start = (
                0
                if dataset_pos_in_bucket == 0
                else int(dataset_cumulative[dataset_pos_in_bucket - 1])
            )
            ds_pos = int(
                self.decode_bucket_dataset_positions[bucket_pos][
                    dataset_pos_in_bucket
                ]
            )
            dataset_block = bucket_block - dataset_block_start
            trajectory_cumulative = (
                self.episode_block_trajectory_full_cumulative[ds_pos]
            )
            traj_pos = int(
                np.searchsorted(
                    trajectory_cumulative, dataset_block, side="right"
                )
            )
            trajectory_block_start = (
                0
                if traj_pos == 0
                else int(trajectory_cumulative[traj_pos - 1])
            )
            episode_block = dataset_block - trajectory_block_start
            rank_in_trajectory = self._episode_tiled_rank_in_trajectory(
                ds_pos=ds_pos,
                traj_pos=traj_pos,
                episode_block=episode_block,
                block_offset=block_offset,
                coverage_cycle=coverage_cycle,
            )
        else:
            residual_rank = (
                (bucket_block - episode_full_blocks) * self.training_block_size
                + block_offset
            )
            dataset_cumulative = (
                self.decode_bucket_dataset_residual_cumulative[bucket_pos]
            )
            dataset_pos_in_bucket = int(
                np.searchsorted(
                    dataset_cumulative, residual_rank, side="right"
                )
            )
            dataset_residual_start = (
                0
                if dataset_pos_in_bucket == 0
                else int(dataset_cumulative[dataset_pos_in_bucket - 1])
            )
            ds_pos = int(
                self.decode_bucket_dataset_positions[bucket_pos][
                    dataset_pos_in_bucket
                ]
            )
            dataset_residual_rank = residual_rank - dataset_residual_start
            trajectory_cumulative = (
                self.episode_block_trajectory_residual_cumulative[ds_pos]
            )
            traj_pos = int(
                np.searchsorted(
                    trajectory_cumulative,
                    dataset_residual_rank,
                    side="right",
                )
            )
            trajectory_residual_start = (
                0
                if traj_pos == 0
                else int(trajectory_cumulative[traj_pos - 1])
            )
            residual_offset = (
                dataset_residual_rank - trajectory_residual_start
            )
            count = int(self.episode_block_valid_counts[ds_pos][traj_pos])
            rank_in_trajectory = (
                (count // self.training_block_size)
                * self.training_block_size
                + residual_offset
            )
        ds = self.datasets[ds_pos]
        episode_index = int(ds.trajectory_ids[traj_pos])
        frame_idx = self._training_frame_from_rank(ds_pos, traj_pos, rank_in_trajectory)
        return ds_pos, episode_index, frame_idx

    def _decode_bucket_position_for_rank_batch(
        self, rank_batch: int, coverage_cycle: int
    ) -> tuple[int, int]:
        batch_multiplier, batch_offset = (
            self._decode_bucket_batch_affine_params(coverage_cycle)
        )
        shuffled_rank_batch = (
            batch_multiplier * rank_batch + batch_offset
        ) % self.decode_bucket_candidate_batches
        bucket_pos = int(
            np.searchsorted(
                self.decode_bucket_batch_cumulative,
                shuffled_rank_batch,
                side="right",
            )
        )
        return int(shuffled_rank_batch), bucket_pos

    def decode_bucket_replacement_index(self, index: int, attempt: int) -> int:
        """Return a deterministic retry index with collate-compatible shape."""
        coverage_cycle, cycle_position = divmod(
            int(index), self.decode_bucket_total_samples
        )
        original_rank_batch, original_offset = divmod(
            cycle_position, self.training_batch_size_per_rank
        )
        _, bucket_pos = self._decode_bucket_position_for_rank_batch(
            original_rank_batch, coverage_cycle
        )
        bucket_start = (
            0
            if bucket_pos == 0
            else int(self.decode_bucket_batch_cumulative[bucket_pos - 1])
        )
        bucket_end = int(self.decode_bucket_batch_cumulative[bucket_pos])
        bucket_batches = bucket_end - bucket_start
        multiplier, offset = self._decode_bucket_batch_affine_params(
            coverage_cycle
        )
        inverse = pow(
            int(multiplier), -1, self.decode_bucket_candidate_batches
        )
        usable_rank_batches = (
            self.decode_bucket_total_samples
            // self.training_batch_size_per_rank
        )
        start = int(
            safe_hash(
                (
                    self.seed,
                    int(index),
                    int(attempt),
                    "decode_bucket_retry",
                )
            )
            % bucket_batches
        )
        for probe in range(min(bucket_batches, 4096)):
            target_shuffled = bucket_start + (start + probe) % bucket_batches
            target_logical = (
                inverse * (target_shuffled - offset)
            ) % self.decode_bucket_candidate_batches
            if target_logical >= usable_rank_batches:
                continue
            target_offset = int(
                safe_hash(
                    (
                        self.seed,
                        int(index),
                        int(attempt),
                        int(probe),
                        "decode_bucket_retry_offset",
                    )
                )
                % self.training_batch_size_per_rank
            )
            candidate = (
                coverage_cycle * self.decode_bucket_total_samples
                + target_logical * self.training_batch_size_per_rank
                + target_offset
            )
            if candidate != int(index):
                return int(candidate)
        # A tiny synthetic bucket may contain only the original rank batch.
        target_offset = (
            original_offset + max(1, int(attempt)) * self.training_block_size
        ) % self.training_batch_size_per_rank
        return int(
            coverage_cycle * self.decode_bucket_total_samples
            + original_rank_batch * self.training_batch_size_per_rank
            + target_offset
        )

    def _init_bucket_wave_sampling(self, epoch_length: int | None) -> None:
        counts_by_dataset = [
            self._training_valid_start_counts(ds_pos).astype(np.int64)
            for ds_pos in range(len(self.datasets))
        ]
        capacities = np.asarray(
            [int(counts.sum(dtype=np.int64)) for counts in counts_by_dataset],
            dtype=np.int64,
        )
        self.bucket_wave_dataset_capacities = capacities
        quotas = capacities.copy()
        if self.bucket_wave_apply_dataset_weights:
            positive = (capacities > 0) & (self.dataset_sampling_weights > 0)
            if not bool(positive.any()):
                raise ValueError("weighted bucket-wave sampling has no positive capacity")
            proportional_scale = float(
                np.min(
                    capacities[positive]
                    / self.dataset_sampling_weights[positive]
                )
            )
            max_proportional_total = int(
                math.floor(
                    proportional_scale
                    * float(self.dataset_sampling_weights[positive].sum())
                )
            )
            requested_total = (
                max_proportional_total
                if epoch_length is None
                else int(epoch_length)
            )
            if requested_total > max_proportional_total:
                raise ValueError(
                    "weighted bucket-wave epoch_length exceeds the largest "
                    "no-replacement epoch that preserves configured dataset "
                    f"ratios: requested={requested_total}, "
                    f"maximum={max_proportional_total}, "
                    f"capacities={capacities.tolist()}"
                )
            quotas = self._allocate_coverage_quotas(
                self.dataset_sampling_weights,
                capacities,
                requested_total,
            )
        self.bucket_wave_dataset_quotas = quotas
        stream_groups: dict[tuple[tuple[Any, ...], str], list[int]] = {}
        for ds_pos, ds in enumerate(self.datasets):
            if int(quotas[ds_pos]) <= 0:
                continue
            cost_key = self._dataset_decode_bucket(ds)
            source = str(ds.spec.source_name or ds.spec.group_id)
            stream_groups.setdefault((cost_key, source), []).append(ds_pos)

        self.bucket_wave_trajectory_cumulative_counts = [
            np.cumsum(counts).astype(np.int64) for counts in counts_by_dataset
        ]
        stream_cost_keys: list[tuple[Any, ...]] = []
        stream_sources: list[str] = []
        stream_totals: list[int] = []
        for cost_key, source in sorted(stream_groups, key=repr):
            dataset_positions = np.asarray(
                stream_groups[(cost_key, source)], dtype=np.int32
            )
            dataset_counts = np.asarray(
                [
                    int(quotas[int(ds_pos)])
                    for ds_pos in dataset_positions
                ],
                dtype=np.int64,
            )
            self.bucket_wave_dataset_positions.append(dataset_positions)
            self.bucket_wave_dataset_cumulative_counts.append(
                np.cumsum(dataset_counts).astype(np.int64)
            )
            stream_cost_keys.append(cost_key)
            stream_sources.append(source)
            stream_totals.append(int(dataset_counts.sum()))

        node_batch_size = (
            self.bucket_wave_local_world_size * self.training_block_size
        )
        global_batch_size = (
            self.bucket_wave_world_size * self.training_block_size
        )
        full_groups: dict[tuple[Any, ...], list[tuple[int, int, int]]] = {}
        partial_groups: dict[
            tuple[tuple[Any, ...], int], list[tuple[int, int, int]]
        ] = {}
        for stream_id, (cost_key, total) in enumerate(
            zip(stream_cost_keys, stream_totals)
        ):
            node_steps, _ = divmod(total, node_batch_size)
            full_slots, partial_steps = divmod(
                node_steps, self.bucket_wave_steps
            )
            if full_slots:
                full_groups.setdefault(cost_key, []).append(
                    (stream_id, full_slots, 0)
                )
            if partial_steps:
                partial_offset = (
                    full_slots * self.bucket_wave_steps * node_batch_size
                )
                partial_groups.setdefault(
                    (cost_key, partial_steps), []
                ).append((stream_id, 1, partial_offset))

        wave_stream_rows: list[list[int]] = []
        wave_offset_rows: list[list[int]] = []
        wave_steps: list[int] = []
        residual_by_steps: dict[
            int, list[tuple[tuple[Any, ...], int, int]]
        ] = {}

        def append_wave(
            stream_ids: list[int], offsets: list[int], num_steps: int
        ) -> None:
            shift = int(
                safe_hash((self.seed, len(wave_steps), "node_rotation"))
                % self.bucket_wave_num_nodes
            )
            if shift:
                stream_ids = stream_ids[shift:] + stream_ids[:shift]
                offsets = offsets[shift:] + offsets[:shift]
            wave_stream_rows.append(stream_ids)
            wave_offset_rows.append(offsets)
            wave_steps.append(num_steps)

        def build_cost_group_waves(
            cost_key: tuple[Any, ...],
            num_steps: int,
            entries: list[tuple[int, int, int]],
        ) -> None:
            remaining = {stream_id: count for stream_id, count, _ in entries}
            next_offset = {stream_id: offset for stream_id, _, offset in entries}
            ties = {
                stream_id: safe_hash(
                    (self.seed, cost_key, stream_sources[stream_id])
                )
                for stream_id, _, _ in entries
            }
            heap = [
                (-count, ties[stream_id], stream_id)
                for stream_id, count, _ in entries
            ]
            heapq.heapify(heap)
            total_slots = sum(remaining.values())
            slot_size = num_steps * node_batch_size

            def consume(stream_id: int) -> int:
                offset = next_offset[stream_id]
                next_offset[stream_id] += slot_size
                remaining[stream_id] -= 1
                return offset

            while total_slots >= self.bucket_wave_num_nodes:
                chosen_ids: list[int] = []
                chosen_offsets: list[int] = []
                held: list[int] = []
                for _ in range(min(self.bucket_wave_num_nodes, len(heap))):
                    _, _, stream_id = heapq.heappop(heap)
                    chosen_ids.append(stream_id)
                    chosen_offsets.append(consume(stream_id))
                    held.append(stream_id)
                for stream_id in held:
                    if remaining[stream_id] > 0:
                        heapq.heappush(
                            heap,
                            (-remaining[stream_id], ties[stream_id], stream_id),
                        )
                while len(chosen_ids) < self.bucket_wave_num_nodes:
                    _, _, stream_id = heapq.heappop(heap)
                    chosen_ids.append(stream_id)
                    chosen_offsets.append(consume(stream_id))
                    if remaining[stream_id] > 0:
                        heapq.heappush(
                            heap,
                            (-remaining[stream_id], ties[stream_id], stream_id),
                        )
                append_wave(chosen_ids, chosen_offsets, num_steps)
                total_slots -= self.bucket_wave_num_nodes

            while heap:
                _, _, stream_id = heapq.heappop(heap)
                while remaining[stream_id] > 0:
                    residual_by_steps.setdefault(num_steps, []).append(
                        (cost_key, stream_id, consume(stream_id))
                    )

        for cost_key in sorted(full_groups, key=repr):
            build_cost_group_waves(
                cost_key, self.bucket_wave_steps, full_groups[cost_key]
            )
        for cost_key, num_steps in sorted(partial_groups, key=repr):
            build_cost_group_waves(
                cost_key,
                num_steps,
                partial_groups[(cost_key, num_steps)],
            )

        for num_steps, residuals in residual_by_steps.items():
            residuals.sort(key=lambda item: (repr(item[0]), item[1]))
            full_residual = (
                len(residuals) // self.bucket_wave_num_nodes
            ) * self.bucket_wave_num_nodes
            for start in range(0, full_residual, self.bucket_wave_num_nodes):
                group = residuals[start : start + self.bucket_wave_num_nodes]
                append_wave(
                    [item[1] for item in group],
                    [item[2] for item in group],
                    num_steps,
                )

        if not wave_steps:
            raise ValueError("node-source wave sampling found no complete global batch")
        order = np.random.default_rng(
            safe_hash((self.seed, "bucket_wave_order"))
        ).permutation(len(wave_steps))
        self.bucket_wave_ids = np.asarray(
            wave_stream_rows, dtype=np.int32
        )[order]
        self.bucket_wave_offsets = np.asarray(
            wave_offset_rows, dtype=np.int64
        )[order]
        self.bucket_wave_num_steps = np.asarray(wave_steps, dtype=np.int32)[order]
        self.bucket_wave_cumulative_steps = np.cumsum(
            self.bucket_wave_num_steps, dtype=np.int64
        )
        self.bucket_wave_total_samples = int(
            self.bucket_wave_num_steps.sum(dtype=np.int64)
        ) * global_batch_size
        self.bucket_wave_dropped_samples = (
            sum(stream_totals) - self.bucket_wave_total_samples
        )
        available_global_batches = int(self.bucket_wave_cumulative_steps[-1])
        if epoch_length is not None:
            available_global_batches = min(
                available_global_batches,
                int(epoch_length) // global_batch_size,
            )
        self.epoch_length = available_global_batches * global_batch_size

    def _sample_bucket_wave_training_step(
        self, index: int
    ) -> tuple[int, int, int]:
        cycle_position = int(index) % self.epoch_length
        block_id, block_offset = divmod(
            cycle_position, self.training_block_size
        )
        lane = block_id % self.bucket_wave_world_size
        if lane != self.bucket_wave_rank:
            raise RuntimeError(
                f"bucket-wave rank mismatch: process rank={self.bucket_wave_rank}, "
                f"sample lane={lane}, index={index}"
            )
        global_step = block_id // self.bucket_wave_world_size
        wave_pos = int(
            np.searchsorted(
                self.bucket_wave_cumulative_steps, global_step, side="right"
            )
        )
        wave_start_step = (
            0
            if wave_pos == 0
            else int(self.bucket_wave_cumulative_steps[wave_pos - 1])
        )
        step_in_wave = global_step - wave_start_step
        num_steps = int(self.bucket_wave_num_steps[wave_pos])
        node_id, local_lane = divmod(
            lane, self.bucket_wave_local_world_size
        )
        stream_id = int(self.bucket_wave_ids[wave_pos, node_id])
        stream_rank = (
            int(self.bucket_wave_offsets[wave_pos, node_id])
            + local_lane * num_steps * self.training_block_size
            + step_in_wave * self.training_block_size
            + block_offset
        )
        dataset_cumulative = self.bucket_wave_dataset_cumulative_counts[
            stream_id
        ]
        dataset_pos_in_bucket = int(
            np.searchsorted(
                dataset_cumulative, stream_rank, side="right"
            )
        )
        dataset_start = (
            0
            if dataset_pos_in_bucket == 0
            else int(dataset_cumulative[dataset_pos_in_bucket - 1])
        )
        ds_pos = int(
            self.bucket_wave_dataset_positions[stream_id][dataset_pos_in_bucket]
        )
        rank_in_dataset = stream_rank - dataset_start
        if self.bucket_wave_apply_dataset_weights:
            capacity = int(self.bucket_wave_dataset_capacities[ds_pos])
            quota = int(self.bucket_wave_dataset_quotas[ds_pos])
            if not 0 <= rank_in_dataset < quota:
                raise IndexError(
                    f"weighted bucket-wave rank {rank_in_dataset} exceeds "
                    f"dataset quota {quota} for {self.datasets[ds_pos].name}"
                )
            # Select a different contiguous cyclic slice of the full valid
            # stream each epoch.  This avoids permanently taking the earliest
            # episodes while preserving local sequentiality for decoding.
            offset = int(
                safe_hash(
                    (
                        self.seed,
                        self.epoch,
                        self.datasets[ds_pos].name,
                        "bucket_wave_quota_rotation",
                    )
                )
                % capacity
            )
            rank_in_dataset = (rank_in_dataset + offset) % capacity
        trajectory_cumulative = self.bucket_wave_trajectory_cumulative_counts[
            ds_pos
        ]
        traj_pos = int(
            np.searchsorted(
                trajectory_cumulative, rank_in_dataset, side="right"
            )
        )
        trajectory_start = (
            0
            if traj_pos == 0
            else int(trajectory_cumulative[traj_pos - 1])
        )
        ds = self.datasets[ds_pos]
        episode_index = int(ds.trajectory_ids[traj_pos])
        frame_idx = self._training_frame_from_rank(ds_pos, traj_pos, rank_in_dataset - trajectory_start)
        return ds_pos, episode_index, frame_idx

    def _training_valid_start_counts(self, ds_pos: int) -> np.ndarray:
        ds = self.datasets[int(ds_pos)]
        counts = ds.valid_start_counts(self.allow_padding_at_end).astype(np.int64, copy=True)
        if self.excluded_eval_episodes:
            for traj_pos, episode_index in enumerate(ds.trajectory_ids):
                if (int(ds_pos), int(episode_index)) in self.excluded_eval_episodes:
                    counts[traj_pos] = 0
        if self.excluded_start_ranks:
            for pos, ep in enumerate(ds.trajectory_ids):
                counts[pos] -= len(self.excluded_start_ranks.get((ds_pos, int(ep)), ()))
        return counts

    def _training_frame_from_rank(self, ds_pos: int, traj_pos: int, rank: int) -> int:
        ds = self.datasets[ds_pos]
        ep = int(ds.trajectory_ids[traj_pos])
        for excluded in self.excluded_start_ranks.get((ds_pos, ep), ()):
            if rank < excluded:
                break
            rank += 1
        return ds.valid_start_for_trajectory_rank(traj_pos, rank, self.allow_padding_at_end)

    def _is_training_excluded(self, ds_pos: int, episode_index: int, frame_idx: int) -> bool:
        if (int(ds_pos), int(episode_index)) in self.excluded_eval_episodes:
            return True
        if (int(ds_pos), int(episode_index), int(frame_idx)) in self.excluded_eval_steps:
            return True
        return False

    def _resolve_fixed_eval_dataset_pos(self, sample: dict[str, Any]) -> int:
        if "spec_index" in sample:
            pos = int(sample["spec_index"])
            if pos < 0 or pos >= len(self.datasets):
                raise IndexError(f"fixed eval spec_index={pos} out of range for {len(self.datasets)} datasets")
            return pos
        if "dataset_index" in sample:
            pos = int(sample["dataset_index"])
            if pos < 0 or pos >= len(self.datasets):
                raise IndexError(f"fixed eval dataset_index={pos} out of range for {len(self.datasets)} datasets")
            return pos
        name = sample.get("dataset", sample.get("name"))
        if name is None:
            raise KeyError("fixed eval sample needs one of spec_index, dataset_index, dataset, or name")
        matches = [idx for idx, ds in enumerate(self.datasets) if ds.name == str(name)]
        if not matches:
            raise KeyError(f"fixed eval dataset {name!r} not found")
        if len(matches) > 1:
            raise ValueError(f"fixed eval dataset {name!r} is ambiguous; use spec_index instead")
        return matches[0]

    def _build_fixed_eval_steps(self, samples: list[dict[str, Any]]) -> list[tuple[int, int, int]]:
        steps: list[tuple[int, int, int]] = []
        for sample_idx, sample in enumerate(samples):
            if not isinstance(sample, dict):
                raise TypeError(f"fixed eval sample {sample_idx} must be a mapping")
            ds_pos = self._resolve_fixed_eval_dataset_pos(sample)
            ds = self.datasets[ds_pos]
            if "episode_index" in sample:
                episode_index = int(sample["episode_index"])
            else:
                episode_pos = int(sample.get("episode_pos", sample.get("trajectory_pos", 0)))
                if episode_pos < 0 or episode_pos >= len(ds.trajectory_ids):
                    raise IndexError(f"fixed eval episode_pos={episode_pos} out of range for dataset {ds.name}")
                episode_index = int(ds.trajectory_ids[episode_pos])
            if episode_index not in ds.episodes_dict:
                raise KeyError(f"fixed eval episode_index={episode_index} not found in dataset {ds.name}")
            traj_matches = np.where(ds.trajectory_ids == episode_index)[0]
            if len(traj_matches) == 0:
                raise KeyError(f"fixed eval episode_index={episode_index} is not selected in dataset {ds.name}")
            traj_pos = int(traj_matches[0])
            max_start = ds.max_start_for_trajectory_pos(traj_pos, self.allow_padding_at_end)
            frame_idx = int(sample.get("frame_index", sample.get("start_frame", 0)))
            if frame_idx < 0 or frame_idx > max_start:
                raise IndexError(
                    f"fixed eval frame_index={frame_idx} invalid for dataset={ds.name} "
                    f"episode={episode_index}; valid range is 0..{max_start}"
                )
            steps.append((ds_pos, episode_index, frame_idx))
        return steps

    def _build_per_dataset_fixed_eval_steps(self, *, episode_pos: int | None = 0, frame_index: int = 0) -> list[tuple[int, int, int]]:
        steps: list[tuple[int, int, int]] = []
        for ds_pos, ds in enumerate(self.datasets):
            valid_counts = ds.valid_start_counts(self.allow_padding_at_end)
            valid_positions = [pos for pos, count in enumerate(valid_counts) if int(count) > 0]
            if not valid_positions:
                raise ValueError(f"dataset {ds.name} has no valid trajectory for fixed per-dataset eval")
            if episode_pos is None:
                traj_pos = valid_positions[0]
            else:
                pos = int(episode_pos)
                if pos < 0 or pos >= len(valid_positions):
                    raise IndexError(f"fixed eval episode_pos={pos} out of valid range for dataset {ds.name}")
                traj_pos = valid_positions[pos]
            episode_index = int(ds.trajectory_ids[traj_pos])
            max_start = ds.max_start_for_trajectory_pos(traj_pos, self.allow_padding_at_end)
            frame_idx = int(frame_index)
            if frame_idx < 0 or frame_idx > max_start:
                raise IndexError(
                    f"fixed eval frame_index={frame_idx} invalid for dataset={ds.name} "
                    f"episode={episode_index}; valid range is 0..{max_start}"
                )
            steps.append((ds_pos, episode_index, frame_idx))
        return steps

    def _eval_frame_indices(
        self,
        max_start: int,
        frames_per_episode: int | None,
        frame_policy: str,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        if max_start < 0:
            return []
        n = max(1, int(frames_per_episode or 1))
        policy = str(frame_policy or "first").lower()
        if policy == "first":
            return list(range(0, min(n, max_start + 1)))
        if policy == "middle":
            if n == 1:
                return [max_start // 2]
            values = np.linspace(0, max_start, num=min(n, max_start + 1))
            return sorted({int(round(v)) for v in values})
        if policy == "last":
            start = max(0, max_start - n + 1)
            return list(range(start, max_start + 1))
        if policy == "uniform":
            values = np.linspace(0, max_start, num=min(n, max_start + 1))
            return sorted({int(round(v)) for v in values})
        if policy == "random":
            rng = rng or np.random.default_rng(self.seed)
            count = min(n, max_start + 1)
            return sorted(int(v) for v in rng.choice(max_start + 1, size=count, replace=False))
        raise ValueError(f"Unsupported eval_frame_policy={frame_policy!r}; use first/middle/last/uniform/random")

    @staticmethod
    def _allocate_eval_counts(weights: list[float], total: int) -> list[int]:
        weights_arr = np.asarray(weights, dtype=np.float64)
        counts = np.zeros(len(weights_arr), dtype=np.int64)
        total = max(0, int(total))
        positive = weights_arr > 0
        if total <= 0 or not bool(positive.any()):
            return counts.tolist()

        remaining_total = total
        if total >= int(positive.sum()):
            counts[positive] = 1
            remaining_total -= int(positive.sum())

        if remaining_total > 0:
            active_weights = np.where(positive, weights_arr, 0.0)
            raw = active_weights / float(active_weights.sum()) * float(remaining_total)
            add = np.floor(raw).astype(np.int64)
            counts += add
            remainder = remaining_total - int(add.sum())
            if remainder > 0:
                fractions = raw - add
                order = np.argsort(-fractions)
                for idx in order[:remainder]:
                    if positive[int(idx)]:
                        counts[int(idx)] += 1
        return counts.tolist()

    def _sample_one_source_eval_step(self, group_id: Any, ds_positions: list[int], sample_index: int) -> tuple[int, int, int] | None:
        valid_totals = []
        for ds_pos in ds_positions:
            counts = self.datasets[ds_pos].valid_start_counts(self.allow_padding_at_end).astype(np.float64)
            valid_totals.append(float(counts.sum()))
        weights = np.asarray(valid_totals, dtype=np.float64)
        if float(weights.sum()) <= 0:
            return None
        rng = np.random.default_rng(safe_hash(("eval_source", self.seed, group_id, int(sample_index))))
        ds_pos = int(rng.choice(ds_positions, p=weights / weights.sum()))
        ds = self.datasets[ds_pos]
        valid_counts = ds.valid_start_counts(self.allow_padding_at_end).astype(np.float64)
        if float(valid_counts.sum()) <= 0:
            return None
        traj_pos = int(rng.choice(len(ds.trajectory_ids), p=valid_counts / valid_counts.sum()))
        episode_index = int(ds.trajectory_ids[traj_pos])
        frame_idx = ds.sample_valid_start_for_trajectory_pos(
            traj_pos,
            rng,
            self.allow_padding_at_end,
        )
        if frame_idx is None:
            return None
        return ds_pos, episode_index, frame_idx

    def _build_eval_steps(
        self,
        *,
        episodes_per_dataset: int | None = None,
        frames_per_episode: int | None = None,
        frame_policy: str = "first",
        scope: str = "dataset",
        segments_per_source: int | None = None,
        total_samples: int | None = None,
        dataset_weights: np.ndarray,
    ) -> list[tuple[int, int, int]]:
        steps: list[tuple[int, int, int]] = []
        scope = str(scope or "dataset").lower()
        grouped_scopes = {"source", "group", "source_file", "source_type", "type", "source_entry"}
        total_samples_int = None if total_samples in (None, "") else int(total_samples)
        if scope in grouped_scopes or (total_samples_int is not None and total_samples_int > 0):
            groups: dict[Any, list[int]] = {}
            for ds_pos, ds in enumerate(self.datasets):
                if scope in {"source_type", "type", "source_entry"}:
                    key = str(ds.spec.source_name or ds.spec.group_id)
                elif scope in {"dataset", "leaf", "dataset_name"}:
                    key = f"{ds_pos}:{ds.name}"
                else:
                    key = int(ds.spec.group_id)
                groups.setdefault(key, []).append(ds_pos)
            group_items = sorted(groups.items(), key=lambda item: str(item[0]))
            if total_samples_int is not None and total_samples_int > 0:
                group_weights = [sum(float(dataset_weights[ds_pos]) for ds_pos in ds_positions) for _, ds_positions in group_items]
                counts = self._allocate_eval_counts(group_weights, total_samples_int)
                for (group_id, ds_positions), count in zip(group_items, counts):
                    for sample_index in range(int(count)):
                        step = self._sample_one_source_eval_step(group_id, ds_positions, sample_index)
                        if step is not None:
                            steps.append(step)
                return steps

            n = max(1, int(segments_per_source or 1))
            for group_id, ds_positions in group_items:
                for sample_index in range(n):
                    step = self._sample_one_source_eval_step(group_id, ds_positions, sample_index)
                    if step is not None:
                        steps.append(step)
            return steps

        if scope != "dataset":
            raise ValueError(f"Unsupported eval scope={scope!r}; use dataset/source/source_type")
        for ds_pos, ds in enumerate(self.datasets):
            valid_counts = ds.valid_start_counts(self.allow_padding_at_end)
            valid_positions = [pos for pos, count in enumerate(valid_counts) if int(count) > 0]
            if episodes_per_dataset is not None and int(episodes_per_dataset) > 0:
                valid_positions = valid_positions[: int(episodes_per_dataset)]
            for traj_pos in valid_positions:
                episode_index = int(ds.trajectory_ids[traj_pos])
                max_start = ds.max_start_for_trajectory_pos(traj_pos, self.allow_padding_at_end)
                rng = np.random.default_rng(safe_hash(("eval_dataset", self.seed, int(ds_pos), int(episode_index))))
                for frame_idx in self._eval_frame_indices(max_start, frames_per_episode, frame_policy, rng):
                    steps.append((ds_pos, episode_index, int(frame_idx)))
        return steps

    def __len__(self) -> int:
        if self.eval_steps is not None:
            return len(self.eval_steps)
        return self.epoch_length if self.training else int(self.dataset_lengths.sum())

    def _sample_training_step(self, index: int) -> tuple[int, int, int]:
        if self.training_sampling_strategy == "coverage_without_replacement":
            return self._sample_coverage_training_step(int(index))
        if self.training_sampling_strategy == "frame_block_without_replacement":
            return self._sample_frame_block_training_step(int(index))
        if self.training_sampling_strategy == "episode_block_without_replacement":
            return self._sample_episode_block_training_step(int(index))
        if self.training_sampling_strategy == "episode_tiled_without_replacement":
            return self._sample_episode_block_training_step(int(index))
        if (
            self.training_sampling_strategy
            == "decode_bucket_tiled_without_replacement"
        ):
            return self._sample_decode_bucket_tiled_training_step(int(index))
        if self.training_sampling_strategy == "bucket_wave_without_replacement":
            return self._sample_bucket_wave_training_step(int(index))
        block_size = self.training_block_size
        block_id = int(index) // block_size
        block_offset = int(index) % block_size
        for attempt in range(128):
            rng = np.random.default_rng(safe_hash((self.epoch, int(block_id), self.seed, attempt, "episode_block")))
            dataset_index = int(rng.choice(len(self.datasets), p=self.dataset_sampling_weights))
            ds = self.datasets[dataset_index]
            traj_weights = self.trajectory_sampling_weights[dataset_index]
            if float(traj_weights.sum()) <= 0:
                continue
            traj_pos = int(rng.choice(len(ds.trajectory_ids), p=traj_weights))
            episode_index = int(ds.trajectory_ids[traj_pos])
            span = (block_size - 1) * self.training_frame_stride
            base_frame = ds.sample_valid_start_for_trajectory_pos(
                traj_pos,
                rng,
                self.allow_padding_at_end,
                extra_span=span,
            )
            if base_frame is None:
                continue
            frame_idx = int(base_frame) + block_offset * self.training_frame_stride
            if not self._is_training_excluded(dataset_index, episode_index, frame_idx):
                return dataset_index, episode_index, frame_idx
        raise RuntimeError("could not sample a non-eval training step after 128 attempts")

    def _sample_step(self, index: int) -> tuple[int, int, int]:
        if self.eval_steps is not None:
            if index < 0 or index >= len(self.eval_steps):
                raise IndexError(f"index {index} out of bounds for eval subset length {len(self.eval_steps)}")
            return self.eval_steps[index]
        if self.training:
            return self._sample_training_step(int(index))

        ds_pos = bisect.bisect_right(self.cumulative_lengths, index)
        start = 0 if ds_pos == 0 else self.cumulative_lengths[ds_pos - 1]
        episode_index, frame_idx = self.datasets[ds_pos]._global_to_episode_frame(index - start)
        return ds_pos, int(episode_index), int(frame_idx)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ds_pos, episode_index, frame_idx = self._sample_step(int(idx))
        item = self.datasets[ds_pos].get_step_item(episode_index, frame_idx)
        item["dataset_index"] = torch.tensor(ds_pos, dtype=torch.long)
        return item

    def get_items(self, indices: list[int]) -> list[dict[str, Any]]:
        steps = [self._sample_step(int(index)) for index in indices]
        grouped: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for output_pos, (ds_pos, episode_index, frame_idx) in enumerate(steps):
            grouped.setdefault((ds_pos, episode_index), []).append(
                (output_pos, frame_idx)
            )

        items: list[dict[str, Any] | None] = [None] * len(indices)
        for (ds_pos, episode_index), positions in grouped.items():
            dataset = self.datasets[ds_pos]
            parquet = dataset._load_episode_parquet(episode_index)
            text_context_cache: dict[
                str, tuple[torch.Tensor, torch.Tensor]
            ] = {}
            for output_pos, frame_idx in positions:
                item = dataset.get_step_item(
                    episode_index,
                    frame_idx,
                    parquet=parquet,
                    text_context_cache=text_context_cache,
                )
                item["dataset_index"] = torch.tensor(ds_pos, dtype=torch.long)
                items[output_pos] = item
        return [item for item in items if item is not None]

    def get_video_for_item(self, item: dict[str, Any]) -> torch.Tensor:
        ds_pos = int(item["dataset_index"].item())
        return self.datasets[ds_pos].get_video_for_item(item)


def _distributed_dataset_weights(
    specs: list[DatasetSpec],
    datasets: list[PetrelLeRobotDataset],
    *,
    allow_padding_at_end: bool = False,
) -> list[float]:
    weights = [float(spec.dataset_weight) for spec in specs]
    valid_lengths = [int(ds.valid_start_counts(allow_padding_at_end).sum()) for ds in datasets]
    for group_id in sorted({spec.group_id for spec in specs if spec.distribute_weights}):
        indices = [i for i, spec in enumerate(specs) if spec.group_id == group_id]
        total_len = sum(valid_lengths[i] for i in indices)
        if total_len <= 0:
            continue
        group_weight = float(specs[indices[0]].dataset_weight)
        for i in indices:
            weights[i] = group_weight * (valid_lengths[i] / total_len)
    return weights


def _mixture_dataset_weights(
    specs: list[DatasetSpec],
    datasets: list[PetrelLeRobotDataset],
    mixture_cfg: dict[str, Any],
    *,
    allow_padding_at_end: bool = False,
) -> list[float]:
    mode = str(mixture_cfg.get("dataset_weight_mode", "configured")).strip().lower()
    if mode in {"valid_start_count", "valid_window_count"}:
        return [
            float(ds.valid_start_counts(allow_padding_at_end).sum())
            if float(spec.dataset_weight) > 0
            else 0.0
            for spec, ds in zip(specs, datasets)
        ]
    if mode != "configured":
        raise ValueError(
            f"Unsupported mixture.dataset_weight_mode={mode!r}; "
            "use configured or valid_start_count"
        )
    return _distributed_dataset_weights(
        specs,
        datasets,
        allow_padding_at_end=allow_padding_at_end,
    )

def _read_yaml_or_json(path: Path) -> Any:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _resolve_include_path(path: str | Path, config_dir: Path) -> Path:
    out = Path(path).expanduser()
    if not out.is_absolute():
        out = config_dir / out
    return out


def _merge_config_includes(payload: dict[str, Any], config_dir: Path) -> dict[str, Any]:
    projection_files = payload.get("projection_files", payload.get("projection_file", []))
    if projection_files in (None, ""):
        projection_files = []
    if isinstance(projection_files, (str, Path)):
        projection_files = [projection_files]
    if not isinstance(projection_files, list):
        raise TypeError("projection_file/projection_files must be a path or list of paths")

    for include in projection_files:
        include_path = _resolve_include_path(include, config_dir)
        fragment = _read_yaml_or_json(include_path)
        if not fragment:
            continue
        if not isinstance(fragment, dict):
            raise TypeError(f"Projection include must be a mapping: {include_path}")
        for key in ("canonical_action_space", "control_schemas"):
            if key in fragment:
                existing = payload.get(key)
                value = fragment[key]
                if isinstance(existing, dict) and isinstance(value, dict):
                    merged = dict(existing)
                    merged.update(value)
                    payload[key] = merged
                else:
                    payload[key] = value

    embodiments = dict(payload.get("embodiments", {}) or {})
    for include in payload.get("embodiment_files", []) or []:
        include_path = _resolve_include_path(include, config_dir)
        fragment = _read_yaml_or_json(include_path)
        if not fragment:
            continue
        if not isinstance(fragment, dict):
            raise TypeError(f"Embodiment include must be a mapping: {include_path}")
        if isinstance(fragment.get("embodiments"), dict):
            embodiments.update(fragment["embodiments"])
        elif "name" in fragment:
            fragment = dict(fragment)
            name = str(fragment.pop("name"))
            embodiments[name] = fragment
        else:
            embodiments.update(fragment)
    if embodiments:
        payload["embodiments"] = embodiments

    ego_cfg = payload.get("ego_data", {}) or {}
    if isinstance(ego_cfg, dict):
        ego_enabled = bool(ego_cfg.get("enabled", True))
        ego_source_names = {str(name) for name in ego_cfg.get("source_files", [])}
    else:
        ego_enabled = bool(ego_cfg)
        ego_source_names = set()

    def iter_source_includes(source_files: Any) -> list[str]:
        if source_files in (None, ""):
            return []
        if isinstance(source_files, (list, tuple)):
            return [str(item) for item in source_files]
        if not isinstance(source_files, dict):
            raise TypeError("source_files must be a list or a mapping")

        includes: list[str] = []
        for name, value in source_files.items():
            include = str(name)
            enabled = True
            if isinstance(value, bool):
                enabled = value
            elif isinstance(value, (int, float)):
                enabled = bool(value)
            elif isinstance(value, str):
                text = value.strip().lower()
                if text in {"false", "off", "no", "0", "disabled"}:
                    enabled = False
                elif text in {"true", "on", "yes", "1", "enabled"}:
                    enabled = True
                else:
                    include = value
            elif isinstance(value, dict):
                enabled = bool(value.get("enabled", True))
                include = str(value.get("path", value.get("file", value.get("include", include))))
            elif value is None:
                enabled = False
            else:
                raise TypeError(f"Unsupported source_files.{name!s} value type: {type(value).__name__}")
            if not enabled:
                continue
            if "/" not in include and not Path(include).suffix:
                include = f"sources/{include}.yaml"
            includes.append(include)
        return includes

    sources = list(payload.get("sources", []) or [])
    for include in iter_source_includes(payload.get("source_files", [])):
        include_path = _resolve_include_path(include, config_dir)
        source_file = include_path.stem
        if not ego_enabled and source_file in ego_source_names:
            continue
        fragment = _read_yaml_or_json(include_path)
        if not fragment:
            continue

        def annotate_source(item: Any) -> Any:
            if isinstance(item, dict):
                item = dict(item)
                item.setdefault("_source_file", source_file)
            return item

        if isinstance(fragment, dict) and isinstance(fragment.get("sources"), list):
            sources.extend(annotate_source(item) for item in fragment["sources"])
        elif isinstance(fragment, list):
            sources.extend(annotate_source(item) for item in fragment)
        elif isinstance(fragment, dict):
            sources.append(annotate_source(fragment))
        else:
            raise TypeError(f"Source include must be a mapping or list: {include_path}")
    if sources:
        payload["sources"] = sources

    return payload


def _read_dataset_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}

    payload = _read_yaml_or_json(path)
    if not isinstance(payload, dict):
        return {}
    config_dir = path.resolve().parent
    payload = _merge_config_includes(payload, config_dir)
    payload["_config_dir"] = str(config_dir)
    return payload


def _get_nested(config: dict[str, Any], section: str, key: str, default: Any) -> Any:
    value = config.get(section, {})
    if isinstance(value, dict) and key in value:
        return value[key]
    return default


def _resolved_arg(args_value: Any, config: dict[str, Any], section: str, key: str, default: Any) -> Any:
    return args_value if args_value is not None else _get_nested(config, section, key, default)


def _optional_str(value: Any, default: str | None = None) -> str | None:
    if value is None or value == "":
        return default
    return str(value)


def _parse_format_major(value: Any) -> int | None:
    if value in (None, ""):
        return None
    text = str(value).strip().lower().lstrip("v")
    if text.startswith("lerobot"):
        text = text.replace("lerobot", "").strip("_-v ")
    try:
        return int(text.split(".", 1)[0])
    except ValueError as exc:
        raise ValueError(f"Unsupported format_version={value!r}; use v2 or v3") from exc



def _infer_stats_group(remote_root: str, dataset_name: str, embodiment: str, control_schema: str | None) -> str:
    """Group name for a dataset whose mixture entry sets no `stats_group`."""
    emb = _safe_name(embodiment or "unknown")
    schema = _safe_name(control_schema or "")
    return f"{emb}/{schema}" if schema else emb


def _make_spec(
    item: dict[str, Any] | str,
    args: argparse.Namespace,
    *,
    idx: int,
    group_id: int,
    inherited: dict[str, Any] | None = None,
) -> DatasetSpec:
    inherited = inherited or {}
    if isinstance(item, str):
        item = {"dir": item}

    remotes = inherited.get("_remotes", {}) if isinstance(inherited.get("_remotes"), dict) else {}
    remote_name = str(item.get("remote") or inherited.get("remote") or "")
    remote_base = item.get("remote_base", inherited.get("remote_base"))
    if not remote_base and remote_name:
        if remote_name not in remotes:
            raise KeyError(f"Unknown remote alias {remote_name!r}; available={sorted(remotes)}")
        remote_base = remotes[remote_name]

    base_path = str(item.get("base_path", inherited.get("base_path", ""))).strip("/")
    rel_path = item.get("dir", item.get("path", item.get("relative_path", "")))
    rel_path = str(rel_path).strip("/") if rel_path not in (None, "") else ""

    remote_root = item.get("remote_root", item.get("address", item.get("root")))
    if not remote_root and remote_base:
        parts = [str(remote_base)]
        if base_path:
            parts.append(base_path)
        if rel_path:
            parts.append(rel_path)
        remote_root = petrel_join(parts[0], *parts[1:])
    if not remote_root:
        raise KeyError(f"dataset spec {idx} is missing remote_root or remote/base_path/dir")

    dataset_path = "/".join(part for part in (base_path, rel_path) if part)
    dataset_name = str(item.get("name") or _safe_name(dataset_path or str(remote_root).rstrip('/').rsplit('/', 1)[-1]) or f"dataset_{idx}")
    embodiment = str(item.get("adapter") or item.get("embodiment") or inherited.get("adapter") or inherited.get("embodiment") or "default")

    stats_value = item.get("stats_path", inherited.get("stats_path", "dataset_stats.json"))
    local_stats_value = item.get("local_stats_path", inherited.get("local_stats_path"))
    local_meta_value = item.get("local_meta_dir", inherited.get("local_meta_dir"))
    path_index_value = item.get("path_index_dir", inherited.get("path_index_dir"))
    local_text_cache_value = item.get(
        "local_text_embedding_cache_dir",
        item.get("text_embedding_cache_dir", inherited.get("local_text_embedding_cache_dir", inherited.get("text_embedding_cache_dir"))),
    )

    source_name = item.get(
        "source_name", inherited.get("source_name") or inherited.get("_source_file") or remote_name
    )
    relative_remote = _relative_remote_cache_path(str(remote_root))
    local_meta_value = local_meta_value or _format_template(
        inherited.get("local_meta_dir_template"),
        name=dataset_name,
        path=dataset_path,
        remote=str(remote_root),
        source=source_name,
        relative_remote=relative_remote,
        embodiment=embodiment,
    )
    local_stats_value = local_stats_value or _format_template(
        inherited.get("local_stats_path_template"),
        name=dataset_name,
        path=dataset_path,
        remote=str(remote_root),
        source=source_name,
        relative_remote=relative_remote,
        embodiment=embodiment,
    )
    path_index_value = path_index_value or _format_template(
        inherited.get("path_index_dir_template"),
        name=dataset_name,
        path=dataset_path,
        remote=str(remote_root),
        source=source_name,
        relative_remote=relative_remote,
        embodiment=embodiment,
    )
    local_text_cache_value = local_text_cache_value or _format_template(
        inherited.get("local_text_embedding_cache_dir_template"),
        name=dataset_name,
        path=dataset_path,
        remote=str(remote_root),
        source=source_name,
        relative_remote=relative_remote,
        embodiment=embodiment,
    )

    dataset_weight = float(item.get("dataset_weight", inherited.get("dataset_weight", 1.0)))
    distribute_weights = bool(item.get("distribute_weights", inherited.get("distribute_weights", False)))
    dataset_override = _lookup_weight_override(
        inherited.get("dataset_weight_overrides"),
        [dataset_name, dataset_path, rel_path, remote_root],
    )
    dataset_weight, distribute_weights = _apply_weight_override(dataset_weight, distribute_weights, dataset_override)

    modalities = _merge_mapping(inherited.get("modalities"), item.get("modalities"))
    control_schema = _optional_str(item.get("control_schema", inherited.get("control_schema")))
    stats_group_template = item.get("stats_group_template", inherited.get("stats_group_template"))
    stats_group = item.get("stats_group", inherited.get("stats_group"))
    if not stats_group and stats_group_template:
        body = _infer_stats_group(str(remote_root), dataset_name, embodiment, control_schema).split("/", 1)[-1]
        stats_group = _format_template(
            stats_group_template,
            name=dataset_name,
            path=dataset_path,
            remote=str(remote_root),
            source=source_name,
            relative_remote=relative_remote,
            embodiment=embodiment,
            body=body,
            control_schema=control_schema or "",
        )
    if not stats_group:
        stats_group = _infer_stats_group(str(remote_root), dataset_name, embodiment, control_schema)

    return DatasetSpec(
        name=dataset_name,
        segment_action_text=bool(item.get("segment_action_text", inherited.get("segment_action_text", False))),
        remote_root=str(remote_root),
        conf_path=str(item.get("conf_path") or inherited.get("conf_path") or args.conf),
        stats_path=_optional_str(stats_value),
        local_stats_path=_optional_str(local_stats_value),
        local_meta_dir=_optional_str(local_meta_value),
        path_index_dir=_optional_str(path_index_value),
        require_frame_filter=bool(item.get("require_frame_filter", inherited.get("require_frame_filter", False))),
        require_independent_episode_videos=bool(item.get(
            "require_independent_episode_videos", inherited.get("require_independent_episode_videos", False)
        )),
        local_data_dir=_optional_str(item.get("local_data_dir", inherited.get("local_data_dir"))),
        require_local_data=bool(item.get("require_local_data", inherited.get("require_local_data", False))),
        local_videos=bool(item.get("local_videos", inherited.get("local_videos", False))),
        local_text_embedding_cache_dir=_optional_str(local_text_cache_value),
        text_embedding_cache_naming=str(
            item.get(
                "text_embedding_cache_naming",
                inherited.get("text_embedding_cache_naming", "prompt_sha256"),
            )
        ),
        context_len=int(item.get("context_len", inherited.get("context_len", 128))),
        text_encoder_id=str(item.get("text_encoder_id", inherited.get("text_encoder_id", "wan22ti2v5b"))),
        prompt_template=str(item.get("prompt_template", inherited.get("prompt_template", DEFAULT_PROMPT))),
        task_index_authority=str(
            item.get(
                "task_index_authority",
                inherited.get("task_index_authority", "parquet"),
            )
        ),
        slow_motion_factor=float(item.get("slow_motion_factor", inherited.get("slow_motion_factor", 1.0))),
        action_gripper_loss_weight=float(
            item.get(
                "action_gripper_loss_weight",
                inherited.get("action_gripper_loss_weight", 1.0),
            )
        ),
        action_loss_normalization=str(
            item.get(
                "action_loss_normalization",
                inherited.get(
                    "action_loss_normalization", "legacy_per_sample"
                ),
            )
        ),
        modalities=modalities,
        canonical_adapter=_merge_mapping(inherited.get("canonical_adapter"), item.get("canonical_adapter")),
        format_version=_parse_format_major(item.get("format_version", item.get("format", inherited.get("format_version", inherited.get("format"))))),
        embodiment=embodiment,
        control_schema=control_schema,
        stats_group=_optional_str(stats_group),
        source_name=_optional_str(source_name),
        dataset_weight=dataset_weight,
        distribute_weights=distribute_weights,
        action_target_dim=item.get("action_target_dim", inherited.get("action_target_dim")),
        state_target_dim=item.get("state_target_dim", inherited.get("state_target_dim")),
        group_id=int(group_id),
    )


def _resolve_config_path(path: str | Path, config_dir: str | None) -> Path:
    out = Path(path).expanduser()
    if not out.is_absolute() and config_dir:
        out = Path(config_dir) / out
    return out


def _read_dataset_entries_file(path: str | Path, config_dir: str | None) -> list[dict[str, Any] | str]:
    file_path = _resolve_config_path(path, config_dir)
    if not file_path.exists():
        raise FileNotFoundError(file_path)
    suffix = file_path.suffix.lower()
    if suffix in {".yaml", ".yml", ".json"}:
        if suffix == ".json":
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        else:
            import yaml

            payload = yaml.safe_load(file_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("datasets", payload.get("paths", payload.get("items")))
        if not isinstance(payload, list):
            raise TypeError(f"Dataset list file must contain a list: {file_path}")
        return payload

    entries: list[dict[str, Any] | str] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        entries.append(line)
    return entries


def _dataset_entries_from_group(group: dict[str, Any], config_dir: str | None) -> list[dict[str, Any] | str]:
    entries: list[dict[str, Any] | str] = []
    files = group.get("datasets_files", group.get("datasets_file"))
    if files is not None:
        if isinstance(files, (str, Path)):
            files = [files]
        if not isinstance(files, list):
            raise TypeError("datasets_file/datasets_files must be a path or list of paths")
        for file_path in files:
            entries.extend(_read_dataset_entries_file(file_path, config_dir))

    inline = group.get("datasets")
    if inline is not None:
        if not isinstance(inline, list):
            raise TypeError("datasets must be a list")
        entries.extend(inline)

    return entries or [group]


def _flatten_mixture_specs(args: argparse.Namespace, config: dict[str, Any]) -> list[DatasetSpec] | None:
    mixture = config.get("mixture")
    if not isinstance(mixture, dict) or not isinstance(mixture.get("specs"), list):
        return None

    remotes = config.get("remotes", {}) if isinstance(config.get("remotes"), dict) else {}
    cache_templates = config.get("cache_templates", {}) if isinstance(config.get("cache_templates"), dict) else {}
    dataset_defaults = config.get("dataset_defaults", {}) if isinstance(config.get("dataset_defaults"), dict) else {}
    weight_config = config.get("dataset_weights", {}) if isinstance(config.get("dataset_weights"), dict) else {}
    default_dataset_weight = float(dataset_defaults.get("dataset_weight", config.get("dataset_weight", 1.0)))
    default_distribute_weights = bool(dataset_defaults.get("distribute_weights", config.get("distribute_weights", False)))
    default_canonical_adapter = dataset_defaults.get("canonical_adapter")
    source_weight_overrides = weight_config.get("sources", {}) if isinstance(weight_config, dict) else {}
    dataset_weight_overrides = weight_config.get("datasets", {}) if isinstance(weight_config, dict) else {}
    config_dir = config.get("_config_dir")

    specs: list[DatasetSpec] = []
    for group_id, group in enumerate(mixture["specs"]):
        if not isinstance(group, dict):
            raise TypeError(f"mixture.specs[{group_id}] must be a mapping")
        if group.get("enabled", True) is False:
            continue
        source_name = str(group.get("name") or group.get("_source_file") or "")
        inherited = {
            "_remotes": remotes,
            "_source_file": group.get("_source_file"),
            "source_name": source_name,
            "remote": group.get("remote"),
            "remote_base": group.get("remote_base"),
            "base_path": group.get("base_path", ""),
            "conf_path": group.get("conf_path"),
            "stats_path": group.get("stats_path", "dataset_stats.json"),
            "local_stats_path": group.get("local_stats_path"),
            "local_meta_dir": group.get("local_meta_dir"),
            "path_index_dir": group.get("path_index_dir"),
            "require_frame_filter": group.get("require_frame_filter", dataset_defaults.get("require_frame_filter", False)),
            "local_data_dir": group.get("local_data_dir"),
            "require_local_data": group.get("require_local_data", False),
            "local_text_embedding_cache_dir": group.get("local_text_embedding_cache_dir", group.get("text_embedding_cache_dir")),
            "local_meta_dir_template": group.get("local_meta_dir_template", cache_templates.get("local_meta_dir")),
            "path_index_dir_template": group.get("path_index_dir_template", cache_templates.get("path_index_dir")),
            "local_stats_path_template": group.get("local_stats_path_template", cache_templates.get("local_stats_path")),
            "local_text_embedding_cache_dir_template": group.get(
                "local_text_embedding_cache_dir_template",
                cache_templates.get("local_text_embedding_cache_dir"),
            ),
            "context_len": group.get("context_len", 128),
            "text_encoder_id": group.get("text_encoder_id", "wan22ti2v5b"),
            "task_index_authority": group.get(
                "task_index_authority",
                dataset_defaults.get("task_index_authority", "parquet"),
            ),
            "action_gripper_loss_weight": group.get(
                "action_gripper_loss_weight",
                dataset_defaults.get("action_gripper_loss_weight", 1.0),
            ),
            "action_loss_normalization": group.get(
                "action_loss_normalization",
                dataset_defaults.get(
                    "action_loss_normalization", "legacy_per_sample"
                ),
            ),
            "modalities": group.get("modalities"),
            "canonical_adapter": _merge_mapping(
                default_canonical_adapter,
                group.get("canonical_adapter"),
            ),
            "format_version": group.get("format_version", group.get("format")),
            "embodiment": group.get("embodiment", "default"),
            "control_schema": group.get("control_schema"),
            "stats_group": group.get("stats_group"),
            "stats_group_template": group.get("stats_group_template"),
            "dataset_weight": _apply_weight_override(
                float(group.get("dataset_weight", default_dataset_weight)),
                bool(group.get("distribute_weights", default_distribute_weights)),
                _lookup_weight_override(source_weight_overrides, [group.get("name"), group.get("_source_file"), group.get("remote_base", group.get("address"))]),
            )[0],
            "distribute_weights": _apply_weight_override(
                float(group.get("dataset_weight", default_dataset_weight)),
                bool(group.get("distribute_weights", default_distribute_weights)),
                _lookup_weight_override(source_weight_overrides, [group.get("name"), group.get("_source_file"), group.get("remote_base", group.get("address"))]),
            )[1],
            "dataset_weight_overrides": dataset_weight_overrides,
            "action_target_dim": group.get("action_target_dim"),
            "state_target_dim": group.get("state_target_dim"),
        }
        children = _dataset_entries_from_group(group, config_dir)
        for child in children:
            if not isinstance(child, (dict, str)):
                raise TypeError(f"mixture.specs[{group_id}] dataset entry must be a mapping or string")
            if isinstance(child, dict) and child.get("enabled", True) is False:
                continue
            specs.append(_make_spec(child, args, idx=len(specs), group_id=group_id, inherited=inherited))
    return specs


def _flatten_source_specs(args: argparse.Namespace, config: dict[str, Any]) -> list[DatasetSpec] | None:
    sources = config.get("sources")
    if not isinstance(sources, list):
        return None

    remotes = config.get("remotes", {}) if isinstance(config.get("remotes"), dict) else {}
    cache_templates = config.get("cache_templates", {}) if isinstance(config.get("cache_templates"), dict) else {}
    dataset_defaults = config.get("dataset_defaults", {}) if isinstance(config.get("dataset_defaults"), dict) else {}
    weight_config = config.get("dataset_weights", {}) if isinstance(config.get("dataset_weights"), dict) else {}
    default_dataset_weight = float(dataset_defaults.get("dataset_weight", config.get("dataset_weight", 1.0)))
    default_distribute_weights = bool(dataset_defaults.get("distribute_weights", config.get("distribute_weights", False)))
    default_canonical_adapter = dataset_defaults.get("canonical_adapter")
    source_weight_overrides = weight_config.get("sources", {}) if isinstance(weight_config, dict) else {}
    source_file_weight_overrides = weight_config.get("source_files", {}) if isinstance(weight_config, dict) else {}
    embodiment_weight_overrides = weight_config.get("embodiments", {}) if isinstance(weight_config, dict) else {}
    dataset_weight_overrides = weight_config.get("datasets", {}) if isinstance(weight_config, dict) else {}
    embodiment_defaults = config.get("embodiments", {}) if isinstance(config.get("embodiments"), dict) else {}
    config_dir = config.get("_config_dir")
    specs: list[DatasetSpec] = []
    source_file_group_ids: dict[str, int] = {}
    next_group_id = 0

    for source_idx, source in enumerate(sources):
        if not isinstance(source, dict):
            raise TypeError(f"sources[{source_idx}] must be a mapping")
        if source.get("enabled", True) is False:
            continue
        source_file = str(source.get("_source_file") or source.get("name") or f"source_{source_idx}")
        source_file_override = _lookup_weight_override(source_file_weight_overrides, [source_file])
        if source_file_override is not None:
            if source_file not in source_file_group_ids:
                source_file_group_ids[source_file] = next_group_id
                next_group_id += 1
            group_id = source_file_group_ids[source_file]
        else:
            group_id = next_group_id
            next_group_id += 1
        embodiment = str(source.get("adapter", source.get("embodiment", "default")))
        emb_cfg = embodiment_defaults.get(embodiment, {})
        if emb_cfg is None:
            emb_cfg = {}
        if not isinstance(emb_cfg, dict):
            raise TypeError(f"embodiments.{embodiment} must be a mapping")
        address = source.get("address", source.get("root", source.get("remote_root")))
        source_name = str(source.get("name") or source.get("_source_file") or "")
        base_source_weight = float(source.get("dataset_weight", emb_cfg.get("dataset_weight", default_dataset_weight)))
        base_source_distribute = bool(source.get("distribute_weights", emb_cfg.get("distribute_weights", default_distribute_weights)))
        if source_file_override is not None:
            source_weight, _ = _apply_weight_override(
                base_source_weight,
                base_source_distribute,
                source_file_override,
            )
            source_distribute = True
        else:
            source_weight, source_distribute = _apply_weight_override(
                base_source_weight,
                base_source_distribute,
                _lookup_weight_override(source_weight_overrides, [source_name, source.get("_source_file"), address, embodiment]),
            )
            source_weight, source_distribute = _apply_weight_override(
                source_weight,
                source_distribute,
                _lookup_weight_override(embodiment_weight_overrides, [embodiment]),
            )
        source_modalities = _merge_mapping(emb_cfg.get("modalities"), source.get("modalities"))
        source_canonical_adapter = _merge_mapping(
            default_canonical_adapter,
            _merge_mapping(
                emb_cfg.get("canonical_adapter"),
                source.get("canonical_adapter"),
            ),
        )
        inherited = {
            "_remotes": remotes,
            "_source_file": source.get("_source_file"),
            "source_name": source_name,
            "remote": source.get("remote", emb_cfg.get("remote")),
            "remote_base": source.get("remote_base", address if address is not None else emb_cfg.get("remote_base")),
            "base_path": source.get("base_path", emb_cfg.get("base_path", "")),
            "conf_path": source.get("conf_path", emb_cfg.get("conf_path")),
            "stats_path": source.get("stats_path", emb_cfg.get("stats_path", "dataset_stats.json")),
            "local_stats_path": source.get("local_stats_path", emb_cfg.get("local_stats_path")),
            "local_meta_dir": source.get("local_meta_dir", emb_cfg.get("local_meta_dir")),
            "path_index_dir": source.get("path_index_dir", emb_cfg.get("path_index_dir")),
            "require_frame_filter": source.get(
                "require_frame_filter",
                emb_cfg.get("require_frame_filter", dataset_defaults.get("require_frame_filter", False)),
            ),
            "local_data_dir": source.get("local_data_dir", emb_cfg.get("local_data_dir")),
            "require_local_data": source.get("require_local_data", emb_cfg.get("require_local_data", False)),
            "local_text_embedding_cache_dir": source.get(
                "local_text_embedding_cache_dir",
                source.get("text_embedding_cache_dir", emb_cfg.get("local_text_embedding_cache_dir", emb_cfg.get("text_embedding_cache_dir"))),
            ),
            "local_meta_dir_template": source.get("local_meta_dir_template", emb_cfg.get("local_meta_dir_template", cache_templates.get("local_meta_dir"))),
            "path_index_dir_template": source.get("path_index_dir_template", emb_cfg.get("path_index_dir_template", cache_templates.get("path_index_dir"))),
            "local_stats_path_template": source.get("local_stats_path_template", emb_cfg.get("local_stats_path_template", cache_templates.get("local_stats_path"))),
            "local_text_embedding_cache_dir_template": source.get(
                "local_text_embedding_cache_dir_template",
                emb_cfg.get("local_text_embedding_cache_dir_template", cache_templates.get("local_text_embedding_cache_dir")),
            ),
            "context_len": source.get("context_len", emb_cfg.get("context_len", 128)),
            "text_encoder_id": source.get("text_encoder_id", emb_cfg.get("text_encoder_id", "wan22ti2v5b")),
            "prompt_template": source.get("prompt_template", emb_cfg.get("prompt_template", DEFAULT_PROMPT)),
            "task_index_authority": source.get(
                "task_index_authority",
                emb_cfg.get(
                    "task_index_authority",
                    dataset_defaults.get("task_index_authority", "parquet"),
                ),
            ),
            "action_gripper_loss_weight": source.get(
                "action_gripper_loss_weight",
                emb_cfg.get(
                    "action_gripper_loss_weight",
                    dataset_defaults.get("action_gripper_loss_weight", 1.0),
                ),
            ),
            "action_loss_normalization": source.get(
                "action_loss_normalization",
                emb_cfg.get(
                    "action_loss_normalization",
                    dataset_defaults.get(
                        "action_loss_normalization", "legacy_per_sample"
                    ),
                ),
            ),
            "modalities": source_modalities,
            "canonical_adapter": source_canonical_adapter,
            "format_version": source.get("format_version", source.get("format", emb_cfg.get("format_version", emb_cfg.get("format")))),
            "embodiment": embodiment,
            "control_schema": source.get("control_schema", emb_cfg.get("control_schema")),
            "stats_group": source.get("stats_group", emb_cfg.get("stats_group")),
            "stats_group_template": source.get("stats_group_template", emb_cfg.get("stats_group_template")),
            "dataset_weight": source_weight,
            "distribute_weights": source_distribute,
            "dataset_weight_overrides": dataset_weight_overrides,
            "action_target_dim": source.get("action_target_dim", emb_cfg.get("action_target_dim")),
            "state_target_dim": source.get("state_target_dim", emb_cfg.get("state_target_dim")),
        }
        children = _dataset_entries_from_group(source, config_dir)
        for child in children:
            if not isinstance(child, (dict, str)):
                raise TypeError(f"sources[{source_idx}] dataset entry must be a mapping or string")
            if isinstance(child, dict) and child.get("enabled", True) is False:
                continue
            specs.append(_make_spec(child, args, idx=len(specs), group_id=group_id, inherited=inherited))
    return specs


def _load_specs(args: argparse.Namespace, config: dict[str, Any]) -> list[DatasetSpec]:
    if args.dataset_specs_json:
        text = args.dataset_specs_json
        maybe_path = Path(text)
        if maybe_path.exists():
            text = maybe_path.read_text(encoding="utf-8")
        raw_specs = json.loads(text)
        return [_make_spec(item, args, idx=idx, group_id=idx) for idx, item in enumerate(raw_specs)]

    source_specs = _flatten_source_specs(args, config)
    if source_specs is not None:
        return source_specs

    mixture_specs = _flatten_mixture_specs(args, config)
    if mixture_specs is not None:
        return mixture_specs

    if isinstance(config.get("datasets"), list):
        return [_make_spec(item, args, idx=idx, group_id=idx) for idx, item in enumerate(config["datasets"])]

    if not args.remote_root:
        raise ValueError("provide --remote-root, --dataset-specs-json, or --dataset-config")
    return [DatasetSpec(name=args.name, remote_root=args.remote_root, conf_path=args.conf)]


def _summarize_item(item: dict[str, Any]) -> dict[str, Any]:
    summary = {}
    for key, value in item.items():
        if isinstance(value, torch.Tensor):
            summary[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        elif isinstance(value, str):
            summary[key] = value[:200]
        else:
            summary[key] = str(type(value).__name__)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", type=Path, default=None, help="YAML config describing one or more remote datasets.")
    parser.add_argument("--remote-root", default=None, help="Remote LeRobot dataset root, e.g. bucket:s3://ego/egodex")
    parser.add_argument("--name", default="remote_dataset")
    parser.add_argument("--conf", default=PETRELOSS_CONF)
    parser.add_argument("--dataset-specs-json", default=None, help="JSON string or path containing a list of {name, remote_root, conf_path, stats_path} specs.")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--num-frames", type=int, default=None)
    parser.add_argument("--action-size", type=int, default=None)
    parser.add_argument("--global-sample-stride", type=int, default=None)
    parser.add_argument("--with-video", action="store_true")
    parser.add_argument("--load-stats", action="store_true", help="Also read each configured dataset_stats.json and print its top-level keys.")
    parser.add_argument("--epoch", type=int, default=0, help="Epoch used by the deterministic training sampling.")
    parser.add_argument("--eval-mode", action="store_true", help="Force deterministic eval subset mode instead of training random sampling.")
    parser.add_argument("--eval-episodes-per-dataset", type=int, default=None)
    parser.add_argument("--eval-frames-per-episode", type=int, default=None)
    parser.add_argument("--eval-frame-policy", choices=["first", "middle", "last", "uniform", "random"], default=None)
    parser.add_argument("--eval-scope", choices=["dataset", "source", "source_type", "type", "source_entry"], default=None)
    parser.add_argument("--eval-segments-per-source", type=int, default=None)
    parser.add_argument("--eval-total-samples", type=int, default=None)
    parser.add_argument("--eval-fixed-samples-json", default=None, help="JSON string/path for fixed eval samples.")
    parser.add_argument("--eval-fixed-per-dataset", action="store_true", help="Use one fixed eval sample from every expanded dataset.")
    parser.add_argument("--eval-exclude-from-training", choices=["none", "sample", "episode"], default=None)
    parser.add_argument("--profile", action="store_true", help="Print coarse timing breakdown for remote/local loading.")
    parser.add_argument("--save-summary", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    global _PROFILE_ENABLED
    args = parse_args()
    _PROFILE_ENABLED = bool(args.profile)
    t_main = time.perf_counter()
    config = _read_dataset_config(args.dataset_config)
    specs = _load_specs(args, config)
    num_frames = int(_resolved_arg(args.num_frames, config, "sampling", "num_frames", 33))
    action_size = _resolved_arg(args.action_size, config, "sampling", "action_size", None)
    if action_size is not None:
        action_size = int(action_size)
    global_sample_stride = int(_resolved_arg(args.global_sample_stride, config, "sampling", "global_sample_stride", 1))

    t0 = time.perf_counter()
    datasets = [
        PetrelLeRobotDataset(
            spec,
            num_frames=num_frames,
            action_size=action_size,
            global_sample_stride=global_sample_stride,
        )
        for spec in specs
    ]
    _profile_record("main.build_datasets", time.perf_counter() - t0, num_datasets=len(datasets))
    if args.load_stats:
        for ds in datasets:
            t0 = time.perf_counter()
            stats = ds.load_dataset_stats()
            _profile_record("main.load_stats", time.perf_counter() - t0, dataset=ds.name)
            print(f"[stats] dataset={ds.name} stats_path={ds.spec.stats_path} keys={list(stats.keys())}", flush=True)

    mixture_cfg = config.get("mixture", {}) if isinstance(config.get("mixture"), dict) else {}
    eval_cfg = mixture_cfg.get("eval_subset", mixture_cfg.get("eval", {}))
    if not isinstance(eval_cfg, dict):
        eval_cfg = {}
    allow_padding_at_end = bool(mixture_cfg.get("allow_padding_at_end", False))
    dataset_weights = _mixture_dataset_weights(
        specs,
        datasets,
        mixture_cfg,
        allow_padding_at_end=allow_padding_at_end,
    )
    epoch_length = mixture_cfg.get("epoch_length")
    training = bool(mixture_cfg.get("training", True)) and not bool(args.eval_mode)
    eval_episodes_per_dataset = args.eval_episodes_per_dataset
    if eval_episodes_per_dataset is None:
        eval_episodes_per_dataset = eval_cfg.get("episodes_per_dataset")
    eval_frames_per_episode = args.eval_frames_per_episode
    if eval_frames_per_episode is None:
        eval_frames_per_episode = eval_cfg.get("frames_per_episode")
    eval_frame_policy = args.eval_frame_policy or str(eval_cfg.get("frame_policy", "first"))
    eval_scope = args.eval_scope or str(eval_cfg.get("scope", "dataset"))
    eval_fixed_samples = eval_cfg.get("fixed_samples")
    if args.eval_fixed_samples_json:
        fixed_text = args.eval_fixed_samples_json
        fixed_path = Path(fixed_text)
        if fixed_path.exists():
            fixed_text = fixed_path.read_text(encoding="utf-8")
        eval_fixed_samples = json.loads(fixed_text)
    eval_fixed_per_dataset = bool(args.eval_fixed_per_dataset or eval_cfg.get("fixed_per_dataset", False))
    eval_fixed_episode_pos = eval_cfg.get("episode_pos", 0)
    eval_fixed_frame_index = int(eval_cfg.get("frame_index", 0))
    eval_exclude_from_training = args.eval_exclude_from_training
    if eval_exclude_from_training is None:
        eval_exclude_from_training = eval_cfg.get("exclude_from_training")
    eval_segments_per_source = args.eval_segments_per_source
    if eval_segments_per_source is None:
        eval_segments_per_source = eval_cfg.get("segments_per_source")
    eval_total_samples = args.eval_total_samples
    if eval_total_samples is None:
        eval_total_samples = eval_cfg.get("total_samples", eval_cfg.get("eval_total_samples"))
    dataset = MixedPetrelLeRobotDataset(
        datasets,
        dataset_weights=dataset_weights,
        training=training,
        balance_dataset_weights=bool(mixture_cfg.get("balance_dataset_weights", False)),
        balance_trajectory_weights=bool(mixture_cfg.get("balance_trajectory_weights", True)),
        seed=int(mixture_cfg.get("seed", 42)),
        allow_padding_at_end=allow_padding_at_end,
        epoch_length=None if epoch_length in (None, "") else int(epoch_length),
        eval_episodes_per_dataset=None if eval_episodes_per_dataset in (None, "") else int(eval_episodes_per_dataset),
        eval_frames_per_episode=None if eval_frames_per_episode in (None, "") else int(eval_frames_per_episode),
        eval_frame_policy=eval_frame_policy,
        eval_scope=eval_scope,
        eval_segments_per_source=None if eval_segments_per_source in (None, "") else int(eval_segments_per_source),
        eval_total_samples=None if eval_total_samples in (None, "") else int(eval_total_samples),
        eval_fixed_samples=eval_fixed_samples if isinstance(eval_fixed_samples, list) else None,
        eval_fixed_per_dataset=eval_fixed_per_dataset,
        eval_fixed_episode_pos=None if eval_fixed_episode_pos in (None, "") else int(eval_fixed_episode_pos),
        eval_fixed_frame_index=eval_fixed_frame_index,
        eval_exclude_from_training=eval_exclude_from_training,
        training_block_size=int(mixture_cfg.get("training_block_size", 1)),
        training_frame_stride=int(mixture_cfg.get("training_frame_stride", 1)),
        training_sampling_strategy=str(
            mixture_cfg.get("training_sampling_strategy", "random_with_replacement")
        ),
        bucket_wave_steps=int(mixture_cfg.get("bucket_wave_steps", 16)),
        bucket_wave_apply_dataset_weights=bool(
            mixture_cfg.get("bucket_wave_apply_dataset_weights", False)
        ),
        coverage_min_samples_per_dataset=int(
            mixture_cfg.get("coverage_min_samples_per_dataset", 0)
        ),
    )
    dataset.set_epoch(args.epoch)
    t0 = time.perf_counter()
    item = dataset[args.index]
    _profile_record("main.get_item", time.perf_counter() - t0, index=args.index)
    summary = _summarize_item(item)
    payload = {
        "num_datasets": len(datasets),
        "length": len(dataset),
        "dataset_sampling_weights": dataset.dataset_sampling_weights.tolist(),
        "item": summary,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)

    if args.with_video:
        t0 = time.perf_counter()
        video = dataset.get_video_for_item(item)
        _profile_record("main.get_video", time.perf_counter() - t0)
        print(f"[video] shape={tuple(video.shape)} dtype={video.dtype} range=({video.min().item():.4f},{video.max().item():.4f})", flush=True)
        summary["video"] = {"shape": list(video.shape), "dtype": str(video.dtype)}

    if args.save_summary is not None:
        args.save_summary.parent.mkdir(parents=True, exist_ok=True)
        args.save_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] wrote {args.save_summary}", flush=True)

    _profile_record("main.total", time.perf_counter() - t_main)
    _profile_print()


if __name__ == "__main__":
    main()
