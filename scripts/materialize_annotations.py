#!/usr/bin/env python3
"""Materialize LendMeYourHands training directories from annotations-only HF packages.

Given a downloaded annotations-only Hugging Face dataset (compact per-frame Parquet
shards + sanitized meta/filter/calibration/statistics) and optionally a local copy of
the official upstream media repository, this script:

1. Reconstructs bit-exact 60 Hz H32 frozen-camera action chunks (`action [32, 14]` and
   `action_mask [32, 14]`) using `wam.datasets.frozen_ego_action.FrozenEgoTrajectory`.
2. Restores LeRobot v2.1 `meta/`, `path_index/`, Parquet schema metadata
   (`camera_intrinsics`), and per-recording calibration columns so the output directory
   works directly with `configs/pretrain/ego_mixture.json` and
   `scripts/render_mixture.py`.
3. When `--upstream-dir` is provided (default unless `--annotations-only` is passed),
   deterministically aligns and renders the exact training videos from the official
   upstream media:
   - OpenAoE (`inclusionAI/OpenAoE-2000h`): selects frames by `raw_media_frame_index`,
     fits aspect-preserving LANCZOS into 512x288 even-pixel centered black letterbox,
     and encodes 30 fps H.264 with IDR keyframes at frame 0 and episode start frames.
   - Gen-HumanEgo (`genrobot2025/Gen-HumanEgo`): extracts Annex-B H.264 packets from
     MCAP `/robot0/sensor/camera2/compressed` starting at the first {SPS,PPS,IDR}
     packet, verifies exact `source_frame_index` (`sequence_num`) and
     `source_timestamp_ns` alignment on every retained episode frame, applies the
     exact `genrobot_rgb_exporter_ds_v1` -> 100 deg horizontal-FOV 512x416 pinhole
     rectification remap, and encodes 30 fps H.264.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


OPENAOE_W, OPENAOE_H = 512, 288
GENHUMANEGO_SRC_W, GENHUMANEGO_SRC_H = 1600, 1300
GENHUMANEGO_OUT_W, GENHUMANEGO_OUT_H = 512, 416
ACTION_SEMANTICS = "wam.frozen_ego_chunk_start/v1"


def _load_frozen_ego_trajectory(explicit_path: str | None = None):
    """Import FrozenEgoTrajectory from wam.datasets.frozen_ego_action or explicit file."""
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        spec = importlib.util.spec_from_file_location("frozen_ego_action", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load frozen_ego_action from {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.FrozenEgoTrajectory

    repo_src = Path(__file__).resolve().parents[1] / "src"
    if repo_src.is_dir() and str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))
    from wam.datasets.frozen_ego_action import FrozenEgoTrajectory

    return FrozenEgoTrajectory


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fixed_size_2d_array(arr: np.ndarray, value_type: pa.DataType) -> pa.Array:
    """Convert shape [N, D] ndarray into Arrow fixed_size_list<value_type>[D]."""
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    n, d = arr.shape
    flat = pa.array(np.ascontiguousarray(arr).reshape(-1), type=value_type)
    return pa.FixedSizeListArray.from_arrays(flat, d)


def _fixed_size_3d_array(arr: np.ndarray, value_type: pa.DataType) -> pa.Array:
    """Convert shape [N, A, B] ndarray into Arrow fixed_size_list<fixed_size_list<value_type>[B]>[A]."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {arr.shape}")
    n, a, b = arr.shape
    flat = pa.array(np.ascontiguousarray(arr).reshape(-1), type=value_type)
    inner = pa.FixedSizeListArray.from_arrays(flat, b)
    return pa.FixedSizeListArray.from_arrays(inner, a)


def _col_to_2d_numpy(col: pa.ChunkedArray | pa.Array, width: int, dtype: Any) -> np.ndarray:
    arr = np.asarray(col.to_pylist(), dtype=dtype)
    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f"Expected column shape [N, {width}], got {arr.shape}")
    return arr


def _col_to_3d_numpy(col: pa.ChunkedArray | pa.Array, d1: int, d2: int, dtype: Any) -> np.ndarray:
    arr = np.asarray(col.to_pylist(), dtype=dtype)
    if arr.ndim == 2 and arr.shape[1] == d1 * d2:
        return arr.reshape(arr.shape[0], d1, d2)
    if arr.ndim != 3 or arr.shape[1:] != (d1, d2):
        raise ValueError(f"Expected column shape [N, {d1}, {d2}], got {arr.shape}")
    return arr


# ---------------------------------------------------------------------------
# OpenAoE video geometry & deterministic frame alignment
# ---------------------------------------------------------------------------


def openaoe_content_geometry(source_w: int, source_h: int) -> tuple[int, int]:
    """Aspect-preserving even-pixel content size inside 512x288 (exact OpenAoE contract)."""
    if source_w <= 0 or source_h <= 0:
        raise ValueError(f"Invalid source video dimensions: {(source_w, source_h)}")
    if source_w * OPENAOE_H >= source_h * OPENAOE_W:
        return OPENAOE_W, (source_h * OPENAOE_W // source_w) // 2 * 2
    return (source_w * OPENAOE_H // source_h) // 2 * 2, OPENAOE_H


def fit_openaoe_frame_rgb(frame_rgb: np.ndarray) -> np.ndarray:
    """Resize RGB frame [H, W, 3] into 512x288 centered black letterbox (LANCZOS)."""
    import cv2

    src_h, src_w = frame_rgb.shape[:2]
    cw, ch = openaoe_content_geometry(src_w, src_h)
    if (src_w, src_h) == (cw, ch):
        content = frame_rgb
    else:
        content = cv2.resize(frame_rgb, (cw, ch), interpolation=cv2.INTER_LANCZOS4)
    canvas = np.zeros((OPENAOE_H, OPENAOE_W, 3), dtype=np.uint8)
    left = (OPENAOE_W - cw) // 2
    top = (OPENAOE_H - ch) // 2
    canvas[top : top + ch, left : left + cw] = content
    return canvas


def _probe_video_wh(video_path: Path) -> tuple[int, int]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(proc.stdout).get("streams") or []
    if not streams:
        raise ValueError(f"No video stream found in {video_path}")
    return int(streams[0]["width"]), int(streams[0]["height"])


def _render_openaoe_video(
    source_video: Path,
    output_video: Path,
    raw_media_frame_index: np.ndarray,
    anchor_frame_indices: list[int],
) -> None:
    """Decode raw_media_frame_index frames from upstream OpenAoE MP4 and encode 512x288 H.264."""
    mapping = np.asarray(raw_media_frame_index, dtype=np.int64)
    if mapping.ndim != 1 or len(mapping) == 0:
        raise ValueError("Empty raw_media_frame_index mapping")
    if np.any(mapping < 0) or np.any(np.diff(mapping) < 0):
        raise ValueError("raw_media_frame_index must be non-negative and monotonically non-decreasing")

    src_w, src_h = _probe_video_wh(source_video)
    cw, ch = openaoe_content_geometry(src_w, src_h)
    left = (OPENAOE_W - cw) // 2
    top = (OPENAOE_H - ch) // 2
    vf = f"scale={cw}:{ch}:flags=lanczos,pad={OPENAOE_W}:{OPENAOE_H}:{left}:{top}:black"
    frame_bytes = OPENAOE_W * OPENAOE_H * 3

    anchors = sorted({0, *(int(i) for i in anchor_frame_indices)})
    if anchors[-1] >= len(mapping):
        raise ValueError(f"Anchor frame {anchors[-1]} out of range for length {len(mapping)}")
    force_kf_expr = "expr:" + "+".join(f"eq(n,{a})" for a in anchors)

    output_video.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_video.with_suffix(".tmp.mp4")

    dec = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(source_video),
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{OPENAOE_W}x{OPENAOE_H}",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-g",
            "30",
            "-keyint_min",
            "30",
            "-sc_threshold",
            "0",
            "-bf",
            "0",
            "-force_key_frames",
            force_kf_expr,
            "-movflags",
            "+faststart",
            "-threads",
            "1",
            str(tmp_out),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    assert dec.stdout is not None and enc.stdin is not None
    target_idx = 0
    src_idx = 0
    max_needed = int(mapping[-1])
    try:
        while target_idx < len(mapping):
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            while target_idx < len(mapping) and int(mapping[target_idx]) == src_idx:
                enc.stdin.write(buf)
                target_idx += 1
            src_idx += 1
            if src_idx > max_needed:
                break
        enc.stdin.close()
        dec.stdout.close()
        enc_stderr = enc.stderr.read().decode(errors="ignore") if enc.stderr else ""
        dec.wait()
        enc_rc = enc.wait()
        if target_idx != len(mapping):
            raise ValueError(
                f"Upstream video {source_video} ended early: mapped {target_idx}/{len(mapping)} frames "
                f"(max raw_media_frame_index={max_needed}, decoded={src_idx})"
            )
        if enc_rc != 0:
            raise RuntimeError(f"ffmpeg encode failed for {output_video}: {enc_stderr}")
        tmp_out.replace(output_video)
    except Exception:
        enc.kill()
        dec.kill()
        tmp_out.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Gen-HumanEgo Double Sphere rectification & MCAP H.264 extraction
# ---------------------------------------------------------------------------


def genhumanego_pinhole_intrinsic(
    size_wh: tuple[int, int] = (GENHUMANEGO_OUT_W, GENHUMANEGO_OUT_H),
    horizontal_fov_degrees: float = 100.0,
) -> np.ndarray:
    """Exact virtual pinhole K for Gen-HumanEgo 100-deg HFOV 512x416."""
    w, h = size_wh
    focal = w / (2.0 * np.tan(np.deg2rad(horizontal_fov_degrees) / 2.0))
    return np.array([[focal, 0.0, (w - 1) / 2.0], [0.0, focal, (h - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def compute_genhumanego_pinhole_remap(
    source_distortion: np.ndarray,
    virtual_k: np.ndarray,
    *,
    source_size_wh: tuple[int, int] = (GENHUMANEGO_SRC_W, GENHUMANEGO_SRC_H),
    output_size_wh: tuple[int, int] = (GENHUMANEGO_OUT_W, GENHUMANEGO_OUT_H),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute inverse-sampling (map_x, map_y, valid) from 512x416 pinhole to 1600x1300 DS pixels.

    Implements GenRobot's exact `genrobot_rgb_exporter_ds_v1` forward Double Sphere model:
        d1 = ||ray||
        z1 = alpha * d1 + (1 - alpha) * z
        d2 = sqrt(x^2 + y^2 + z1^2)
        denom = xi * d2 + z1
        u = fx * x / denom + cx,  v = fy * y / denom + cy
    """
    d = np.asarray(source_distortion, dtype=np.float64)
    if d.shape != (6,) or not np.isfinite(d).all():
        raise ValueError(f"Expected 6 finite Double Sphere parameters, got {d}")
    fx, fy, cx, cy, xi, alpha = d
    if min(fx, fy) <= 0:
        raise ValueError(f"Non-positive focal lengths in Double Sphere parameters: {(fx, fy)}")

    out_w, out_h = output_size_wh
    src_w, src_h = source_size_wh
    yy, xx = np.mgrid[:out_h, :out_w]
    x = (xx - virtual_k[0, 2]) / virtual_k[0, 0]
    y = (yy - virtual_k[1, 2]) / virtual_k[1, 1]
    z = np.ones_like(x, dtype=np.float64)

    d1 = np.sqrt(x * x + y * y + z * z)
    z1 = alpha * d1 + (1.0 - alpha) * z
    d2 = np.sqrt(x * x + y * y + z1 * z1)
    denom = xi * d2 + z1

    valid = np.isfinite(denom) & (denom > 1e-8)
    u = np.full((out_h, out_w), -1.0, dtype=np.float64)
    v = np.full((out_h, out_w), -1.0, dtype=np.float64)
    u[valid] = fx * x[valid] / denom[valid] + cx
    v[valid] = fy * y[valid] / denom[valid] + cy

    valid &= (u >= 0.0) & (u <= src_w - 1) & (v >= 0.0) & (v <= src_h - 1)
    u[~valid] = -1.0
    v[~valid] = -1.0
    return u.astype(np.float32), v.astype(np.float32), valid


def _render_genhumanego_video(
    mcap_path: Path,
    output_video: Path,
    calibration: dict[str, Any],
    expected_episode_checks: list[tuple[int, np.ndarray, np.ndarray]],
    *,
    match_intermediate_resize: bool = False,
) -> None:
    """Extract camera2 Annex-B H.264 from Gen-HumanEgo MCAP, verify alignment, rectify & encode."""
    import cv2

    try:
        from mcap.reader import make_reader
        from mcap_protobuf.decoder import DecoderFactory
    except ImportError as exc:
        raise ImportError(
            "Rendering Gen-HumanEgo videos from MCAP requires `mcap` and `mcap-protobuf-support`:\n"
            "  pip install mcap mcap-protobuf-support"
        ) from exc

    video_topic = "/robot0/sensor/camera2/compressed"
    src_w, src_h = map(int, calibration["source_size_wh"])
    out_w, out_h = map(int, calibration["output_size_wh"])
    virtual_k = np.asarray(calibration["camera_intrinsic"], dtype=np.float64).reshape(3, 3)
    src_d = np.asarray(calibration["source_camera_distortion"], dtype=np.float64)

    if match_intermediate_resize:
        # Optional two-step match to the original pipeline (1600x1300 -> 512x416 -> remap)
        sx, sy = out_w / src_w, out_h / src_h
        d_scaled = src_d.copy()
        d_scaled[0] *= sx
        d_scaled[1] *= sy
        d_scaled[2] = sx * d_scaled[2] + (sx - 1.0) / 2.0
        d_scaled[3] = sy * d_scaled[3] + (sy - 1.0) / 2.0
        map_x, map_y, valid = compute_genhumanego_pinhole_remap(
            d_scaled, virtual_k, source_size_wh=(out_w, out_h), output_size_wh=(out_w, out_h)
        )
        dec_w, dec_h = out_w, out_h
    else:
        map_x, map_y, valid = compute_genhumanego_pinhole_remap(
            src_d, virtual_k, source_size_wh=(src_w, src_h), output_size_wh=(out_w, out_h)
        )
        dec_w, dec_h = src_w, src_h

    if not bool(valid.all()):
        raise ValueError(f"Unsampled pixels detected in 100-deg pinhole remap for {mcap_path}")

    with tempfile.TemporaryDirectory(prefix="genhumanego_mcap_") as tmp_str:
        raw_h264 = Path(tmp_str) / "camera2.h264"
        timestamps: list[int] = []
        sequences: list[int] = []
        prefix: int | None = None

        with mcap_path.open("rb") as mcap_fh, raw_h264.open("wb") as h264_fh:
            reader = make_reader(mcap_fh, decoder_factories=[DecoderFactory()])
            for _, channel, _, value in reader.iter_decoded_messages(topics=[video_topic]):
                if str(value.format).lower() != "h264":
                    raise ValueError(f"Unexpected codec {value.format!r} on {video_topic} in {mcap_path}")
                timestamps.append(int(value.header.timestamp))
                sequences.append(int(value.header.sequence_num))
                payload = bytes(value.data)
                if prefix is None:
                    nals = {part[0] & 31 for part in re.split(b"\x00\x00\x00?\x01", payload) if part}
                    if not {7, 8, 5}.issubset(nals):
                        continue
                    prefix = len(timestamps) - 1
                h264_fh.write(payload)

        if prefix is None:
            raise ValueError(f"No SPS/PPS/IDR keyframe found in {mcap_path} ({video_topic})")

        post_ts = np.asarray(timestamps[prefix:], dtype=np.int64)
        post_seq = np.asarray(sequences[prefix:], dtype=np.int64)
        if np.any(np.diff(post_ts) <= 0) or np.any(np.diff(post_seq) <= 0):
            raise ValueError(f"Non-monotonic timestamps or sequence numbers in {mcap_path}")

        # Verify exact alignment against every retained episode before encoding video
        for source_start, exp_seq, exp_ts in expected_episode_checks:
            n = len(exp_seq)
            if source_start < 0 or source_start + n > len(post_seq):
                raise ValueError(
                    f"Episode span [{source_start}, {source_start + n}) exceeds MCAP decoded frames ({len(post_seq)})"
                )
            if not np.array_equal(post_seq[source_start : source_start + n], exp_seq):
                raise ValueError(f"source_frame_index (sequence_num) mismatch in {mcap_path} at start {source_start}")
            if not np.array_equal(post_ts[source_start : source_start + n], exp_ts):
                raise ValueError(f"source_timestamp_ns mismatch in {mcap_path} at start {source_start}")

        output_video.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = output_video.with_suffix(".tmp.mp4")

        dec_cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-f", "h264", "-i", str(raw_h264)]
        if match_intermediate_resize:
            dec_cmd.extend(["-vf", f"scale={out_w}:{out_h}:flags=bilinear"])
        dec_cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])

        dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        enc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{out_w}x{out_h}",
                "-r",
                "30",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                "-preset",
                "fast",
                "-bf",
                "0",
                "-g",
                "30",
                "-movflags",
                "+faststart",
                "-threads",
                "1",
                str(tmp_out),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        assert dec.stdout is not None and enc.stdin is not None
        frame_bytes = dec_w * dec_h * 3
        decoded = 0
        try:
            while True:
                buf = dec.stdout.read(frame_bytes)
                if len(buf) == 0:
                    break
                if len(buf) != frame_bytes:
                    raise ValueError(f"Truncated decoded frame from {mcap_path}")
                rgb = np.frombuffer(buf, dtype=np.uint8).reshape(dec_h, dec_w, 3)
                rect = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                enc.stdin.write(rect.tobytes())
                decoded += 1
            enc.stdin.close()
            dec.stdout.close()
            enc_stderr = enc.stderr.read().decode(errors="ignore") if enc.stderr else ""
            dec_stderr = dec.stderr.read().decode(errors="ignore") if dec.stderr else ""
            dec_rc = dec.wait()
            enc_rc = enc.wait()
            if dec_rc != 0:
                raise RuntimeError(f"ffmpeg decode failed for {mcap_path}: {dec_stderr}")
            if enc_rc != 0:
                raise RuntimeError(f"ffmpeg encode failed for {output_video}: {enc_stderr}")
            if decoded != len(post_seq):
                raise ValueError(f"Decoded H.264 frames ({decoded}) != post-prefix packet count ({len(post_seq)})")
            tmp_out.replace(output_video)
        except Exception:
            enc.kill()
            dec.kill()
            tmp_out.unlink(missing_ok=True)
            raise


# ---------------------------------------------------------------------------
# Materialization subcommands
# ---------------------------------------------------------------------------


def materialize_openaoe(args: argparse.Namespace) -> None:
    if not args.annotations_only and not args.upstream_dir:
        raise ValueError("Provide --upstream-dir <OpenAoE-2000h dir> or pass --annotations-only")
    FrozenEgoTrajectory = _load_frozen_ego_trajectory(args.frozen_ego_action_py)

    ann_dir = Path(args.annotations_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    upstream_dir = Path(args.upstream_dir).expanduser().resolve() if args.upstream_dir else None

    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("meta", "path_index", "data", "videos"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    selected_recs: set[int] | None = None
    if args.recording_indices:
        selected_recs = {int(x.strip()) for x in args.recording_indices.split(",") if x.strip()}

    recordings: list[dict[str, Any]] = []
    with (ann_dir / "meta" / "recordings.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if selected_recs is not None and int(row["recording_index"]) not in selected_recs:
                continue
            recordings.append(row)
    recordings.sort(key=lambda r: int(r["recording_index"]))
    if args.max_recordings is not None:
        recordings = recordings[: args.max_recordings]
    if not recordings:
        raise ValueError("No OpenAoE recordings selected for materialization")
    kept_rec_ids = {int(r["recording_index"]) for r in recordings}

    # Load episodes & group by recording_index
    episodes_by_rec: dict[int, list[dict[str, Any]]] = defaultdict(list)
    all_episodes: list[dict[str, Any]] = []
    used_tasks: set[int] = set()
    with (ann_dir / "meta" / "episodes.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rec_idx = int(row["recording_index"])
            if rec_idx not in kept_rec_ids:
                continue
            episodes_by_rec[rec_idx].append(row)
            all_episodes.append(row)
            used_tasks.add(int(row["task_index"]))
    kept_ep_ids = {int(e["episode_index"]) for e in all_episodes}

    # Group recordings by shard so each shard is read once
    recs_by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in recordings:
        recs_by_shard[str(rec["shard_path"])].append(rec)

    def process_recording(rec: dict[str, Any], rec_tbl: pa.Table) -> int:
        rec_idx = int(rec["recording_index"])
        chunk_idx = rec_idx // 1000
        upstream_id = str(rec["upstream_id"])
        nrows = len(rec_tbl)
        if nrows != int(rec["row_count"]):
            raise ValueError(f"Row count mismatch for recording {rec_idx}: {nrows} != {rec['row_count']}")

        state = _col_to_2d_numpy(rec_tbl["observation.state"], 20, np.float32)
        state_mask = _col_to_2d_numpy(rec_tbl["observation.state_mask"], 20, np.bool_)
        wfc = _col_to_3d_numpy(rec_tbl["world_from_camera"], 4, 4, np.float64)
        cam_valid = np.asarray(rec_tbl["camera_valid"].to_pylist(), dtype=np.bool_)

        traj = FrozenEgoTrajectory(state, state_mask, wfc, cam_valid, source_fps=30.0)
        action_t, action_mask_t = traj.chunks(np.arange(nrows, dtype=np.int64))
        action = action_t.numpy().astype(np.float32, copy=False)
        action_mask = action_mask_t.numpy().astype(np.bool_, copy=False)

        out_cols = {
            "observation.state": rec_tbl["observation.state"],
            "observation.state_mask": rec_tbl["observation.state_mask"],
            "action": _fixed_size_3d_array(action, pa.float32()),
            "action_mask": _fixed_size_3d_array(action_mask, pa.bool_()),
            "whole_step_valid": rec_tbl["whole_step_valid"],
            "timestamp": rec_tbl["timestamp"],
            "source_timestamp_ns": rec_tbl["source_timestamp_ns"],
            "source_frame_index": rec_tbl["source_frame_index"],
            "frame_index": rec_tbl["frame_index"],
            "episode_index": rec_tbl["episode_index"],
            "index": pa.array(np.arange(nrows, dtype=np.int64), type=pa.int64()),
            "task_index": rec_tbl["task_index"],
            "source": pa.array(["openaoe"] * nrows, type=pa.string()),
            "source_episode_id": pa.array([upstream_id] * nrows, type=pa.string()),
            "source_locator": pa.array([upstream_id] * nrows, type=pa.string()),
            "ego_coordinate_semantics": pa.array([ACTION_SEMANTICS] * nrows, type=pa.string()),
            "ego_base_frame": pa.array(["current_head_camera_opencv_rdf"] * nrows, type=pa.string()),
            "ego_eef_basis": pa.array(["human_wrist_origin_source_ee_flu_v1"] * nrows, type=pa.string()),
            "ego_gripper_semantics": pa.array(
                ["wam.gripper.thumb_tip_to_equal_index_middle_tip_midpoint_5cm_7cm/v1"] * nrows,
                type=pa.string(),
            ),
            "world_from_camera": rec_tbl["world_from_camera"],
            "camera_valid": rec_tbl["camera_valid"],
            "raw_media_frame_index": rec_tbl["raw_media_frame_index"],
            "ego_action_pose_semantics": pa.array(["frozen_ego_chunk_start"] * nrows, type=pa.string()),
        }
        contract = {
            "action_fps": 60,
            "action_semantics": ACTION_SEMANTICS,
            "gripper_policy": "preserve_existing",
            "horizon": 32,
            "input_rows": nrows,
            "numeric_zero_action_is_valid": True,
            "reference": "current_ego_camera_frozen_at_chunk_start",
            "source_fps": 30.0,
            "values_normalized": False,
        }
        schema_meta = {
            b"camera_intrinsics": json.dumps(rec["camera_intrinsics"], separators=(",", ":")).encode("utf-8"),
            b"camera_chunk_contract": json.dumps(contract, separators=(",", ":")).encode("utf-8"),
            b"world_frame_scope": b"source_recording_local",
            b"camera_axes": b"opencv_rdf",
        }
        out_table = pa.table(out_cols).replace_schema_metadata(schema_meta)
        pq_path = out_dir / "data" / f"chunk-{chunk_idx:03d}" / f"source_{rec_idx:06d}.cam.parquet"
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(out_table, pq_path, compression="zstd", compression_level=3)

        if not args.annotations_only:
            assert upstream_dir is not None
            primary = upstream_dir / upstream_id / "ego_process" / "ego_undistorted_video" / "raw_video_undistorted.mp4"
            fallback = upstream_dir / upstream_id / "raw_video.mp4"
            src_vid = primary if primary.is_file() else fallback
            if not src_vid.is_file():
                raise FileNotFoundError(
                    f"Missing upstream OpenAoE video for {upstream_id}: tried {primary} and {fallback}"
                )
            anchors = [int(ep["start_frame"]) for ep in episodes_by_rec[rec_idx]]
            raw_map = np.asarray(rec_tbl["raw_media_frame_index"].to_pylist(), dtype=np.int64)
            vid_path = out_dir / "videos" / f"chunk-{chunk_idx:03d}" / f"source_{rec_idx:06d}.mp4"
            _render_openaoe_video(src_vid, vid_path, raw_map, anchors)
        return nrows

    total_rows = 0
    for shard_rel, shard_recs in sorted(recs_by_shard.items()):
        shard_table = pq.read_table(ann_dir / shard_rel)
        jobs = [
            (rec, shard_table.slice(int(rec["row_start"]), int(rec["row_count"])))
            for rec in shard_recs
        ]
        if args.workers <= 1:
            for rec, rec_tbl in jobs:
                total_rows += process_recording(rec, rec_tbl)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for n in pool.map(lambda item: process_recording(item[0], item[1]), jobs):
                    total_rows += n

    # Write meta/episodes.jsonl, meta/tasks.jsonl, path_index/path_index.jsonl, path_index/frame_filter.jsonl
    with (out_dir / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as ep_fh, (
        out_dir / "path_index" / "path_index.jsonl"
    ).open("w", encoding="utf-8") as pi_fh:
        for ep in sorted(all_episodes, key=lambda e: int(e["episode_index"])):
            rec_idx = int(ep["recording_index"])
            chunk_idx = rec_idx // 1000
            ep_fh.write(json.dumps(ep, ensure_ascii=False, separators=(",", ":")) + "\n")
            pi_row = {
                "episode_index": int(ep["episode_index"]),
                "frame_count": int(ep["frame_count"]),
                "start_frame": int(ep["start_frame"]),
                "source_start_frame": int(ep["start_frame"]),
                "task_index": int(ep["task_index"]),
                "source_locator": str(ep["source_locator"]),
                "data_path": f"data/chunk-{chunk_idx:03d}/source_{rec_idx:06d}.cam.parquet",
                "video_paths": {"observation.images.rgb": f"videos/chunk-{chunk_idx:03d}/source_{rec_idx:06d}.mp4"},
                "ego_coordinate_semantics": ACTION_SEMANTICS,
                "ego_base_frame": "current_head_camera_opencv_rdf",
                "ego_eef_basis": "human_wrist_origin_source_ee_flu_v1",
                "ego_gripper_semantics": "wam.gripper.thumb_tip_to_equal_index_middle_tip_midpoint_5cm_7cm/v1",
                "video_source_index": rec_idx,
                "video_frame_coordinate": "carrier_row_index",
                "ego_action_pose_semantics": "frozen_ego_chunk_start",
            }
            pi_fh.write(json.dumps(pi_row, ensure_ascii=False, separators=(",", ":")) + "\n")

    kept_tasks = 0
    with (ann_dir / "meta" / "tasks.jsonl").open(encoding="utf-8") as src, (
        out_dir / "meta" / "tasks.jsonl"
    ).open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["task_index"]) in used_tasks:
                dst.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                kept_tasks += 1

    valid_starts = 0
    with (ann_dir / "meta" / "frame_filter.jsonl").open(encoding="utf-8") as src, (
        out_dir / "path_index" / "frame_filter.jsonl"
    ).open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["episode_index"]) in kept_ep_ids:
                valid_starts += int(row.get("valid_start_count", 0))
                dst.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    shutil.copyfile(ann_dir / "meta" / "stats.json", out_dir / "meta" / "dataset_stats.json")
    shutil.copyfile(ann_dir / "meta" / "stats.json", out_dir / "stats.json")

    info = {
        "codebase_version": "v2.1",
        "robot_type": "human_bimanual",
        "fps": 30,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/source_{episode_index:06d}.cam.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/source_{episode_index:06d}.mp4",
        "total_episodes": len(all_episodes),
        "total_frames": total_rows,
        "total_tasks": kept_tasks,
        "total_videos": len(recordings),
        "splits": {"train": f"0:{len(all_episodes)}"},
        "relative_chunk_contract": {
            "horizon": 32,
            "source_fps": 30,
            "action_fps": 60,
            "values_normalized": False,
            "action_semantics": ACTION_SEMANTICS,
            "reference": "current_ego_camera_frozen_at_chunk_start",
        },
        "features": {
            "observation.images.rgb": {
                "dtype": "video",
                "shape": [OPENAOE_H, OPENAOE_W, 3],
                "names": ["height", "width", "channel"],
                "video_info": {
                    "video.fps": 30.0,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            },
            "observation.state": {"dtype": "float32", "shape": [20], "names": None},
            "observation.state_mask": {"dtype": "bool", "shape": [20], "names": None},
            "action": {"dtype": "float32", "shape": [32, 14], "names": None},
            "action_mask": {"dtype": "bool", "shape": [32, 14], "names": None},
            "world_from_camera": {"dtype": "float32", "shape": [16], "names": None},
            "camera_valid": {"dtype": "bool", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "ego_coordinate_semantics": {"dtype": "string", "shape": [1], "names": None},
        },
    }
    _write_json(out_dir / "meta" / "info.json", info)
    print(
        json.dumps(
            {
                "status": "PASS",
                "dataset": "openaoe",
                "output_dir": str(out_dir),
                "annotations_only": bool(args.annotations_only),
                "recordings": len(recordings),
                "episodes": len(all_episodes),
                "frames": total_rows,
                "valid_h32_starts": valid_starts,
            },
            indent=2,
        )
    )


def materialize_genhumanego(args: argparse.Namespace) -> None:
    if not args.annotations_only and not args.upstream_dir:
        raise ValueError("Provide --upstream-dir <Gen-HumanEgo dir> or pass --annotations-only")
    FrozenEgoTrajectory = _load_frozen_ego_trajectory(args.frozen_ego_action_py)

    ann_dir = Path(args.annotations_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    upstream_dir = Path(args.upstream_dir).expanduser().resolve() if args.upstream_dir else None

    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("meta", "path_index", "records"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    selected_recs: set[int] | None = None
    if args.record_indices:
        selected_recs = {int(x.strip()) for x in args.record_indices.split(",") if x.strip()}

    recordings: list[dict[str, Any]] = []
    with (ann_dir / "meta" / "recordings.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if selected_recs is not None and int(row["source_record_index"]) not in selected_recs:
                continue
            recordings.append(row)
    recordings.sort(key=lambda r: int(r["source_record_index"]))
    if args.max_recordings is not None:
        recordings = recordings[: args.max_recordings]
    if not recordings:
        raise ValueError("No Gen-HumanEgo recordings selected for materialization")
    kept_rec_ids = {int(r["source_record_index"]) for r in recordings}

    episodes_by_rec: dict[int, list[dict[str, Any]]] = defaultdict(list)
    all_episodes: list[dict[str, Any]] = []
    used_tasks: set[int] = set()
    with (ann_dir / "meta" / "episodes.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rec_idx = int(row["source_record_index"])
            if rec_idx not in kept_rec_ids:
                continue
            episodes_by_rec[rec_idx].append(row)
            all_episodes.append(row)
            used_tasks.add(int(row["task_index"]))
    kept_ep_ids = {int(e["episode_index"]) for e in all_episodes}

    recs_by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in recordings:
        recs_by_shard[str(rec["shard_path"])].append(rec)

    def process_recording(rec: dict[str, Any], rec_tbl: pa.Table) -> int:
        rec_idx = int(rec["source_record_index"])
        mcap_rel = str(rec["upstream_mcap_path"])
        calib = rec["calibration"]
        nrows = len(rec_tbl)
        if nrows != int(rec["row_count"]):
            raise ValueError(f"Row count mismatch for record {rec_idx}: {nrows} != {rec['row_count']}")

        eps = sorted(episodes_by_rec[rec_idx], key=lambda e: int(e["episode_index"]))
        src_K = np.asarray(calib["source_camera_intrinsic"], dtype=np.float64).reshape(3, 3)
        src_D = np.asarray(calib["source_camera_distortion"], dtype=np.float64).reshape(6)
        cam_K = np.asarray(calib["camera_intrinsic"], dtype=np.float64).reshape(3, 3)
        cam_D = np.asarray(calib["camera_distortion"], dtype=np.float64).reshape(6)
        proj_model = str(calib["output_projection_model"])
        out_w, out_h = map(int, calib["output_size_wh"])

        intrinsics_meta = {
            "matrix_order": "row_major",
            "observation.images.rgb": {
                "K": cam_K.reshape(-1).tolist(),
                "width": out_w,
                "height": out_h,
                "pixel_domain": "observation.images.rgb",
                "matrix_order": "row_major",
                "camera_model": proj_model,
                "distortion_model": "none",
                "distortion": cam_D.tolist(),
            },
        }
        schema_meta = {
            b"camera_intrinsics": json.dumps(intrinsics_meta, separators=(",", ":")).encode("utf-8"),
            b"world_frame_scope": b"source_recording_local",
            b"camera_axes": b"opencv_rdf",
        }

        cursor = 0
        ep_video_checks: list[tuple[int, np.ndarray, np.ndarray]] = []
        for ep in eps:
            ep_idx = int(ep["episode_index"])
            local_ep_idx = int(ep["source_local_episode_index"])
            ep_len = int(ep["length"])
            ep_tbl = rec_tbl.slice(cursor, ep_len)
            cursor += ep_len

            ep_idx_vals = np.asarray(ep_tbl["episode_index"].to_pylist(), dtype=np.int64)
            if not np.all(ep_idx_vals == local_ep_idx):
                raise ValueError(
                    f"Episode slice alignment mismatch in record {rec_idx} episode {ep_idx} "
                    f"(expected local_ep_idx={local_ep_idx}, got {sorted(set(ep_idx_vals.tolist()))})"
                )

            state = _col_to_2d_numpy(ep_tbl["observation.state"], 20, np.float32)
            state_mask = _col_to_2d_numpy(ep_tbl["observation.state_mask"], 20, np.bool_)
            wfc = _col_to_3d_numpy(ep_tbl["world_from_camera"], 4, 4, np.float64)
            cam_valid = np.asarray(ep_tbl["camera_valid"].to_pylist(), dtype=np.bool_)

            # Gen-HumanEgo frozen-camera action chunks are computed strictly per episode
            traj = FrozenEgoTrajectory(state, state_mask, wfc, cam_valid, source_fps=30.0)
            action_t, action_mask_t = traj.chunks(np.arange(ep_len, dtype=np.int64))
            action = action_t.numpy().astype(np.float32, copy=False)
            action_mask = action_mask_t.numpy().astype(np.bool_, copy=False)

            out_cols = {
                "observation.state": ep_tbl["observation.state"],
                "observation.state_mask": ep_tbl["observation.state_mask"],
                "action": _fixed_size_3d_array(action, pa.float32()),
                "action_mask": _fixed_size_3d_array(action_mask, pa.bool_()),
                "whole_step_valid": ep_tbl["whole_step_valid"],
                "timestamp": ep_tbl["timestamp"],
                "source_timestamp_ns": ep_tbl["source_timestamp_ns"],
                "source_frame_index": ep_tbl["source_frame_index"],
                "frame_index": ep_tbl["frame_index"],
                "episode_index": ep_tbl["episode_index"],
                "index": pa.array(np.arange(ep_len, dtype=np.int64), type=pa.int64()),
                "task_index": ep_tbl["task_index"],
                "source": pa.array(["gen_humanego"] * ep_len, type=pa.string()),
                "source_episode_id": pa.array([str(ep["source_episode_id"])] * ep_len, type=pa.string()),
                "source_locator": pa.array([mcap_rel] * ep_len, type=pa.string()),
                "world_from_camera": ep_tbl["world_from_camera"],
                "camera_valid": ep_tbl["camera_valid"],
                "source_camera_intrinsic": _fixed_size_3d_array(np.broadcast_to(src_K, (ep_len, 3, 3)), pa.float64()),
                "camera_intrinsic": _fixed_size_3d_array(np.broadcast_to(cam_K, (ep_len, 3, 3)), pa.float64()),
                "camera_intrinsic_valid": ep_tbl["camera_intrinsic_valid"],
                "source_camera_distortion": _fixed_size_2d_array(np.broadcast_to(src_D, (ep_len, 6)), pa.float64()),
                "camera_distortion": _fixed_size_2d_array(np.broadcast_to(cam_D, (ep_len, 6)), pa.float64()),
                "camera_projection_model": pa.array([proj_model] * ep_len, type=pa.string()),
                "ego_coordinate_semantics": pa.array([ACTION_SEMANTICS] * ep_len, type=pa.string()),
            }
            out_table = pa.table(out_cols).replace_schema_metadata(schema_meta)
            ep_chunk = local_ep_idx // 1000
            pq_path = (
                out_dir
                / "records"
                / f"record_{rec_idx:06d}"
                / "relative"
                / "data"
                / f"chunk-{ep_chunk:03d}"
                / f"episode_{local_ep_idx:06d}.parquet"
            )
            pq_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(out_table, pq_path, compression="zstd", compression_level=3)

            ep_video_checks.append(
                (
                    int(ep["source_start"]),
                    np.asarray(ep_tbl["source_frame_index"].to_pylist(), dtype=np.int64),
                    np.asarray(ep_tbl["source_timestamp_ns"].to_pylist(), dtype=np.int64),
                )
            )

        if cursor != nrows:
            raise ValueError(f"Record {rec_idx} consumed {cursor} rows, expected {nrows}")

        if not args.annotations_only:
            assert upstream_dir is not None
            mcap_path = upstream_dir / mcap_rel
            if not mcap_path.is_file():
                raise FileNotFoundError(f"Missing upstream Gen-HumanEgo MCAP: {mcap_path}")
            vid_path = out_dir / "records" / f"record_{rec_idx:06d}" / "media" / "camera2.mp4"
            _render_genhumanego_video(
                mcap_path,
                vid_path,
                calib,
                ep_video_checks,
                match_intermediate_resize=bool(args.match_intermediate_resize),
            )
        return nrows

    total_rows = 0
    for shard_rel, shard_recs in sorted(recs_by_shard.items()):
        shard_table = pq.read_table(ann_dir / shard_rel)
        jobs = [
            (rec, shard_table.slice(int(rec["row_start"]), int(rec["row_count"])))
            for rec in shard_recs
        ]
        if args.workers <= 1:
            for rec, rec_tbl in jobs:
                total_rows += process_recording(rec, rec_tbl)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for n in pool.map(lambda item: process_recording(item[0], item[1]), jobs):
                    total_rows += n

    with (out_dir / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as ep_fh, (
        out_dir / "path_index" / "path_index.jsonl"
    ).open("w", encoding="utf-8") as pi_fh:
        for ep in sorted(all_episodes, key=lambda e: int(e["episode_index"])):
            rec_idx = int(ep["source_record_index"])
            ep_idx = int(ep["episode_index"])
            local_ep_idx = int(ep["source_local_episode_index"])
            ep_chunk = local_ep_idx // 1000
            ep_fh.write(json.dumps(ep, ensure_ascii=False, separators=(",", ":")) + "\n")
            pi_row = {
                "episode_index": ep_idx,
                "frame_count": int(ep["length"]),
                "start_frame": 0,
                "source_start_frame": int(ep["source_start"]),
                "task_index": int(ep["task_index"]),
                "source_locator": str(ep["source_locator"]),
                "data_path": f"records/record_{rec_idx:06d}/relative/data/chunk-{ep_chunk:03d}/episode_{local_ep_idx:06d}.parquet",
                "video_paths": {"observation.images.rgb": f"records/record_{rec_idx:06d}/media/camera2.mp4"},
                "video_timestamp_offsets": {"observation.images.rgb": float(ep["video_timestamp_offset_s"])},
                "loader_contract": "gen_humanego_episode_rows/v1",
                "source_record_index": rec_idx,
            }
            pi_fh.write(json.dumps(pi_row, ensure_ascii=False, separators=(",", ":")) + "\n")

    kept_tasks = 0
    with (ann_dir / "meta" / "tasks.jsonl").open(encoding="utf-8") as src, (
        out_dir / "meta" / "tasks.jsonl"
    ).open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["task_index"]) in used_tasks:
                dst.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                kept_tasks += 1

    valid_starts = 0
    with (ann_dir / "meta" / "frame_filter.jsonl").open(encoding="utf-8") as src, (
        out_dir / "path_index" / "frame_filter.jsonl"
    ).open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["episode_index"]) in kept_ep_ids:
                valid_starts += int(row.get("h32_starts", 0))
                dst.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    shutil.copyfile(ann_dir / "meta" / "stats.json", out_dir / "meta" / "stats.json")
    shutil.copyfile(ann_dir / "meta" / "stats.json", out_dir / "stats.json")

    info = {
        "codebase_version": "v2.1",
        "robot_type": "human_bimanual",
        "fps": 30,
        "chunks_size": 1000,
        "total_episodes": len(all_episodes),
        "total_frames": total_rows,
        "total_tasks": kept_tasks,
        "total_videos": len(recordings),
        "splits": {"train": f"0:{len(all_episodes)}"},
        "relative_chunk_contract": {
            "horizon": 32,
            "source_fps": 30,
            "action_fps": 60,
            "values_normalized": False,
            "action_semantics": ACTION_SEMANTICS,
            "reference": "current_ego_camera_frozen_at_chunk_start",
        },
        "features": {
            "observation.images.rgb": {
                "dtype": "video",
                "shape": [GENHUMANEGO_OUT_H, GENHUMANEGO_OUT_W, 3],
                "names": ["height", "width", "channel"],
                "video_info": {
                    "video.fps": 30.0,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            },
            "observation.state": {"dtype": "float32", "shape": [20], "names": None},
            "observation.state_mask": {"dtype": "bool", "shape": [20], "names": None},
            "action": {"dtype": "float32", "shape": [32, 14], "names": None},
            "action_mask": {"dtype": "bool", "shape": [32, 14], "names": None},
            "world_from_camera": {"dtype": "float32", "shape": [4, 4], "names": None},
            "camera_valid": {"dtype": "bool", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "ego_coordinate_semantics": {"dtype": "string", "shape": [1], "names": None},
        },
    }
    _write_json(out_dir / "meta" / "info.json", info)
    print(
        json.dumps(
            {
                "status": "PASS",
                "dataset": "genhumanego",
                "output_dir": str(out_dir),
                "annotations_only": bool(args.annotations_only),
                "recordings": len(recordings),
                "episodes": len(all_episodes),
                "frames": total_rows,
                "valid_h32_starts": valid_starts,
            },
            indent=2,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_aoe = sub.add_parser("openaoe", help="Materialize OpenAoE training directory from HF annotations")
    p_aoe.add_argument("--annotations-dir", required=True, help="Local checkout of the OpenAoE annotations HF dataset")
    p_aoe.add_argument("--output-dir", required=True, help="Target directory (e.g. data/ego/openaoe_30hz_video512)")
    p_aoe.add_argument("--upstream-dir", default=None, help="Local checkout of inclusionAI/OpenAoE-2000h")
    p_aoe.add_argument("--annotations-only", action="store_true", help="Skip MP4 rendering; rebuild Parquets & meta only")
    p_aoe.add_argument("--recording-indices", default=None, help="Optional comma-separated recording indices")
    p_aoe.add_argument("--max-recordings", type=int, default=None)
    p_aoe.add_argument("--frozen-ego-action-py", default=None, help="Optional path to frozen_ego_action.py")
    p_aoe.add_argument("--workers", type=int, default=4)
    p_aoe.add_argument("--overwrite", action="store_true")

    p_ghe = sub.add_parser("genhumanego", help="Materialize Gen-HumanEgo training directory from HF annotations")
    p_ghe.add_argument("--annotations-dir", required=True, help="Local checkout of the Gen-HumanEgo annotations HF dataset")
    p_ghe.add_argument("--output-dir", required=True, help="Target directory (e.g. data/ego/genhumanego)")
    p_ghe.add_argument("--upstream-dir", default=None, help="Local checkout of genrobot2025/Gen-HumanEgo")
    p_ghe.add_argument("--annotations-only", action="store_true", help="Skip MP4 rendering; rebuild Parquets & meta only")
    p_ghe.add_argument(
        "--match-intermediate-resize",
        action="store_true",
        help="Match the original two-step 1600x1300->512x416 resize before pinhole remap (default rectifies straight from 1600x1300)",
    )
    p_ghe.add_argument("--record-indices", default=None, help="Optional comma-separated source_record_index values")
    p_ghe.add_argument("--max-recordings", type=int, default=None)
    p_ghe.add_argument("--frozen-ego-action-py", default=None, help="Optional path to frozen_ego_action.py")
    p_ghe.add_argument("--workers", type=int, default=4)
    p_ghe.add_argument("--overwrite", action="store_true")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "openaoe":
        materialize_openaoe(args)
    elif args.command == "genhumanego":
        materialize_genhumanego(args)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
