"""Convert per-frame fitted angles into current-state and 32-step future labels."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class JointQualityPolicy:
    shoulder_position_m: float = 0.05
    elbow_position_m: float = 0.03
    wrist_position_m: float = 0.02
    wrist_orientation_deg: float = 5.0


def fit_quality_mask(fit, policy=JointQualityPolicy()):
    """Return (T,2,7) valid pseudo-label cells, left then right.

    Arm-level geometric rejection is deliberately independent of EEF masks.
    Position array follows the direct fitter's explicit13-point observation map.
    """
    q = np.asarray(fit["arm7_left_right"])
    errors = np.asarray(fit["raw_joint_position_error_m"])
    rotation = np.asarray(fit["wrist_orientation_error_deg_left_right"])
    body = np.asarray(fit["body_joint_valid"], dtype=bool)
    n = len(q)
    if q.shape != (n, 2, 7) or errors.shape != (n, 13) or rotation.shape != (n, 2) or body.shape != (n, 22):
        raise ValueError("Unexpected direct-SKEL fit layout")
    source_valid = body[:, [16, 18, 20, 17, 19, 21]].reshape(n, 2, 3).all(-1)
    arm_errors = np.stack([errors[:, [7, 9, 11]], errors[:, [8, 10, 12]]], axis=1)
    thresholds = np.asarray([policy.shoulder_position_m, policy.elbow_position_m, policy.wrist_position_m])
    if (
        not np.isfinite(thresholds).all()
        or np.any(thresholds <= 0)
        or not np.isfinite(policy.wrist_orientation_deg)
        or policy.wrist_orientation_deg <= 0
    ):
        raise ValueError("Quality thresholds must be finite and positive")
    geometry_valid = np.isfinite(arm_errors).all(-1) & (arm_errors <= thresholds).all(-1)
    orientation_valid = np.isfinite(rotation) & (rotation <= policy.wrist_orientation_deg)
    valid = np.broadcast_to((source_valid & geometry_valid & orientation_valid)[:, :, None], q.shape).copy()
    valid &= np.isfinite(q)
    return valid, {
        "source_valid": source_valid,
        "position_valid": geometry_valid,
        "orientation_valid": orientation_valid,
    }


def joint_h32_chunks(
    q,
    valid,
    anchors,
    *,
    segment_ends,
    links_valid=None,
    source_fps=30.0,
    action_fps=60.0,
    horizon=32,
    max_angle_step_rad=np.pi / 2,
):
    """Absolute joint angles at anchor+(1..H)*source_fps/action_fps.

    Keep each fitted continuous scalar-angle branch. A >90deg raw angle jump
    marks that dimension's link invalid, instead of inventing interpolation
    across a branch change. Zero is storage fill only; mask is authoritative.
    """
    q = np.asarray(q, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if q.ndim != 3 or q.shape[1:] != (2, 7) or valid.shape != q.shape or not len(q):
        raise ValueError("Expected q/valid(T,2,7)")
    if not np.isfinite(q[valid]).all():
        raise ValueError("Nonfinite declared-valid joint angle")
    if (
        not np.isfinite([source_fps, action_fps, max_angle_step_rad]).all()
        or min(source_fps, action_fps, max_angle_step_rad) <= 0
        or horizon < 1
    ):
        raise ValueError("Invalid temporal or branch contract")
    anchors = np.asarray(anchors, dtype=np.int64)
    ends = np.asarray(segment_ends, dtype=np.int64)
    n = len(q)
    if (
        anchors.ndim != 1
        or ends.shape != anchors.shape
        or np.any(anchors < 0)
        or np.any(anchors >= n)
        or np.any(ends <= anchors)
        or np.any(ends > n)
    ):
        raise ValueError("Invalid anchor/segment bounds")
    links = np.ones(n - 1, dtype=bool) if links_valid is None else np.asarray(links_valid, dtype=bool)
    if links.shape != (n - 1,):
        raise ValueError("links_valid must have shape(T-1)")
    safe = np.where(valid, q, 0.0)
    observed_pairs = valid[1:] & valid[:-1]
    angle_links = ~observed_pairs | (np.abs(safe[1:] - safe[:-1]) <= max_angle_step_rad)
    bad_links = ~(angle_links & links[:, None, None])
    prefix = np.concatenate([np.zeros((1, 2, 7), dtype=np.int64), bad_links.cumsum(0)], axis=0)
    query = anchors[:, None] + np.arange(1, horizon + 1)[None, :] * (source_fps / action_fps)
    rounded = np.round(query)
    query = np.where(np.abs(query - rounded) < 1e-9, rounded, query)
    within = query <= ends[:, None] - 1
    floor = np.floor(query)
    lo = np.minimum(floor.astype(np.int64), n - 1)
    hi = np.minimum(np.ceil(query).astype(np.int64), n - 1)
    alpha = (query - floor)[:, :, None, None]
    linked = (prefix[hi] - prefix[anchors[:, None]]) == 0
    mask = within[:, :, None, None] & linked & valid[lo] & valid[hi]
    values = safe[lo] * (1 - alpha) + safe[hi] * alpha
    return (
        np.where(mask, values, 0.0).reshape(len(anchors), horizon, 14).astype(np.float32),
        mask.reshape(len(anchors), horizon, 14),
        query,
    )


def boolean_ranges(mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("Expected a one-dimensional selection")
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return np.stack([np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)], axis=1).tolist()


def unsafe_windows(bad_frames, bad_links, span=16):
    """Project frame/transition hits onto all inclusive [anchor, anchor+span]."""
    frames = np.asarray(bad_frames, dtype=bool)
    links = np.asarray(bad_links, dtype=bool)
    if frames.ndim != 1 or links.shape != (max(0, len(frames) - 1),) or span < 1:
        raise ValueError("Invalid frame/transition/window shape")
    result = np.ones(len(frames), dtype=bool)
    anchors = np.arange(max(0, len(frames) - span))
    fp = np.r_[0, np.cumsum(frames, dtype=np.int64)]
    lp = np.r_[0, np.cumsum(links, dtype=np.int64)]
    result[anchors] = (fp[anchors + span + 1] - fp[anchors] > 0) | (lp[anchors + span] - lp[anchors] > 0)
    return result


def supervised_jump_rejections(
    q, quality_valid, stored_h32_mask, base_starts, source_frames, timestamps_ns, *, limit_deg=25.0
):
    """Activate a >25deg native link only if an old valid H32 observes it.

    At 30->60Hz the midpoint of link t->t+1 is target slot 2*(t-anchor).
    Once activated by any base-retained chunk, reject ALL base chunks spanning
    that link, including chunks whose own masks blocked it for another reason.
    Existing >90deg/endpoint/boundary masks are consumed, never recomputed here.
    """
    angles = np.asarray(q, dtype=np.float64)  # (T,2,7), raw scalar branches.
    valid = np.asarray(quality_valid, dtype=bool)
    masks = np.asarray(stored_h32_mask, dtype=bool)  # (T,32,14).
    old = np.asarray(base_starts, dtype=bool)
    frames, times = np.asarray(source_frames), np.asarray(timestamps_ns)
    n = len(angles)
    if angles.shape != (n, 2, 7) or valid.shape != angles.shape or masks.shape != (n, 32, 14):
        raise ValueError("joint or original H32 mask shape mismatch")
    if any(a.shape != (n,) for a in (old, frames, times)) or limit_deg <= 0 or not np.isfinite(limit_deg):
        raise ValueError("invalid native carrier or jump threshold")
    if not np.isfinite(angles[valid]).all():
        raise ValueError("nonfinite original valid joint angle")
    if old[max(0, n - 16) :].any():
        raise ValueError("base selector contains a padded H32 start")
    continuous = (np.diff(frames) == 1) & (np.diff(times) > 0) & (np.diff(times) <= 50_000_000)
    hit = np.abs(np.diff(angles, axis=0)) > np.deg2rad(limit_deg)
    hit &= valid[:-1] & valid[1:] & continuous[:, None, None]
    active_dimensions = np.zeros_like(hit)
    for t, arm, dim in np.argwhere(hit):
        lo = max(0, int(t) - 15)
        anchors = np.flatnonzero(old[lo : t + 1]) + lo
        if len(anchors) and masks[anchors, 2 * (t - anchors), 7 * arm + dim].any():
            active_dimensions[t, arm, dim] = True
    links = active_dimensions.any(axis=(1, 2))
    rejected = old & unsafe_windows(np.zeros(n, bool), links, span=16)
    return (
        rejected,
        links,
        {
            "raw_quality_valid_dimension_hits": int(hit.sum()),
            "active_supervised_dimension_hits": int(active_dimensions.sum()),
            "active_native_links": int(links.sum()),
            "removed_chunks": int(rejected.sum()),
            "strict_limit_deg": float(limit_deg),
        },
    )


def plan_repair(q, valid, frames, times, available):
    q = np.asarray(q, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    frames = np.asarray(frames)
    times = np.asarray(times)
    available = np.asarray(available, dtype=bool)
    if q.ndim != 3 or q.shape[1:] != (2, 7) or valid.shape != q.shape or not len(q):
        raise ValueError("Expected q/valid(T,2,7)")
    n = len(q)
    if any(x.shape != (n,) for x in [frames, times, available]) or any(
        x.dtype.kind not in "iu" for x in [frames, times]
    ):
        raise ValueError("Invalid native indices/clock")
    finite = np.isfinite(q)
    principal = np.zeros_like(q)
    principal[finite] = (q[finite] + np.pi) % (2 * np.pi) - np.pi
    k = np.zeros_like(q, dtype=np.int64)
    rounds = np.rint((q[finite] - principal[finite]) / (2 * np.pi))
    if (np.abs(rounds) >= 2**52).any():
        raise ValueError("Turn count outside exact integer range")
    k[finite] = rounds.astype(np.int64)
    fixed = q.copy()
    fixed[finite] = q[finite] - 2 * np.pi * k[finite]
    # Wrist flexion is the sixth coordinate on each arm.
    legal = finite.copy()
    legal[:, :, 5] &= (fixed[:, :, 5] >= -np.pi / 2) & (fixed[:, :, 5] <= np.pi / 2)
    original_trusted = valid & finite & available[:, None, None]
    new_valid = original_trusted & legal
    newly_invalid = original_trusted & ~legal
    pair = new_valid[:-1] & new_valid[1:]
    raw_delta = np.diff(np.where(finite, q, 0), axis=0)
    fixed_delta = np.diff(np.where(finite, fixed, 0), axis=0)
    across = np.zeros(n - 1, bool)
    for hand in range(2):
        for dim in range(7):
            obs = np.flatnonzero(new_valid[:, hand, dim])
            change = k[obs[1:], hand, dim] != k[obs[:-1], hand, dim]
            across[obs[1:][change] - 1] = True
    # Recheck motion where an integer turn was removed, plus both wrists.
    repaired_pair = (k[:-1] != 0) | (k[1:] != 0)
    repaired_pair[:, :, 5] = True
    dt = np.diff(times)

    def any_coordinate(mask):
        return np.any(mask, axis=(1, 2))

    reasons = {
        "source_gap": (np.diff(frames) != 1) | (dt <= 0) | (dt > 50_000_000),
        "unavailable_source": ~(available[:-1] & available[1:]),
        "newly_invalid_boundary": any_coordinate(newly_invalid[:-1] != newly_invalid[1:]),
        "integer_turn_change": any_coordinate(pair & (k[:-1] != k[1:])),
        "integer_turn_change_across_observations": across,
        "raw_repaired_jump": any_coordinate(pair & repaired_pair & (np.abs(raw_delta) > np.deg2rad(25.0))),
        "corrected_repaired_jump": any_coordinate(
            pair & repaired_pair & (np.abs(fixed_delta) > np.deg2rad(25.0))
        ),
    }
    cuts = np.logical_or.reduce(list(reasons.values()))
    same = pair & (k[:-1] == k[1:])
    if not np.allclose(raw_delta[same], fixed_delta[same], atol=1e-12, rtol=0):
        raise ValueError("Within-branch motion changed")
    if np.any(new_valid & ~valid):
        raise ValueError("Mask resurrection")
    if not np.allclose(np.sin(q[finite]), np.sin(fixed[finite]), atol=1e-10, rtol=0) or not np.allclose(
        np.cos(q[finite]), np.cos(fixed[finite]), atol=1e-10, rtol=0
    ):
        raise ValueError("Integer-turn rotation mismatch")
    return dict(q=fixed, valid=new_valid, turns=k, cuts=cuts, reasons=reasons)


SPAN = 16


def safe_starts(anchors, cuts):
    anchors = np.asarray(anchors)
    cuts = np.asarray(cuts, dtype=bool)
    if anchors.ndim != 1 or anchors.dtype.kind not in "iu" or cuts.ndim != 1:
        raise ValueError("Invalid starts/cuts")
    if np.any(anchors < 0) or np.any(anchors + SPAN > len(cuts)):
        raise ValueError("Incomplete native H32 support")
    prefix = np.r_[0, np.cumsum(cuts, dtype=np.int64)]
    return prefix[anchors + SPAN] == prefix[anchors]


def episode_labels(fit, frames, base_segments, base_starts):
    """Join one episode to its fitted recording by 30 Hz carrier frame ID."""
    frames = np.asarray(frames)
    fit_frames = np.asarray(fit["source_frame_index"])
    if frames.dtype.kind not in "iu" or not len(frames) or np.any(np.diff(frames.astype(np.int64)) <= 0):
        raise ValueError("Episode carrier frame IDs must be increasing integers")
    if not len(fit_frames) or np.any(np.diff(fit_frames) <= 0):
        raise ValueError("Fit carrier frame IDs must be strictly increasing")
    n = len(frames)
    indices = np.searchsorted(fit_frames, frames)
    matched = indices < len(fit_frames)
    matched[matched] &= fit_frames[indices[matched]] == frames[matched]
    if not matched.any():
        raise ValueError(
            "No episode frame matches this recording; check the recording and --first-frame/--frame-column"
        )
    ids = indices[matched]
    times = np.zeros(n, dtype=np.int64)
    available = np.zeros(n, dtype=bool)
    q = np.full((n, 2, 7), np.nan, dtype=np.float64)
    valid = np.zeros(q.shape, dtype=bool)
    times[matched] = fit["timestamp_ns"][ids]
    available[matched] = fit["fitted_frame"][ids]
    q[matched] = fit["arm7_left_right"][ids]
    valid[matched] = fit["joint_quality_valid"][ids] & available[matched, None, None]

    base = np.zeros(n, dtype=bool)
    for start, end in base_segments:
        if not 0 <= start < end <= n:
            raise ValueError(f"Invalid clean segment [{start}, {end}) in episode of length {n}")
        base[start : max(start, end - SPAN)] = True
    if base_starts is not None:
        permitted = np.zeros(n, dtype=bool)
        for lo, hi in base_starts:
            permitted[lo:hi] = True
        base &= permitted

    anchors = np.flatnonzero(base)
    supported = (np.diff(frames) == 1) & (np.diff(times) > 0) & (np.diff(times) <= 50_000_000)
    supported &= available[:-1] & available[1:]
    old_mask = np.zeros((n, 32, 14), dtype=bool)
    raw_chunks = joint_h32_chunks(
        q, valid, anchors, segment_ends=np.full(len(anchors), n), links_valid=supported
    )
    old_mask[anchors] = raw_chunks[1]
    del raw_chunks
    rejected, jump_links, _ = supervised_jump_rejections(q, valid, old_mask, base, frames, times)
    plan = plan_repair(q, valid, frames, times, available)
    cuts = plan["cuts"] | jump_links
    anchors = anchors[~rejected[anchors] & safe_starts(anchors, cuts)]
    actions = np.zeros((n, 32, 14), dtype=np.float32)
    masks = np.zeros(actions.shape, dtype=bool)
    values, mask, _ = joint_h32_chunks(
        plan["q"], plan["valid"], anchors, segment_ends=np.full(len(anchors), n), links_valid=~cuts
    )
    masks[anchors] = mask & old_mask[anchors]
    actions[anchors] = np.where(masks[anchors], values, 0.0)
    states = np.where(plan["valid"], plan["q"], 0.0).reshape(n, 14).astype(np.float32)
    state_masks = plan["valid"].reshape(n, 14)
    keep = np.zeros(n, dtype=bool)
    keep[anchors] = True
    clean_segments = []
    for start, end in base_segments:
        edges = [start, *(start + np.flatnonzero(cuts[start : end - 1]) + 1).tolist(), end]
        clean_segments.extend([a, b] for a, b in zip(edges, edges[1:]))
    return {
        "observation.skel_joint_position": states,
        "observation.skel_joint_mask": state_masks,
        "action.skel_joint_position": actions,
        "action.skel_joint_mask": masks,
    }, {
        "clean_segments": clean_segments,
        "valid_start_ranges": boolean_ranges(keep),
        "valid_start_window": {"physical_window_span": SPAN},
    }


def write_episode(fit_path, episode_path, output, first_frame, frame_column, base_filter):
    """Keep the EEF rows and schema, append SKEL columns and write the sampler sidecar."""
    import json
    import os
    import re
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import pyarrow as pa
    import pyarrow.parquet as pq

    match = re.fullmatch(r"episode_([0-9]+)\.parquet", output.name)
    if match is None:
        raise ValueError("--output must be named episode_NNNNNN.parquet")
    episode = int(match.group(1))
    sidecar = output.with_suffix(".skel.json")
    if output.exists():
        raise FileExistsError(output)
    table = pq.ParquetFile(episode_path).read()
    if "episode_index" in table.column_names and not np.all(table["episode_index"].to_numpy() == episode):
        raise ValueError("Episode index in the input does not match the output filename")
    n = len(table)
    frames = (
        first_frame + np.arange(n, dtype=np.int64) if frame_column is None else table[frame_column].to_numpy()
    )
    base_segments, base_starts = [[0, n]], None
    if base_filter is not None:
        with base_filter.open() as stream:
            (row,) = (r for r in map(json.loads, stream) if r["episode_index"] == episode)
        base_segments = row["clean_segments"]
        base_starts = row.get("valid_start_ranges")
        if base_starts is not None and row["valid_start_window"]["physical_window_span"] != SPAN:
            raise ValueError("The input frame filter was built for a different window length")
    with np.load(fit_path, allow_pickle=False) as fit:
        columns, ranges = episode_labels(fit, frames, base_segments, base_starts)
    for name, values in columns.items():
        if name in table.column_names:
            raise ValueError(f"Input already contains {name}; use the EEF episode before adding SKEL")
        array = pa.array(values.reshape(-1))
        for width in reversed(values.shape[1:]):
            array = pa.FixedSizeListArray.from_arrays(array, width)
        table = table.append_column(name, array)
    row = {"episode_index": episode, **ranges}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        pq.write_table(table, staged)
        metadata = Path(tmp) / sidecar.name
        metadata.write_text(json.dumps(row, separators=(",", ":")) + "\n")
        if sidecar.exists():
            if json.loads(sidecar.read_text()) != row:
                raise FileExistsError(sidecar)
        else:
            os.link(metadata, sidecar)
        os.link(staged, output)
    count = sum(hi - lo for lo, hi in ranges["valid_start_ranges"])
    print(f"Wrote {output} and {sidecar.name} ({n} rows, {count} valid starts)")
