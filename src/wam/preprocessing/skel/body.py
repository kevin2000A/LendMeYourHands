"""Read synchronized body22 positions and native joint orientations."""

from __future__ import annotations

from pathlib import Path
from fractions import Fraction
import math

import numpy as np

JOINT_NAMES = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
PARENTS = np.asarray([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
UPPER = np.asarray([0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21])
LOWER = np.asarray([1, 2, 4, 5, 7, 8, 10, 11])
BODY = "/pose/body"
UPPER_POSE = "/pose/upper_body"
LOWER_POSE = "/pose/lower_body"
UPPER_BAD = "/annotation/bad_frame/pose/upper_body"
LOWER_BAD = "/annotation/bad_frame/pose/lower_body"
VIDEO = "/sensor/camera/head_left/video"
METADATA = "/session/metadata"
TOPICS = (BODY, UPPER_POSE, LOWER_POSE, UPPER_BAD, LOWER_BAD, METADATA)


def quaternion_matrices(wxyz: np.ndarray) -> np.ndarray:
    """Convert finite nonzero wxyz quaternions to rotations, shape (...,3,3)."""
    if wxyz.shape[-1] != 4 or not np.isfinite(wxyz).all():
        raise ValueError("Nonfinite or incorrectly shaped quaternion")
    lengths = np.linalg.norm(wxyz, axis=-1, keepdims=True)
    if np.any(lengths < 1e-8):
        raise ValueError("Zero quaternion; source orientation is unavailable")
    w, x, y, z = np.moveaxis(wxyz / lengths, -1, 0)
    values = (
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
    )
    return np.stack(values, axis=-1).reshape((*wxyz.shape[:-1], 3, 3))


def pose_array(message, size: int) -> np.ndarray:
    if len(message.transforms) != size:
        raise ValueError(f"Expected {size} transforms, got {len(message.transforms)}")
    result = np.asarray(
        [[p.pos.x, p.pos.y, p.pos.z, p.quat.w, p.quat.x, p.quat.y, p.quat.z] for p in message.transforms],
        dtype=np.float64,
    )
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite native pose; preserve source and diagnose before fitting")
    return result


def load_body_sample(path: Path, *, allow_missing_lower_bones: bool):
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    rows = {topic: {} for topic in TOPICS}
    video_times = []
    factory = DecoderFactory()
    with path.open("rb") as stream:
        reader = make_reader(stream)
        # One pass avoids rereading a remote object for the video frame join.
        # Retain only encoded video timestamps; never decode video payloads.
        for schema, channel, message in reader.iter_messages(topics=(*TOPICS, VIDEO)):
            timestamp = int(message.log_time)
            if channel.topic == VIDEO:
                video_times.append(timestamp)
                continue
            decoder = factory.decoder_for(channel.message_encoding, schema)
            if decoder is None:
                raise ValueError(f"No protobuf decoder for {channel.topic}")
            decoded = decoder(message.data)
            if timestamp in rows[channel.topic]:
                raise ValueError(f"Duplicate timestamp in {channel.topic}: {timestamp}")
            if channel.topic != METADATA and hasattr(decoded, "header"):
                if int(decoded.header.ts) != timestamp:
                    raise ValueError(f"header.ts/log_time disagree: {channel.topic}")
            rows[channel.topic][timestamp] = decoded
    timestamps = np.asarray(sorted(rows[BODY]), dtype=np.int64)
    if not len(timestamps) or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Body timestamps empty or not strictly increasing")
    target_times = set(map(int, timestamps))
    for topic in TOPICS:
        if topic != METADATA and set(rows[topic]) != target_times:
            raise ValueError(f"{topic} timestamp coverage differs from body")
    if len(rows[METADATA]) != 1:
        raise ValueError("Expected exactly one session metadata message")

    if len(video_times) != len(set(video_times)):
        raise ValueError("Duplicate head-camera frame timestamps")
    frame_lookup = {t: i for i, t in enumerate(video_times)}
    if not target_times.issubset(frame_lookup):
        raise ValueError("Body timestamp has no exact head-camera source frame")

    poses = np.stack([pose_array(rows[BODY][int(t)], 22) for t in timestamps])  # (T,22,7)
    for topic, indices in ((UPPER_POSE, UPPER), (LOWER_POSE, LOWER)):
        part = np.stack([pose_array(rows[topic][int(t)], len(indices)) for t in timestamps])
        if not np.array_equal(part, poses[:, indices]):
            raise ValueError(f"{topic} does not match the official body22 mapping")
    positions, quaternion = poses[..., :3], poses[..., 3:]
    rotations = quaternion_matrices(quaternion)  # (T,22,3,3), world_from_joint
    offsets = np.zeros_like(positions)
    for j in range(1, 22):
        parent = int(PARENTS[j])
        inv_parent = rotations[:, parent].swapaxes(-1, -2)
        offsets[:, j] = np.einsum("tij,tj->ti", inv_parent, positions[:, j] - positions[:, parent])
    upper_bad = np.asarray([rows[UPPER_BAD][int(t)].is_bad for t in timestamps], dtype=bool)
    lower_bad = np.asarray([rows[LOWER_BAD][int(t)].is_bad for t in timestamps], dtype=bool)
    valid = np.ones((len(timestamps), 22), dtype=bool)
    valid[:, UPPER] &= ~upper_bad[:, None]
    valid[:, LOWER] &= ~lower_bad[:, None]
    # Use only endpoints admitted by the source group quality flags.
    bone_offsets = np.zeros((22, 3), dtype=np.float64)
    for j in range(1, 22):
        good = valid[:, j] & valid[:, int(PARENTS[j])]
        if not good.any():
            if not allow_missing_lower_bones or j not in LOWER:
                raise ValueError(f"No admitted observations for bone {JOINT_NAMES[j]}")
            # Unobserved geometry stays unavailable; never use source-bad poses
            # to estimate a bone, or invent a zero/rest/default bone length.
            bone_offsets[j] = np.nan
            continue
        bone_offsets[j] = np.median(offsets[good, j], axis=0)
    devices = next(iter(rows[METADATA].values())).devices
    (head_camera,) = [device for device in devices if device.device_type == "head_left_camera"]
    return {
        "timestamp_ns": timestamps,
        "source_frame_index": np.asarray([frame_lookup[int(t)] for t in timestamps], dtype=np.int64),
        "world_joint_positions_m": positions,
        "world_from_joint_rotation": rotations,
        "native_parent_frame_bone_offsets_m": bone_offsets,
        "body_joint_valid": valid,
    }, float(head_camera.fps)


class ExcludedSourceFPS(ValueError):
    """The source rate lies in the excluded interval for EgoStandard-body."""


def source_fps_policy(source_fps):
    fps = float(source_fps)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"invalid source FPS {source_fps}")
    if fps < 45:
        return "all_frames"
    if fps == 60:
        return "every_other_frame"
    if fps < 60:
        return "exclude"
    raise ValueError(f"unsupported source FPS {source_fps}; above 60 requires a policy")


def carrier_frame_indices(frame_count, source_fps):
    policy = source_fps_policy(source_fps)
    if policy == "exclude":
        raise ExcludedSourceFPS(f"source FPS {source_fps} is in excluded [45, 60) interval")
    return np.arange(frame_count, dtype=np.int64)[:: 2 if policy == "every_other_frame" else 1]


def retime_timestamps_to_30hz(timestamps, source_fps):
    """Apply the approved carrier policy, preserving real timestamp gaps.

    Scale elapsed integer nanoseconds, not floating-point epoch timestamps.
    Below 45 Hz keep all rows and scale elapsed time by source_fps / 30.
    At exactly 60 Hz keep even-indexed rows and their original timestamps.
    """
    policy = source_fps_policy(source_fps)
    if policy == "exclude":
        raise ExcludedSourceFPS(f"source FPS {source_fps} is in excluded [45, 60) interval")
    raw = np.asarray(timestamps)
    if raw.ndim != 1 or raw.dtype != np.dtype("int64") or not len(raw):
        raise ValueError("timestamps must be a nonempty int64 vector")
    if raw[0] < 0 or np.any(raw[1:] <= raw[:-1]):
        raise ValueError("timestamps must be nonnegative and strictly increasing")
    if source_fps == 30:
        return raw
    if policy == "every_other_frame":
        return raw[::2]
    elapsed = raw - raw[0]
    scale = Fraction(str(float(source_fps))) / 30
    numerator, denominator = scale.numerator, scale.denominator
    maximum = int(elapsed[-1])
    origin = int(raw[0])
    if origin + (maximum * numerator + denominator // 2) // denominator > np.iinfo(np.int64).max:
        raise ValueError("retimed timestamps exceed int64 nanoseconds")
    # Python integer arithmetic also handles nonintegral rates without epoch loss.
    retimed = np.fromiter(
        (origin + (int(dt) * numerator + denominator // 2) // denominator for dt in elapsed),
        dtype=np.int64,
        count=len(elapsed),
    )
    if np.any(retimed[1:] <= retimed[:-1]):
        raise ValueError("retimed timestamps are not strictly increasing")
    return retimed


def read_mcap(path, source, *, allow_missing_lower_bones=False):
    standard = source == "egostandard-body"
    native, fps = load_body_sample(path, allow_missing_lower_bones=standard or allow_missing_lower_bones)
    if not standard:
        # EgoPro keeps the original head-camera frame IDs and measured timestamps.
        return native
    # Retain camera frame identity when body observations are missing.
    frames = native["source_frame_index"]
    selected = carrier_frame_indices(int(frames[-1]) + 1, fps)
    keep = np.isin(frames, selected)
    # Apply exactly the source-clock conversion used for the RGB carrier.
    if fps == 60:
        times = native["timestamp_ns"][keep]
    else:
        times = retime_timestamps_to_30hz(native["timestamp_ns"], fps)
    for key in ("world_joint_positions_m", "world_from_joint_rotation", "body_joint_valid"):
        native[key] = native[key][keep]
    native["timestamp_ns"] = times
    native["source_frame_index"] = np.searchsorted(selected, frames[keep])
    return native
