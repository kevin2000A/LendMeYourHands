"""Chunk-start offsets between poses in their own instantaneous camera frames."""
from __future__ import annotations

import torch
from .frozen_ego_action import rot6d_columns_to_matrix, rotation_log

ACTION_SEMANTICS = 'wam.per_frame_ego_chunk_start/v1'


def per_frame_relative(state, state_mask, action, action_mask, pose_starts):
    """[N,H+1,80] retimed local-camera states -> [N,H,80] relative actions.

    Preserve stored action masks and grippers, making this a label-only change.
    Fractional times use the production state interpolation (XYZ lerp/rotation
    slerp). The restored k-th target is in C_k, not C_0 or a world frame.
    """
    n, h, width = action.shape
    if state.shape != (n, h+1, width) or state_mask.shape != state.shape or action_mask.shape != action.shape:
        raise ValueError('Per-frame relative requires matched H+1 states and H actions')
    result = action.clone()
    for start in pose_starts:
        pose = state[..., start:start+9].double()
        valid = state_mask[..., start:start+9].all(-1)
        required = action_mask[..., start:start+6].any(-1)
        available = valid[:, :1] & valid[:, 1:]
        if bool((required & ~available).any()):
            raise ValueError('Stored valid target lacks its own-camera state pose')
        if not bool(torch.isfinite(pose[valid]).all()):
            raise ValueError('Nonfinite valid own-camera pose')
        rotation = torch.eye(3, device=pose.device, dtype=pose.dtype).expand(n,h+1,3,3).clone()
        rotation[valid] = rot6d_columns_to_matrix(pose[..., 3:9][valid])
        delta_p = pose[:, 1:, :3] - pose[:, :1, :3]
        delta_r = rotation[:, 1:] @ rotation[:, :1].transpose(-1,-2)
        values = torch.cat((delta_p, rotation_log(delta_r)), -1).to(result.dtype)
        result[..., start:start+6] = torch.where(action_mask[..., start:start+6], values, 0.)
    return result


def relative_stat_windows(ds, parquet, episode, starts, segment_end, episode_len):
    """Use the exact image-free production window reader for full statistics."""
    if ds.canonical_adapter.get('relative_action_transform') != 'per_frame_camera':
        raise ValueError('Per-frame statistics require explicit per_frame_camera labels')
    return ds._frozen_camera_windows(parquet, episode, starts, segment_end, episode_len)
