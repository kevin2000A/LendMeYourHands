"""Chunk-start EEF-local relative labels derived from stored frozen-camera chunks."""
from __future__ import annotations

import torch
from .frozen_ego_action import rot6d_columns_to_matrix

ACTION_SEMANTICS = 'wam.eef_local_ego_chunk_start/v1'


def eef_local_relative(state, state_mask, action, action_mask, pose_starts):
    """[N,H+1,80] states, [N,H,80] frozen-C0 actions -> [N,H,80] EEF-local actions.

    Stored labels are dp = p_k(C0) - p_0(C0), w = Log(R_k(C0) R_0(C0)^T).
    The chunk-start state row is the anchor itself, so its rotation is R_0(C0).
    EEF-local: R_0^T dp and Log(R_0^T R_k) = R_0^T w (adjoint), i.e. T_0^{-1} T_k.
    Grippers and all masks are unchanged, making this a label-only change.
    """
    n, h, width = action.shape
    if state.shape != (n, h+1, width) or state_mask.shape != state.shape or action_mask.shape != action.shape:
        raise ValueError('EEF-local relative requires matched H+1 states and H actions')
    result = action.clone()
    for start in pose_starts:
        anchor = state[:, 0, start:start+9].double()  # (N,9) xyz + rot6d in C0
        valid = state_mask[:, 0, start:start+9].all(-1)  # (N,)
        required = action_mask[..., start:start+6].any(-1).any(-1)
        if bool((required & ~valid).any()):
            raise ValueError('Stored valid target lacks its chunk-start pose')
        if not bool(torch.isfinite(anchor[valid]).all()):
            raise ValueError('Nonfinite valid chunk-start pose')
        rotation = torch.eye(3, dtype=anchor.dtype).expand(n, 3, 3).clone()
        rotation[valid] = rot6d_columns_to_matrix(anchor[valid, 3:9])
        local_from_c0 = rotation.transpose(-1, -2)[:, None]  # (N,1,3,3) = R_0^T
        stored = action[..., start:start+6].double()  # (N,H,6)
        translation = (local_from_c0 @ stored[..., :3, None]).squeeze(-1)
        omega = (local_from_c0 @ stored[..., 3:6, None]).squeeze(-1)
        values = torch.cat((translation, omega), -1).to(result.dtype)
        result[..., start:start+6] = torch.where(action_mask[..., start:start+6], values, 0.)
    return result


def relative_stat_windows(ds, parquet, episode, starts, segment_end, episode_len):
    """Use the exact image-free production window reader for full statistics."""
    if ds.canonical_adapter.get('relative_action_transform') != 'eef_local':
        raise ValueError('EEF-local statistics require explicit eef_local labels')
    return ds._frozen_camera_windows(parquet, episode, starts, segment_end, episode_len)
