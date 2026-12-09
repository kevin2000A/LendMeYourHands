"""RoboTwin EEF actions as chunk-start offsets in the frame the poses are stored in (the current WAM EEF convention;
for demo_clean that is the head camera OpenCV frame, i.e. the ego per-frame camera convention).

The public release stores, per arm, absolute world-frame [xyz, quat_wxyz, gripper] (16-D for two arms) and
action[t] == state[t + 1]. States become [xyz, column-first rotation-6D, gripper] (20-D). Each action of the
chunk becomes its offset from the chunk-start pose (the last observed state) in world axes:

    dp_k = p_k - p_0,    dR_k = log(R_k R_0^T) (left-multiplied, world frame),    gripper absolute

as the ego per-frame labels (wam.per_frame_ego_chunk_start/v1) and LiberoRelativeChunkTransform do. This replaces
the September EEF-local convention (R_0^T dp, log(R_0^T R_k)).

The chunk start is the current frame, at `chunk_start_index` of the state window. The native robot video window is
state offsets [-60 (anchor), -32 (recent), 0, 1, ..., 32] -> index 2; the last state is offset +32 (future).
"""
from __future__ import annotations

from typing import Iterable

import torch

from wam.datasets.frozen_ego_action import (quaternion_to_matrix, rot6d_columns_to_matrix, rotation_exp,
                                            rotation_log)

ARM_STARTS = (0, 8)  # raw 16-D: per arm [x, y, z, qw, qx, qy, qz, gripper]


def _unit_quaternion(q: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    if bool((norm <= 1e-8).any()):
        raise ValueError('RoboTwin EEF data contains a zero-norm quaternion')
    return q / norm


def _rot6d_columns(r: torch.Tensor) -> torch.Tensor:
    return r[..., :, :2].transpose(-2, -1).reshape(*r.shape[:-2], 6)


class RobotwinEefChunkStartTransform:
    """Raw 16-D state/action -> 20-D state, 14-D chunk-start world-axes action (and back)."""

    def __init__(self, chunk_start_index: int, window_length: int, keys: Iterable[str] = ('default',)) -> None:
        self.chunk_start_index = int(chunk_start_index)
        self.window_length = int(window_length)
        if not 0 <= self.chunk_start_index < self.window_length:
            raise ValueError(f'chunk_start_index {chunk_start_index} outside a {window_length}-state window')
        self.keys = tuple(keys)

    def _start(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape[-2] != self.window_length:
            raise ValueError(f'Expected a {self.window_length}-state window, got {tuple(state.shape)}')
        return state[..., self.chunk_start_index:self.chunk_start_index + 1, :]

    @staticmethod
    def state_to_wam(state: torch.Tensor) -> torch.Tensor:
        """[..., 16] -> [..., 20]: per arm [xyz, rot6d (columns), gripper]."""
        if state.shape[-1] != 16:
            raise ValueError(f'RoboTwin EEF state must be 16-D, got {tuple(state.shape)}')
        arms = []
        for s in ARM_STARTS:
            rotation = quaternion_to_matrix(_unit_quaternion(state[..., s + 3:s + 7]))
            arms.append(torch.cat((state[..., s:s + 3], _rot6d_columns(rotation), state[..., s + 7:s + 8]), -1))
        return torch.cat(arms, -1)

    @staticmethod
    def action_to_wam(action: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """action [..., H, 16] absolute targets, start [..., 1, 16] chunk-start state -> [..., H, 14]."""
        if action.shape[-1] != 16 or start.shape[-1] != 16:
            raise ValueError(f'RoboTwin EEF action/state must be 16-D, got {tuple(action.shape)}, {tuple(start.shape)}')
        arms = []
        for s in ARM_STARTS:
            r0 = quaternion_to_matrix(_unit_quaternion(start[..., s + 3:s + 7]))
            rk = quaternion_to_matrix(_unit_quaternion(action[..., s + 3:s + 7]))
            dp = action[..., s:s + 3] - start[..., s:s + 3]
            dr = rotation_log(rk @ r0.transpose(-1, -2))
            arms.append(torch.cat((dp, dr, action[..., s + 7:s + 8]), -1))
        return torch.cat(arms, -1)

    @staticmethod
    def action_from_wam(action: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """action [..., H, 14] offsets, start [..., 1, 20] WAM state -> absolute [..., H, 16] (quat wxyz)."""
        if action.shape[-1] != 14 or start.shape[-1] != 20:
            raise ValueError(f'Expected WAM action/state 14/20-D, got {tuple(action.shape)}, {tuple(start.shape)}')
        from wam.datasets.frozen_ego_action import matrix_to_quaternion
        arms = []
        for a, s in ((0, 0), (7, 10)):
            r0 = rot6d_columns_to_matrix(start[..., s + 3:s + 9])
            rk = rotation_exp(action[..., a + 3:a + 6]) @ r0
            q = matrix_to_quaternion(rk)
            q = torch.where(q[..., :1] < 0, -q, q)
            arms.append(torch.cat((start[..., s:s + 3] + action[..., a:a + 3], q, action[..., a + 6:a + 7]), -1))
        return torch.cat(arms, -1)

    def forward(self, batch):
        if 'state' not in batch:
            raise ValueError('RobotwinEefChunkStartTransform requires state')
        for key in self.keys:
            raw_state = batch['state'][key]
            batch['state'][key] = self.state_to_wam(raw_state)
            if 'action' in batch:
                batch['action'][key] = self.action_to_wam(batch['action'][key], self._start(raw_state))
        return batch

    def backward(self, batch):
        for key in self.keys:
            batch['action'][key] = self.action_from_wam(batch['action'][key], self._start(batch['state'][key]))
        return batch
