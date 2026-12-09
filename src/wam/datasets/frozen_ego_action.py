"""CPU/GPU-neutral frozen-camera action labels, shared with offline writers.

This file intentionally imports no other WAM module. Offline data workers may
load this exact version by file path without importing the training stack.
"""
from __future__ import annotations

import torch

ACTION_SEMANTICS = "wam.frozen_ego_chunk_start/v1"
SCHEMA_VERSION = "wam.camera_wrist_chunks/v1"
ACTION_HORIZON = 32
ACTION_FPS = 60.0
SOURCE_REFERENCE_SEMANTICS = "wam.source_reference_chunk_start/v1"


def validate_relative_contract(info, adapter, *, fps, slow_motion_factor,
                               action_size, global_sample_stride, action_key):
    """Accept only the two explicitly declared stored relative contracts."""
    contract = info.get("relative_chunk_contract", info.get("camera_chunk_contract", {}))
    known = {
        ACTION_SEMANTICS: (60., "current_ego_camera_frozen_at_chunk_start"),
        SOURCE_REFERENCE_SEMANTICS: (30., "source_reference_fixed"),
    }
    expected = known.get(contract.get("action_semantics"))
    if expected is None:
        raise ValueError("Unknown stored relative action semantics")
    rate, reference = expected
    if (contract.get("horizon") != action_size or action_size != 32
            or contract.get("action_fps") != rate
            or contract.get("reference") != reference
            or contract.get("values_normalized") is not False
            or contract.get("source_fps") != fps
            or tuple(info["features"][action_key]["shape"]) != (32, 14)
            or global_sample_stride != 1 or abs(fps*slow_motion_factor-rate) > 1e-8
            or adapter.get("relative_action_fps", rate) != rate
            or adapter.get("relative_reference", reference) != reference):
        raise ValueError("Stored relative H32 contract, reference or action FPS mismatch")
    if contract["action_semantics"] == SOURCE_REFERENCE_SEMANTICS:
        if adapter.get("relative_action_fps") != rate or adapter.get("relative_reference") != reference:
            raise ValueError("Source-reference relative chunks require explicit FPS and reference")
    return contract


def source_reference_chunks(state, state_mask, *, segment_ends, horizon=32):
    """H32 at source rate: p[k]-p[0], Log(R[k]R[0]^T), future gripper.

    This operates directly in the existing reference; it has no camera input.
    """
    state = torch.as_tensor(state, dtype=torch.float64)
    mask = torch.as_tensor(state_mask, dtype=torch.bool)
    if state.ndim != 2 or state.shape[1] != 20 or mask.shape != state.shape:
        raise ValueError("Source-reference state and mask must be [T,20]")
    if not bool(torch.isfinite(state[mask]).all()):
        raise ValueError("Nonfinite declared-valid source-reference state")
    n = len(state)
    ends = torch.as_tensor(segment_ends, dtype=torch.long)
    if ends.shape != (n,) or bool(((ends < torch.arange(n)) | (ends > n)).any()):
        raise ValueError("Invalid exclusive segment ends")
    hands = state.reshape(n, 2, 10)
    hm = mask.reshape_as(hands)
    pose_valid = hm[..., :9].all(-1)
    rotation = torch.eye(3, dtype=state.dtype).expand(n, 2, 3, 3).clone()
    rotation[pose_valid] = rot6d_columns_to_matrix(hands[..., 3:9][pose_valid])
    query = torch.arange(n)[:, None] + torch.arange(1, horizon+1)[None, :]
    temporal = query < ends[:, None]
    future = query.clamp(max=n-1)
    valid = pose_valid[:, None] & pose_valid[future] & temporal[..., None]
    delta_p = hands[future, :, :3] - hands[:, None, :, :3]
    omega = rotation_log(rotation[future] @ rotation[:, None].transpose(-1, -2))
    grip = hands[future, :, 9]
    gm = hm[future, :, 9] & temporal[..., None]
    action = torch.cat((delta_p, omega, grip[..., None]), -1)  # (T,H,2,7)
    valid = torch.cat((valid[..., None].expand(n, horizon, 2, 6), gm[..., None]), -1)
    return (torch.where(valid, action, 0).reshape(n, horizon, 14).float(),
            valid.reshape(n, horizon, 14))


def matrix_to_quaternion(r: torch.Tensor) -> torch.Tensor:
    """(...,3,3) -> (...,4), unit WXYZ; stable at a pi rotation."""
    r00, r01, r02 = r[..., 0, :].unbind(-1)
    r10, r11, r12 = r[..., 1, :].unbind(-1)
    r20, r21, r22 = r[..., 2, :].unbind(-1)
    a = torch.stack((1+r00+r11+r22, 1+r00-r11-r22,
                     1-r00+r11-r22, 1-r00-r11+r22), -1).clamp_min(0).sqrt()
    candidates = torch.stack((
        torch.stack((a[..., 0]**2, r21-r12, r02-r20, r10-r01), -1),
        torch.stack((r21-r12, a[..., 1]**2, r10+r01, r02+r20), -1),
        torch.stack((r02-r20, r10+r01, a[..., 2]**2, r12+r21), -1),
        torch.stack((r10-r01, r20+r02, r21+r12, a[..., 3]**2), -1),
    ), -2) / (2*a.clamp_min(0.1)[..., :, None])
    idx = a.argmax(-1)[..., None, None].expand(*a.shape[:-1], 1, 4)
    q = candidates.gather(-2, idx).squeeze(-2)
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    # w>=0 gives the principal rotation; at exact pi the largest axis wins.
    return torch.where(q[..., :1] < 0, -q, q)


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), -1).reshape(*q.shape[:-1], 3, 3)


def rotation_log(r: torch.Tensor) -> torch.Tensor:
    q = matrix_to_quaternion(r)
    magnitude = torch.linalg.vector_norm(q[..., 1:], dim=-1, keepdim=True)
    angle = 2*torch.atan2(magnitude, q[..., :1].clamp_min(0))
    scale = torch.where(magnitude > 1e-12, angle/magnitude.clamp_min(1e-12), 2.0)
    return q[..., 1:] * scale


def rotation_exp(v: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    factor = 0.5*torch.sinc(angle/(2*torch.pi))
    return quaternion_to_matrix(torch.cat((torch.cos(angle/2), v*factor), -1))


def slerp(q0: torch.Tensor, q1: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    dot = (q0*q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(0, 1)
    theta = torch.acos(dot)
    sine = torch.sin(theta)
    a = alpha[..., None]
    spherical = (torch.sin((1-a)*theta)*q0 + torch.sin(a*theta)*q1) / sine.clamp_min(1e-12)
    linear = (1-a)*q0 + a*q1
    q = torch.where(dot > 0.9995, linear, spherical)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)


def rot6d_columns_to_matrix(x: torch.Tensor) -> torch.Tensor:
    first = x[..., :3]
    n1 = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
    first = first / n1.clamp_min(1e-12)
    second = x[..., 3:] - (first*x[..., 3:]).sum(-1, keepdim=True)*first
    n2 = torch.linalg.vector_norm(second, dim=-1, keepdim=True)
    if bool(((n1 < 1e-8) | (n2 < 1e-8)).any()):
        raise ValueError('degenerate Rot6D on a declared-valid pose')
    second = second / n2
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), -1)


class FrozenEgoTrajectory:
    """Precompute world poses once per carrier; query many anchor batches.

    A missing camera invalidates pose labels, not independently valid grippers.
    Segment endpoints and link validity affect labels only, never index selection.
    """

    def __init__(self, state, state_mask, world_from_camera, camera_valid,
                 *, source_fps: float, links_valid=None):
        state = torch.as_tensor(state)
        self.device = state.device
        self.state = state.to(torch.float64)
        self.mask = torch.as_tensor(state_mask, dtype=torch.bool, device=self.device)
        self.camera = torch.as_tensor(world_from_camera, dtype=torch.float64, device=self.device)
        self.camera_valid = torch.as_tensor(camera_valid, dtype=torch.bool, device=self.device)
        self.source_fps = float(source_fps)
        self.length = len(state)
        if self.length < 1 or self.state.shape != (self.length, 20):
            raise ValueError('state must be nonempty [T,20]')
        if self.mask.shape != self.state.shape or self.camera.shape != (self.length, 4, 4):
            raise ValueError('state mask or camera shape differs from the carrier')
        if self.camera_valid.shape != (self.length,) or not (0 < self.source_fps < float('inf')):
            raise ValueError('invalid camera mask or source FPS')
        if not bool(torch.isfinite(self.state[self.mask]).all()):
            raise ValueError('nonfinite declared-valid state')
        valid_cameras = self.camera[self.camera_valid]
        eye = torch.eye(3, dtype=torch.float64, device=self.device)
        if not bool(torch.isfinite(valid_cameras).all()):
            raise ValueError('nonfinite declared-valid camera')
        if len(valid_cameras):
            r = valid_cameras[:, :3, :3]
            bottom = torch.tensor([0., 0., 0., 1.], dtype=torch.float64, device=self.device)
            if (not torch.allclose(r.transpose(-1, -2) @ r, eye.expand_as(r), atol=2e-3, rtol=0)
                    or bool((torch.linalg.det(r)-1).abs().gt(2e-3).any())
                    or not torch.allclose(valid_cameras[:, 3], bottom.expand(len(r), 4), atol=1e-5, rtol=0)):
                raise ValueError('non-rigid declared-valid camera transform')
        self.camera = self.camera.clone()
        self.camera[~self.camera_valid] = torch.eye(4, dtype=torch.float64, device=self.device)
        hands = self.state.reshape(self.length, 2, 10)  # (T,hand,xyz+Rot6D+g)
        hand_mask = self.mask.reshape(self.length, 2, 10)
        self.pose_valid = hand_mask[..., :9].all(-1) & self.camera_valid[:, None]
        self.gripper_valid = hand_mask[..., 9]
        self.gripper = torch.where(self.gripper_valid, hands[..., 9], 0.)
        self.camera_rotation = eye.expand(self.length, 2, 3, 3).clone()
        self.camera_position = torch.where(self.pose_valid[..., None], hands[..., :3], 0.)
        self.camera_rotation[self.pose_valid] = rot6d_columns_to_matrix(hands[..., 3:9][self.pose_valid])
        camera_r = self.camera[:, None, :3, :3]
        self.world_position = (camera_r @ self.camera_position[..., None]).squeeze(-1) + self.camera[:, None, :3, 3]
        self.world_quaternion = matrix_to_quaternion(camera_r @ self.camera_rotation)
        if links_valid is None:
            links_valid = torch.ones(max(0, self.length-1), dtype=torch.bool, device=self.device)
        links_valid = torch.as_tensor(links_valid, dtype=torch.bool, device=self.device)
        if links_valid.shape != (self.length-1,):
            raise ValueError('links_valid must have shape [T-1]')
        self.bad_link_prefix = torch.cat((torch.zeros(1, dtype=torch.int64, device=self.device), (~links_valid).to(torch.int64).cumsum(0)))

    def chunks(self, anchors, *, horizon: int = ACTION_HORIZON,
               action_fps: float = ACTION_FPS, segment_ends=None):
        anchors = torch.as_tensor(anchors, dtype=torch.int64, device=self.device)
        if anchors.ndim != 1 or bool(((anchors < 0) | (anchors >= self.length)).any()):
            raise ValueError('anchors must be valid one-dimensional carrier rows')
        if horizon < 1 or not (0 < action_fps < float('inf')):
            raise ValueError('horizon and action_fps must be positive')
        ends = torch.full_like(anchors, self.length) if segment_ends is None else torch.as_tensor(segment_ends, device=self.device, dtype=torch.int64)
        if ends.shape != anchors.shape or bool(((ends <= anchors) | (ends > self.length)).any()):
            raise ValueError('segment ends must be exclusive carrier rows after anchors')
        query = anchors[:, None].to(torch.float64) + torch.arange(1, horizon+1, device=self.device, dtype=torch.float64)[None, :] * (self.source_fps/action_fps)
        # (N,H): near-integer roundoff must not acquire an extra source endpoint.
        rounded = query.round()
        query = torch.where((query-rounded).abs() < 1e-9, rounded, query)
        within = query <= (ends[:, None]-1)
        lo = query.floor().to(torch.int64).clamp(max=self.length-1)
        hi = query.ceil().to(torch.int64).clamp(max=self.length-1)
        alpha = (query-query.floor())[..., None]
        linked = (self.bad_link_prefix[hi]-self.bad_link_prefix[anchors[:, None]]) == 0
        temporal_valid = within & linked
        pose_valid = self.pose_valid[anchors, None] & self.pose_valid[lo] & self.pose_valid[hi] & temporal_valid[..., None]
        world_p = self.world_position[lo]*(1-alpha[..., None]) + self.world_position[hi]*alpha[..., None]
        world_q = slerp(self.world_quaternion[lo], self.world_quaternion[hi], alpha.expand(*lo.shape, 2))
        # (N,1,1,3,3), all future poses expressed in the same anchor camera.
        anchor_from_world_r = torch.linalg.inv(self.camera[anchors, :3, :3])[:, None, None]
        future_p = (anchor_from_world_r @ (world_p-self.camera[anchors, :3, 3][:, None, None])[..., None]).squeeze(-1)
        future_r = anchor_from_world_r @ quaternion_to_matrix(world_q)
        delta_p = future_p - self.camera_position[anchors, None]
        delta_r = future_r @ self.camera_rotation[anchors, None].transpose(-1, -2)
        omega = rotation_log(delta_r)
        gripper = self.gripper[lo]*(1-alpha) + self.gripper[hi]*alpha
        gripper_valid = self.gripper_valid[lo] & self.gripper_valid[hi] & temporal_valid[..., None]
        action = torch.cat((delta_p, omega, gripper[..., None]), -1)  # (N,H,2,7)
        mask = torch.cat((pose_valid[..., None].expand(*pose_valid.shape, 6), gripper_valid[..., None]), -1)
        action = torch.where(mask, action, 0.)
        return action.reshape(len(anchors), horizon, 14).to(torch.float32), mask.reshape(len(anchors), horizon, 14)


def restore_targets(anchor_state, action):
    """Restore targets from saved anchors: state [...,20], action [...,H,14].

    Explicit trailing hand axes [...,2,10] / [...,H,2,7] are also accepted.
    """
    state = torch.as_tensor(anchor_state, dtype=torch.float64)
    action = torch.as_tensor(action, dtype=torch.float64, device=state.device)
    if state.shape[-1] == 20:
        state = state.reshape(*state.shape[:-1], 2, 10)
    if action.shape[-1] == 14:
        action = action.reshape(*action.shape[:-1], 2, 7)
    if state.shape[-2:] != (2, 10) or action.shape[-2:] != (2, 7):
        raise ValueError('target restoration requires two compact hand slots')
    while state.ndim < action.ndim:
        state = state.unsqueeze(-3)
    rotation = rot6d_columns_to_matrix(state[..., 3:9])
    return state[..., :3] + action[..., :3], rotation_exp(action[..., 3:6]) @ rotation, action[..., 6]
