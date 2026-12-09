"""Tiled PRoPE for the Ego view of native WAM (with a static short-cut).

Every Ego video token p of latent frame f carries P_f = lift(K̄) · {}^{C_f}T_{C_0} (4x4, shared by the frame), where
K̄ maps Ego-slot pixels to [-1, 1] and C_0 is the current frame; the translation of {}^{C_f}T_{C_0} is expressed in
units of `translation_scale_m` metres (one scale for all datasets, frames and axes). In every MoT layer, Ego queries attend Ego keys
through G_ij = P̂_i P̂_j⁻¹ with P̂ = I_{D/4} ⊗ P on each head (after RoPE):

    q̃ = P̂ᵀ q,  k̃ = P̂⁻¹ k,  ṽ = P̂⁻¹ v,  out = P̂ · softmax(q̃ k̃ᵀ / √d) ṽ

Latent frames: current -> video frame 0, future k -> video frame 4k (the frame the causal latent is aligned to).
A sample uses PRoPE only when its geometry is calibrated, every latent frame and pose is valid and at least one pose
differs from T_0; every other sample (static camera, robot data, missing calibration) keeps the native attention
bitwise. Tokens outside the Ego slot (the masked lower half of masked384) keep the native attention.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from wam.model.modules.conditioning.camera_ray import CAMERA_KEYS, EgoRayPatchify


def tiled_transform(x: torch.Tensor, matrix: torch.Tensor, *, num_heads: int, transpose: bool = False) -> torch.Tensor:
    """x [B,S,H*D], matrix [B,S,4,4] -> (I_{D/4} ⊗ M) x per head (or ⊗ Mᵀ), computed in float32, returned in x.dtype."""
    batch, seq, width = x.shape
    if width % (4 * num_heads):
        raise ValueError(f"Head width {width // num_heads} is not divisible by 4.")
    groups = x.reshape(batch, seq, -1, 4).float()
    m = matrix.float()
    equation = "bsgk,bska->bsga" if transpose else "bsgk,bsak->bsga"
    return torch.einsum(equation, groups, m).reshape(batch, seq, width).to(x.dtype)


class EgoPRoPE(nn.Module):
    """Parameter-free geometry builder; the attention overlay lives in the MoT."""

    def __init__(self, *, latent_stride: int, patch_hw: tuple[int, int], temporal_factor: int,
                 translation_scale_m: float = 1.0):
        super().__init__()
        self.latent_stride = int(latent_stride)
        self.patch_hw = (int(patch_hw[0]), int(patch_hw[1]))
        self.temporal_factor = int(temporal_factor)
        # Relative translation enters P in units of `translation_scale_m` metres (1.0 = raw metres); rotation untouched.
        self.translation_scale_m = float(translation_scale_m)
        if not self.translation_scale_m > 0:
            raise ValueError(f"translation_scale_m must be > 0, got {translation_scale_m}.")

    has_geometry = staticmethod(EgoRayPatchify.has_geometry)

    @torch.no_grad()
    def build(self, sample, *, latent_hw: tuple[int, int], num_window_latents: int, frame_valid: torch.Tensor):
        """-> None (no active sample) or dict(ego_mask [B,S] bool, projection / projection_inv [B,S,4,4] f32).

        S = F * N video tokens with F = num_window_latents (no memory latents) and N tokens per frame.
        """
        device = frame_valid.device
        batch, frames = (int(v) for v in frame_valid.shape)
        if frames != num_window_latents:
            raise ValueError(f"PRoPE supports models without memory latents; frame_valid {tuple(frame_valid.shape)}, W={num_window_latents}.")
        video = sample["camera_pose_video"].to(device=device, dtype=torch.float64)  # [B,T,4,4]
        valid_video = sample["camera_valid_video"].to(device=device, dtype=torch.bool)  # [B,T]
        expected = 1 + self.temporal_factor * (num_window_latents - 1)
        if video.shape != (batch, expected, 4, 4) or valid_video.shape != (batch, expected):
            raise ValueError(f"camera_pose_video must be [B,{expected},4,4], got {tuple(video.shape)}.")
        index = torch.tensor([0] + [self.temporal_factor * k for k in range(1, num_window_latents)], device=device)
        poses = video[:, index]  # [B,F,4,4] world_from_camera
        pose_valid = valid_video[:, index]  # [B,F]
        reference = video[:, :1]  # [B,1,4,4]
        same = (poses == reference).flatten(-2).all(-1)  # [B,F]
        camera_from_reference = torch.linalg.inv(poses) @ reference
        eye = torch.eye(4, dtype=torch.float64, device=device)
        camera_from_reference = torch.where(same[..., None, None], eye, camera_from_reference)
        if self.translation_scale_m != 1.0:
            camera_from_reference = camera_from_reference.clone()
            camera_from_reference[..., :3, 3] /= self.translation_scale_m

        height, width = (int(v) for v in latent_hw)
        ph, pw = self.patch_hw
        if height % ph or width % pw:
            raise ValueError(f"Latent grid {latent_hw} is not divisible by patch {self.patch_hw}.")
        slot = sample["camera_slot"].to(device=device, dtype=torch.long).reshape(batch, 4)
        if not bool((slot == slot[:1]).all()):
            raise ValueError("Camera slots differ within one batch.")
        top, bottom, left, right = (int(v) for v in slot[0])
        token_h, token_w = self.latent_stride * ph, self.latent_stride * pw
        if top % token_h or bottom % token_h or left % token_w or right % token_w:
            raise ValueError(f"Ego slot {slot[0].tolist()} does not align with the DiT token grid.")
        if not (0 <= top < bottom <= height * self.latent_stride and 0 <= left < right <= width * self.latent_stride):
            raise ValueError(f"Ego slot {slot[0].tolist()} lies outside the canvas.")
        rows = torch.arange(height // ph, device=device)
        cols = torch.arange(width // pw, device=device)
        inside = ((rows[:, None] * token_h >= top) & (rows[:, None] * token_h < bottom)
                  & (cols[None] * token_w >= left) & (cols[None] * token_w < right)).reshape(-1)  # [N]

        K = sample["camera_intrinsics"].to(device=device, dtype=torch.float64)  # [B,3,3] in slot pixels
        norm = torch.zeros(3, 3, dtype=torch.float64, device=device)
        norm[0, 0], norm[1, 1] = 2.0 / (right - left), 2.0 / (bottom - top)
        norm[0, 2] = norm[1, 2] = -1.0
        norm[2, 2] = 1.0
        lifted = torch.zeros(batch, 4, 4, dtype=torch.float64, device=device)
        lifted[:, :3, :3] = norm @ K
        lifted[:, 3, 3] = 1.0
        projection = lifted[:, None] @ camera_from_reference  # [B,F,4,4]
        projection_inv = torch.linalg.inv(projection)

        geometry_valid = sample["camera_geometry_valid"].to(device=device, dtype=torch.bool).reshape(-1)
        active = geometry_valid & pose_valid.all(-1) & frame_valid.all(-1) & ~same.all(-1)  # [B]
        if not bool(active.any()):
            return None
        tokens = inside.numel()
        ego_mask = (active[:, None, None] & inside[None, None, :]).expand(batch, frames, tokens).reshape(batch, -1)
        identity = eye.to(torch.float32).expand(batch, frames * tokens, 4, 4)

        def per_token(matrix):
            matrix = matrix[:, :, None].expand(batch, frames, tokens, 4, 4).reshape(batch, -1, 4, 4).float()
            return torch.where(ego_mask[..., None, None], matrix, identity)

        return dict(ego_mask=ego_mask, projection=per_token(projection), projection_inv=per_token(projection_inv))
