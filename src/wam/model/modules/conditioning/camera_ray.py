"""Ego camera motion as a zero-on-static, CameraCtrl-II-style Plücker patchify added to video tokens.

Camera-ray conditioning for an Ego view that occupies only a
slot of the canvas (masked384: the top 192x256 half of 384x256). For every latent frame j ([anchor, recent,]
current, future_1..; the two memory frames only when the model uses them) and DiT token p whose latent
pixels lie inside the Ego slot:

    h_{j,p} += m_j * W (rho_{j,p} - rho0_p)

* Poses are taken relative to the current frame C_0: [R_f | t_f] = T_0^{-1} T_f (metric translation);
  a pose bitwise equal to T_0 is snapped to the exact identity.
* Per latent pixel q (stride = VAE factor), r_{f,q} = [t_f x d ; d] with d = normalize(R_f K^{-1} [u_q, 1]),
  (u, v) in slot pixels; K is the intrinsics rescaled to the slot.
* Each latent frame folds the 4 video frames its causal-VAE latent covers: current -> (0,0,0,0),
  future k -> (4k-3..4k); single-frame anchor / recent latents repeat their frame 4 times.
* rho_{j,p} concatenates 4 frames x (patch_h x patch_w) latent pixels x 6 = 96 values per token;
  rho0_p is the same computation with the identity pose. W (no bias) is zero-initialized.
* m_j = calibrated sample and every pose in the group and the current pose valid and frame not padded.
  Tokens outside the Ego slot (the masked half) receive nothing.

A static camera gives exactly zero; samples without camera keys (robot data, inference) skip the module.
"""

from __future__ import annotations

import torch
import torch.nn as nn

CAMERA_KEYS = (
    "camera_pose_video", "camera_valid_video", "camera_pose_anchor", "camera_valid_anchor",
    "camera_pose_recent", "camera_valid_recent", "camera_intrinsics", "camera_geometry_valid",
    "camera_slot",
)
RAY_DIM = 6


class EgoRayPatchify(nn.Module):
    def __init__(self, hidden_dim: int, *, latent_stride: int, patch_hw: tuple[int, int], temporal_factor: int):
        super().__init__()
        self.latent_stride = int(latent_stride)
        self.patch_hw = (int(patch_hw[0]), int(patch_hw[1]))
        self.temporal_factor = int(temporal_factor)
        self.in_dim = self.temporal_factor * self.patch_hw[0] * self.patch_hw[1] * RAY_DIM
        self.proj = nn.Linear(self.in_dim, int(hidden_dim), bias=False)
        nn.init.zeros_(self.proj.weight)

    @staticmethod
    def has_geometry(sample) -> bool:
        present = [key in sample for key in CAMERA_KEYS]
        if any(present) and not all(present):
            raise KeyError(f"Partial camera geometry in batch: missing {[k for k, p in zip(CAMERA_KEYS, present) if not p]}")
        return all(present)

    def _group_poses(self, sample, num_window_latents: int, device, with_memory: bool):
        """-> poses [B,F,4,4,4] world_from_camera, valid [B,F,4], reference T_0 [B,4,4], current valid [B].

        F = 2 + W with [anchor, recent] memory latents, else F = W (current + future latents only).
        """
        factor = self.temporal_factor
        video = sample["camera_pose_video"].to(device=device, dtype=torch.float64)  # [B,T,4,4]
        valid_video = sample["camera_valid_video"].to(device=device, dtype=torch.bool)  # [B,T]
        expected_frames = 1 + factor * (num_window_latents - 1)
        if video.ndim != 4 or video.shape[1] != expected_frames or valid_video.shape != video.shape[:2]:
            raise ValueError(f"camera_pose_video must be [B,{expected_frames},4,4], got {tuple(video.shape)}.")
        groups = [[0] * factor] + [list(range(factor * k - factor + 1, factor * k + 1))
                                   for k in range(1, num_window_latents)]
        index = torch.tensor(groups, device=device)  # [W,4]
        window = video[:, index]  # [B,W,4,4,4]
        window_valid = valid_video[:, index]  # [B,W,4]
        memory, memory_valid = [], []
        for name in (("anchor", "recent") if with_memory else ()):
            pose = sample[f"camera_pose_{name}"].to(device=device, dtype=torch.float64)  # [B,4,4]
            valid = sample[f"camera_valid_{name}"].to(device=device, dtype=torch.bool).reshape(-1)  # [B]
            memory.append(pose[:, None, None].expand(-1, 1, factor, 4, 4))
            memory_valid.append(valid[:, None, None].expand(-1, 1, factor))
        poses = torch.cat((*memory, window), dim=1)  # [B,F=2+W,4,4,4]
        valid = torch.cat((*memory_valid, window_valid), dim=1)  # [B,F,4]
        return poses, valid, video[:, 0], valid_video[:, 0]

    def _rays(self, rotation, translation, directions):
        """rotation [B,F,S,3,3], translation [B,F,S,3], directions [B,Q,3] -> Plücker [B,F,S,Q,6]."""
        d = torch.einsum("bfsij,bqj->bfsqi", rotation, directions)
        d = d / d.norm(dim=-1, keepdim=True)
        moment = torch.cross(translation[:, :, :, None, :].expand_as(d), d, dim=-1)
        return torch.cat((moment, d), dim=-1)

    @torch.no_grad()
    def build_delta(self, sample, *, latent_hw: tuple[int, int], num_window_latents: int, frame_valid: torch.Tensor):
        """-> delta [B,F,N,in_dim] float32 (zero for static poses and outside the slot), token-frame mask [B,F]."""
        device = frame_valid.device
        if frame_valid.ndim != 2 or int(frame_valid.shape[1]) not in (num_window_latents, num_window_latents + 2):
            raise ValueError(f"frame_valid must be [B,W] or [B,2+W] with W={num_window_latents}, got {tuple(frame_valid.shape)}.")
        with_memory = int(frame_valid.shape[1]) == num_window_latents + 2
        poses, valid, reference, current_valid = self._group_poses(sample, num_window_latents, device, with_memory)
        batch, frames = poses.shape[:2]
        if frame_valid.shape != (batch, frames):
            raise ValueError(f"frame_valid must be [B,{frames}], got {tuple(frame_valid.shape)}.")
        same = (poses == reference[:, None, None]).flatten(-2).all(-1)  # [B,F,4]
        relative = torch.linalg.inv(reference)[:, None, None] @ poses
        eye = torch.eye(4, dtype=poses.dtype, device=device)
        relative = torch.where(same[..., None, None], eye, relative)
        height, width = (int(v) for v in latent_hw)
        ph, pw = self.patch_hw
        if height % ph or width % pw:
            raise ValueError(f"Latent grid {latent_hw} is not divisible by patch {self.patch_hw}.")
        # Ego slot [top, bottom, left, right] in canvas pixels; identical across the batch (one canvas layout).
        slot = sample["camera_slot"].to(device=device, dtype=torch.long).reshape(batch, 4)
        if not bool((slot == slot[:1]).all()):
            raise ValueError("Camera slots differ within one batch.")
        top, bottom, left, right = (int(v) for v in slot[0])
        token_px = self.latent_stride * ph
        if top % token_px or bottom % token_px or left % (self.latent_stride * pw) or right % (self.latent_stride * pw):
            raise ValueError(f"Ego slot {slot[0].tolist()} does not align with the DiT token grid.")
        if not (0 <= top < bottom <= height * self.latent_stride and 0 <= left < right <= width * self.latent_stride):
            raise ValueError(f"Ego slot {slot[0].tolist()} lies outside the canvas.")
        # Latent-pixel centers in slot pixels, row-major over the full [Hl, Wl] grid.
        rows = (torch.arange(height, device=device, dtype=torch.float64) + 0.5) * self.latent_stride - top
        cols = (torch.arange(width, device=device, dtype=torch.float64) + 0.5) * self.latent_stride - left
        v, u = torch.meshgrid(rows, cols, indexing="ij")
        inside = ((v >= 0) & (v < bottom - top) & (u >= 0) & (u < right - left)).reshape(-1)  # [Q]
        pixels = torch.stack((u.reshape(-1), v.reshape(-1), torch.ones(height * width, dtype=torch.float64, device=device)), -1)
        K = sample["camera_intrinsics"].to(device=device, dtype=torch.float64)  # [B,3,3] in slot pixels
        directions = torch.linalg.solve(K, pixels.T[None].expand(batch, -1, -1)).transpose(1, 2)  # [B,Q,3]
        rays = self._rays(relative[..., :3, :3], relative[..., :3, 3], directions)  # [B,F,4,Q,6]
        eye3 = eye[:3, :3].expand(batch, 1, 1, 3, 3)
        reference_rays = self._rays(eye3, torch.zeros((batch, 1, 1, 3), dtype=poses.dtype, device=device), directions)
        # Exactly zero wherever the pose equals T_0, and for every latent pixel outside the Ego slot.
        keep = (~same)[..., None, None] & inside[None, None, None, :, None]
        delta = torch.where(keep, rays - reference_rays, torch.zeros_like(rays))  # [B,F,4,Q,6]
        delta = delta.reshape(batch, frames, self.temporal_factor, height // ph, ph, width // pw, pw, RAY_DIM)
        # -> [B,F,(Hp Wp), (S ph pw 6)] to match Wan's (f h w) token order.
        delta = delta.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(batch, frames, (height // ph) * (width // pw), self.in_dim)
        geometry_valid = sample["camera_geometry_valid"].to(device=device, dtype=torch.bool).reshape(-1)
        mask = valid.all(-1) & frame_valid & (geometry_valid & current_valid)[:, None]  # [B,F]
        return delta.to(torch.float32), mask

    def forward(self, tokens: torch.Tensor, delta: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """tokens [B,F*N,D] (real video frames only); delta [B,F,N,in_dim]; mask [B,F] -> tokens + m * W delta."""
        batch, frames, per_frame, _ = delta.shape
        if tokens.shape[:2] != (batch, frames * per_frame):
            raise ValueError(f"Video tokens {tuple(tokens.shape)} do not match camera grid {(batch, frames, per_frame)}.")
        delta = torch.where(mask[:, :, None, None], delta, torch.zeros_like(delta))
        added = self.proj(delta.reshape(batch, frames * per_frame, self.in_dim).to(self.proj.weight.dtype))
        return tokens + added.to(tokens.dtype)


class EgoRayCenterMLP(EgoRayPatchify):
    """First-round (09-25) style ray injection on the E1 geometry: one ray per DiT token, nonlinear encoder.

        h_{j,p} += m_j * W_cam [F(r_{j,p}) - F(r0_p)]

    r_{j,p} concatenates, for the 4 video frames folded into latent j, the Plücker ray through the centre pixel
    of token p (relative to C_0, slot pixels): 4 x 6 = 24 values. r0_p is the same with the identity pose.
    F: Linear(24, 128) -> GELU -> Linear(128, 128) (normal(0.02) weights, zero bias); W_cam: bias-free, zero-init.
    A frame whose pose equals T_0 contributes exactly r0, so a static camera gives exactly zero; tokens outside
    the Ego slot receive nothing.
    """

    def __init__(self, hidden_dim: int, *, latent_stride: int, patch_hw: tuple[int, int], temporal_factor: int,
                 ray_hidden_dim: int = 128):
        nn.Module.__init__(self)
        self.latent_stride = int(latent_stride)
        self.patch_hw = (int(patch_hw[0]), int(patch_hw[1]))
        self.temporal_factor = int(temporal_factor)
        self.in_dim = self.temporal_factor * RAY_DIM
        self.ray_hidden_dim = int(ray_hidden_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.in_dim, self.ray_hidden_dim), nn.GELU(), nn.Linear(self.ray_hidden_dim, self.ray_hidden_dim),
        )
        for module in self.encoder:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
        self.proj = nn.Linear(self.ray_hidden_dim, int(hidden_dim), bias=False)
        nn.init.zeros_(self.proj.weight)

    @torch.no_grad()
    def build_delta(self, sample, *, latent_hw: tuple[int, int], num_window_latents: int, frame_valid: torch.Tensor):
        """-> ((rays [B,F,N,24], reference [B,1,N,24]) float32, zero outside the slot), token-frame mask [B,F]."""
        device = frame_valid.device
        if frame_valid.ndim != 2 or int(frame_valid.shape[1]) not in (num_window_latents, num_window_latents + 2):
            raise ValueError(f"frame_valid must be [B,W] or [B,2+W] with W={num_window_latents}, got {tuple(frame_valid.shape)}.")
        with_memory = int(frame_valid.shape[1]) == num_window_latents + 2
        poses, valid, reference, current_valid = self._group_poses(sample, num_window_latents, device, with_memory)
        batch, frames = poses.shape[:2]
        if frame_valid.shape != (batch, frames):
            raise ValueError(f"frame_valid must be [B,{frames}], got {tuple(frame_valid.shape)}.")
        same = (poses == reference[:, None, None]).flatten(-2).all(-1)  # [B,F,4]
        relative = torch.linalg.inv(reference)[:, None, None] @ poses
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
        # Token-centre pixels in slot pixels, row-major over the [Hp, Wp] token grid.
        rows = (torch.arange(height // ph, device=device, dtype=torch.float64) + 0.5) * token_h - top
        cols = (torch.arange(width // pw, device=device, dtype=torch.float64) + 0.5) * token_w - left
        v, u = torch.meshgrid(rows, cols, indexing="ij")
        inside = ((v >= 0) & (v < bottom - top) & (u >= 0) & (u < right - left)).reshape(-1)  # [N]
        pixels = torch.stack((u.reshape(-1), v.reshape(-1), torch.ones_like(u.reshape(-1))), -1)  # [N,3]
        K = sample["camera_intrinsics"].to(device=device, dtype=torch.float64)  # [B,3,3] in slot pixels
        directions = torch.linalg.solve(K, pixels.T[None].expand(batch, -1, -1)).transpose(1, 2)  # [B,N,3]
        rays = self._rays(relative[..., :3, :3], relative[..., :3, 3], directions)  # [B,F,4,N,6]
        eye3 = torch.eye(3, dtype=poses.dtype, device=device).expand(batch, 1, 1, 3, 3)
        reference_rays = self._rays(eye3, torch.zeros((batch, 1, 1, 3), dtype=poses.dtype, device=device), directions)
        # A pose equal to T_0 contributes exactly the reference ray; outside the slot both inputs are zero.
        rays = torch.where(same[..., None, None], reference_rays, rays)
        rays = torch.where(inside[None, None, None, :, None], rays, torch.zeros_like(rays))
        reference_rays = torch.where(inside[None, None, None, :, None], reference_rays, torch.zeros_like(reference_rays))
        # [B,F,S,N,6] -> [B,F,N,(S 6)]
        rays = rays.permute(0, 1, 3, 2, 4).reshape(batch, frames, -1, self.in_dim)
        reference_rays = reference_rays.expand(-1, -1, self.temporal_factor, -1, -1)
        reference_rays = reference_rays.permute(0, 1, 3, 2, 4).reshape(batch, 1, -1, self.in_dim)
        geometry_valid = sample["camera_geometry_valid"].to(device=device, dtype=torch.bool).reshape(-1)
        mask = valid.all(-1) & frame_valid & (geometry_valid & current_valid)[:, None]  # [B,F]
        return (rays.to(torch.float32), reference_rays.to(torch.float32)), mask

    def forward(self, tokens: torch.Tensor, delta, mask: torch.Tensor) -> torch.Tensor:
        """tokens [B,F*N,D]; delta = (rays [B,F,N,24], reference [B,1,N,24]); mask [B,F] -> tokens + m W_cam[F(r)-F(r0)]."""
        rays, reference = delta
        batch, frames, per_frame, _ = rays.shape
        if tokens.shape[:2] != (batch, frames * per_frame):
            raise ValueError(f"Video tokens {tuple(tokens.shape)} do not match camera grid {(batch, frames, per_frame)}.")
        dtype = self.proj.weight.dtype
        feature = self.encoder(rays.to(dtype)) - self.encoder(reference.to(dtype))  # [B,F,N,H]
        feature = torch.where(mask[:, :, None, None], feature, torch.zeros_like(feature))
        added = self.proj(feature.reshape(batch, frames * per_frame, self.ray_hidden_dim))
        return tokens + added.to(tokens.dtype)
