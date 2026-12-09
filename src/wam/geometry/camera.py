"""Pure camera-geometry helpers shared by the Petrel dataset and the video expert.

Conventions
-----------
* Poses are ``world_from_camera`` 4x4 transforms in metres with OpenCV RDF axes.
* Intrinsics are pinhole ``K`` matrices expressed in the pixel domain of the
  *canvas slot* that actually holds the resized view, i.e. after the dataset
  resize.  Nothing in this module rescales ``K`` implicitly.
* Camera types are ``"ego"`` (moving head/ego camera with reliable calibration)
  or ``"wrist"``.  Only Ego tokens ever receive explicit geometry.
"""

from __future__ import annotations

from typing import Sequence

import torch

CAMERA_TYPE_IDS: dict[str, int] = {"ego": 0, "wrist": 1}
NO_CAMERA_TYPE = -1
# Per-sample tensors emitted by the dataset and consumed by the video expert.
CAMERA_SAMPLE_TENSOR_KEYS: tuple[str, ...] = (
    "camera_pose_video",
    "camera_valid_video",
    "camera_pose_anchor",
    "camera_valid_anchor",
    "camera_pose_recent",
    "camera_valid_recent",
    "camera_intrinsics",
    "camera_geometry_valid",
)
_GEOMETRY_LAYOUTS = {"single", "single_masked", "vertical", "horizontal"}


def parse_camera_types(value: str | Sequence[str] | None) -> list[str]:
    """Split ``"ego|wrist"`` style metadata into validated type names."""
    if value is None:
        return []
    if isinstance(value, str):
        names = [item.strip() for item in value.split("|") if item.strip()]
    else:
        names = [str(item).strip() for item in value if str(item).strip()]
    for name in names:
        if name not in CAMERA_TYPE_IDS:
            raise ValueError(
                f"Unknown camera type {name!r}; expected one of {sorted(CAMERA_TYPE_IDS)}."
            )
    return names


def canvas_view_regions(
    layout: str,
    num_views: int,
    height: int,
    width: int,
) -> list[tuple[int, int, int, int, int]]:
    """Return ``(view_index, top, bottom, left, right)`` boxes of the canvas.

    ``height``/``width`` may be pixels or token counts; the split rules mirror
    the dataset canvas builders and ``view_conditioning._sample_view_ids``.
    """
    layout = str(layout or "single").strip().lower()
    num_views = int(num_views)
    height, width = int(height), int(width)
    if layout not in _GEOMETRY_LAYOUTS:
        raise ValueError(
            f"Camera geometry does not support canvas layout {layout!r}; "
            f"supported: {sorted(_GEOMETRY_LAYOUTS)}."
        )
    if num_views < 1:
        raise ValueError("Camera geometry requires at least one view.")
    if layout == "single_masked":
        if num_views != 1:
            raise ValueError("single_masked canvases hold exactly one view.")
        return [(0, 0, max(1, height // 2), 0, width)]
    if layout == "single":
        if num_views != 1:
            raise ValueError("single canvases hold exactly one view.")
        return [(0, 0, height, 0, width)]
    if layout == "vertical":
        count = 2 if num_views == 1 else num_views
        base = height // count
        sizes = [base] * count
        sizes[-1] += height - sum(sizes)
        regions = []
        cursor = 0
        for index, size in enumerate(sizes):
            regions.append((min(index, num_views - 1), cursor, cursor + size, 0, width))
            cursor += size
        return regions
    # horizontal
    base = width // num_views
    sizes = [base] * num_views
    sizes[-1] += width - sum(sizes)
    regions = []
    cursor = 0
    for index, size in enumerate(sizes):
        regions.append((index, 0, height, cursor, cursor + size))
        cursor += size
    return regions


def scale_intrinsics(
    K: torch.Tensor,
    *,
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> torch.Tensor:
    """Rescale a pinhole ``K`` from one pixel domain to a resized one."""
    K = torch.as_tensor(K, dtype=torch.float64).reshape(3, 3).clone()
    sy = float(target_hw[0]) / float(source_hw[0])
    sx = float(target_hw[1]) / float(source_hw[1])
    K[0, :] *= sx
    K[1, :] *= sy
    return K


def relative_camera_transform(
    world_from_camera: torch.Tensor,
    world_from_reference: torch.Tensor,
) -> torch.Tensor:
    """Return ``{}^{ref}T_{cam}`` mapping camera coordinates into the reference."""
    world_from_camera = torch.as_tensor(world_from_camera, dtype=torch.float64)
    world_from_reference = torch.as_tensor(world_from_reference, dtype=torch.float64)
    return torch.linalg.inv(world_from_reference) @ world_from_camera


def ray_features(
    K: torch.Tensor,
    reference_from_camera: torch.Tensor,
    pixels_uv: torch.Tensor,
) -> torch.Tensor:
    """Plücker ray ``[o × d, d]`` for slot pixels, expressed in the reference frame.

    ``d = normalize(R K⁻¹ ũ)`` and ``o`` is the camera origin in the reference
    frame.  ``K``: ``[B,3,3]`` slot intrinsics; ``reference_from_camera``:
    ``[B,4,4]``; ``pixels_uv``: ``[N,2]``.  Returns ``[B,N,6]`` in float64.
    """
    K = torch.as_tensor(K, dtype=torch.float64)
    T = torch.as_tensor(reference_from_camera, dtype=torch.float64)
    uv = torch.as_tensor(pixels_uv, dtype=torch.float64, device=K.device)
    homogeneous = torch.cat((uv, torch.ones_like(uv[:, :1])), dim=-1)  # [N,3]
    directions = torch.linalg.solve(K, homogeneous.T.unsqueeze(0).expand(K.shape[0], -1, -1))  # [B,3,N]
    directions = T[:, :3, :3] @ directions
    directions = directions.transpose(1, 2)  # [B,N,3]
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    origins = T[:, None, :3, 3].expand_as(directions)
    return torch.cat((torch.cross(origins, directions, dim=-1), directions), dim=-1)


def token_center_pixels(
    region: tuple[int, int, int, int, int],
    *,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return token indices and slot-relative pixel centers of one token region.

    Returns ``(token_index [N,2] (row, col), pixels_uv [N,2])`` flattened in
    row-major order; pixel centers are relative to the slot's top-left corner.
    """
    _, top, bottom, left, right = region
    rows = torch.arange(top, bottom)
    cols = torch.arange(left, right)
    grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
    token_index = torch.stack((grid_r.reshape(-1), grid_c.reshape(-1)), dim=-1)
    u = (grid_c.reshape(-1).to(torch.float64) - float(left) + 0.5) * float(stride)
    v = (grid_r.reshape(-1).to(torch.float64) - float(top) + 0.5) * float(stride)
    return token_index, torch.stack((u, v), dim=-1)
