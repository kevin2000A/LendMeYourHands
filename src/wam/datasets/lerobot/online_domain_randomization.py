"""Clean-to-random domain randomization drawn per training sample, on top of a RobotVideoDataset.

With probability `p` a training sample is randomized. Each camera then draws its own parameters
(`domain_randomization.sample_params`, tiers: photometric always, AdaIN style 50%, Fourier amplitude 50%, no
geometric operations) and the same parameters are applied to

  - that camera's whole loaded window in `pixel_values`, the anchor, recent and current frames, float [0, 1] at
    the processor resolution, with the AdaIN source statistics taken over the window after the photometric tier,
  - that camera's current frame in `vlm_current_images`, uint8 at the raw resolution, with the statistics of the
    window, so the understanding expert sees the same look as the video expert.

Actions, states and text are left as they are, and validation samples are never randomized. A cache of video
latents cannot be used with this dataset, because the frames differ on every draw.
"""
from __future__ import annotations

from typing import Any

import torch

from wam.datasets.lerobot.transforms.domain_randomization import (
    CLEAN_TO_RANDOM, apply_photometric, apply_style_fourier, clip_channel_stats, sample_params)


class OnlineDomainRandomization:
    """Mixin for a RobotVideoDataset subclass. Takes `domain_randomization={'p': float}` as a keyword."""

    def __init__(self, *args: Any, domain_randomization: dict, **kwargs: Any) -> None:
        if set(domain_randomization) != {'p'} or not 0.0 < float(domain_randomization['p']) <= 1.0:
            raise ValueError(f'domain_randomization must be {{p: (0, 1]}}, got {dict(domain_randomization)}')
        self.dr_p = float(domain_randomization['p'])
        super().__init__(*args, **kwargs)
        self.dr_counts = [0, 0]  # [randomized, clean] samples drawn by this worker
        get = self.lerobot_dataset.get_item_with_offset_factory

        def randomized_get(*a: Any, **k: Any) -> dict[str, Any]:
            return self._randomize(get(*a, **k))

        self.lerobot_dataset.get_item_with_offset_factory = randomized_get

    def _randomize(self, sample: dict[str, Any]) -> dict[str, Any]:
        if not self.is_training_set or float(torch.rand(()).item()) >= self.dr_p:
            self.dr_counts[1] += 1
            return sample
        self.dr_counts[0] += 1
        video = sample.get('pixel_values')       # [N_cam, T, 3, H, W] float in [0, 1], or None (VLM-only read)
        vlm = sample.get('vlm_current_images')   # [N_cam, 3, H_raw, W_raw] uint8, or None
        if video is None and vlm is None:
            raise ValueError('A randomized sample carries neither pixel_values nor vlm_current_images')
        cams = video.shape[0] if video is not None else vlm.shape[0]
        if video is not None and (video.ndim != 5 or not torch.is_floating_point(video)):
            raise ValueError(f'pixel_values must be float [N,T,3,H,W], got {tuple(video.shape)} {video.dtype}')
        if vlm is not None and (vlm.ndim != 4 or vlm.dtype != torch.uint8 or vlm.shape[0] != cams):
            raise ValueError(f'vlm_current_images must be uint8 [N,3,H,W] with {cams} cameras, '
                             f'got {tuple(vlm.shape)} {vlm.dtype}')
        g = torch.Generator().manual_seed(int(torch.randint(0, 2 ** 62, ()).item()))
        out_video = [] if video is not None else None
        out_vlm = [] if vlm is not None else None
        for c in range(cams):
            p = sample_params(g, CLEAN_TO_RANDOM)
            stats = (None, None)
            if video is not None:
                photo = apply_photometric(video[c], p)                     # [T, 3, H, W]
                if p['style'] is not None:
                    stats = clip_channel_stats(photo)
                out_video.append(apply_style_fourier(photo, p, *stats))
            if vlm is not None:
                frame = vlm[c:c + 1].float().div(255.0)                    # [1, 3, H, W]
                photo = apply_photometric(frame, p)
                if p['style'] is not None and stats[0] is None:
                    stats = clip_channel_stats(photo)                      # VLM-only read: stats of this frame
                frame = apply_style_fourier(photo, p, *stats)
                out_vlm.append(frame.mul(255.0).round().clamp(0, 255).to(torch.uint8))
        if video is not None:
            sample['pixel_values'] = torch.stack(out_video)
        if vlm is not None:
            sample['vlm_current_images'] = torch.cat(out_vlm)
        return sample
