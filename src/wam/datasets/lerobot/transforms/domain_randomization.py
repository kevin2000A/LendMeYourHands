"""Clean-to-random domain randomization of video frames, with one set of parameters per clip and camera.

Three tiers are applied in this order: photometric, AdaIN style, Fourier amplitude. There are no geometric
operations and no background replacement, so the actions and the camera geometry of the clip stay valid. The
AdaIN source statistics are taken over the whole clip after the photometric tier, which keeps the look of a
clip steady across its frames.

Frames are float [T, 3, H, W] in [0, 1] at the decoded processor resolution, 240x320 for RoboTwin.
"""
from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F_nn
import torchvision.transforms.functional as F

# Ranges of the clean-to-random recipe. The probability of randomizing a sample at all is not set here: the
# dataset that calls this module draws it, with 0.8 in the released RoboTwin post-training config.
CLEAN_TO_RANDOM = dict(
    photometric=dict(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, gamma=(0.7, 1.4), exposure=(-0.5, 0.5),
                     color_temperature=0.15, gaussian_noise_std=0.03, blur_sigma=(0.0, 1.5), blur_prob=0.3),
    style=dict(p=0.5, target_mean=(0.2, 0.8), target_std=(0.05, 0.4), strength=(0.4, 1.0)),
    fourier=dict(p=0.5, amp_jitter=(0.5, 1.5), envelope_strength=(0.0, 0.6), envelope_grid=8),
)
_EPS = 1e-5


def _u(g: torch.Generator, low: float, high: float) -> float:
    return float(torch.empty(()).uniform_(float(low), float(high), generator=g).item())


def sample_params(g: torch.Generator, tiers: Mapping[str, Any] = CLEAN_TO_RANDOM) -> dict[str, Any]:
    """One clip's parameters for one camera, drawn from g in a fixed order."""
    ph, st, fo = tiers['photometric'], tiers['style'], tiers['fourier']
    p: dict[str, Any] = {}
    colour = []
    if ph['brightness'] > 0:
        colour.append(('brightness', _u(g, max(0.0, 1 - ph['brightness']), 1 + ph['brightness'])))
    if ph['contrast'] > 0:
        colour.append(('contrast', _u(g, max(0.0, 1 - ph['contrast']), 1 + ph['contrast'])))
    if ph['saturation'] > 0:
        colour.append(('saturation', _u(g, max(0.0, 1 - ph['saturation']), 1 + ph['saturation'])))
    if ph['hue'] > 0:
        colour.append(('hue', _u(g, -min(ph['hue'], 0.5), min(ph['hue'], 0.5))))
    p['colour'] = [colour[i] for i in torch.randperm(len(colour), generator=g).tolist()]
    p['gamma'] = _u(g, *ph['gamma']) if ph['gamma'] else None
    p['exposure'] = _u(g, *ph['exposure']) if ph['exposure'] else None
    t = ph['color_temperature']
    p['gains'] = [1 + _u(g, -t, t), 1 + _u(g, -0.5 * t, 0.5 * t), 1 + _u(g, -t, t)] if t > 0 else None
    p['blur'] = None
    if ph['blur_sigma'] and _u(g, 0.0, 1.0) < ph['blur_prob']:
        sigma = _u(g, max(1e-3, ph['blur_sigma'][0]), ph['blur_sigma'][1])
        p['blur'] = sigma if sigma > 1e-2 else None
    p['noise_std'] = float(ph['gaussian_noise_std'])
    p['noise_seed'] = int(torch.randint(0, 2 ** 62, (), generator=g).item())
    p['style'] = None
    if _u(g, 0.0, 1.0) < st['p']:
        p['style'] = dict(tgt_mean=torch.empty(3).uniform_(*st['target_mean'], generator=g),
                          tgt_std=torch.empty(3).uniform_(*st['target_std'], generator=g),
                          strength=_u(g, *st['strength']))
    p['fourier'] = None
    if _u(g, 0.0, 1.0) < fo['p']:
        grid = int(fo['envelope_grid'])
        jitter = torch.empty(1, 1, grid, grid).uniform_(*fo['amp_jitter'], generator=g)
        strength = _u(g, *fo['envelope_strength'])
        envelope = torch.empty(1, 1, grid, grid).uniform_(0.5, 1.5, generator=g)
        p['fourier'] = dict(jitter=jitter, envelope=envelope, strength=strength)
    return p


def _check(frames: torch.Tensor) -> None:
    if frames.ndim != 4 or frames.shape[1] != 3 or not torch.is_floating_point(frames):
        raise ValueError(f'Domain randomization expects float [T, 3, H, W], got {tuple(frames.shape)} {frames.dtype}')


def apply_photometric(frames: torch.Tensor, p: Mapping[str, Any]) -> torch.Tensor:
    """A-tier, per frame (one parameter set and one static noise image for the clip)."""
    _check(frames)
    x = frames
    for name, value in p['colour']:
        x = getattr(F, f'adjust_{name}')(x, value)
    if p['gamma'] is not None:
        x = F.adjust_gamma(x.clamp(0.0, 1.0), gamma=p['gamma'])
    if p['exposure'] is not None:
        x = x * (2.0 ** p['exposure'])
    if p['gains'] is not None:
        x = x * torch.tensor(p['gains'], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    x = x.clamp(0.0, 1.0)
    if p['blur'] is not None:
        k = int(2 * round(3 * p['blur']) + 1)
        x = F.gaussian_blur(x, kernel_size=[k, k], sigma=[p['blur'], p['blur']])
    if p['noise_std'] > 0:
        g = torch.Generator().manual_seed(p['noise_seed'])
        x = x + torch.randn((1,) + tuple(x.shape[1:]), generator=g).to(x.device, x.dtype) * p['noise_std']
    return x.clamp(0.0, 1.0)


def clip_channel_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, 3, H, W] -> per-channel (mean, std) over the whole clip, the AdaIN source statistics."""
    flat = x.permute(1, 0, 2, 3).reshape(3, -1)
    return flat.mean(dim=1), flat.std(dim=1)


def apply_style_fourier(x: torch.Tensor, p: Mapping[str, Any], src_mean: torch.Tensor,
                        src_std: torch.Tensor) -> torch.Tensor:
    """C-tier (AdaIN with clip statistics of the photometric output) then D-tier (Fourier amplitude), per frame."""
    _check(x)
    out_dtype = x.dtype
    if p['style'] is not None:
        st = p['style']
        m = src_mean.to(x.device, x.dtype).view(1, 3, 1, 1)
        sd = src_std.to(x.device, x.dtype).clamp_min(_EPS).view(1, 3, 1, 1)
        tgt_mean = st['tgt_mean'].to(x.device, x.dtype).view(1, 3, 1, 1)
        tgt_std = st['tgt_std'].to(x.device, x.dtype).view(1, 3, 1, 1)
        eff_mean = m + st['strength'] * (tgt_mean - m)
        eff_std = sd + st['strength'] * (tgt_std - sd)
        x = ((x - m) / sd * eff_std + eff_mean).clamp(0.0, 1.0)
    if p['fourier'] is not None:
        f = p['fourier']
        h, w = x.shape[-2:]
        up = lambda grid: F_nn.interpolate(grid.to(x.device), size=(h, w), mode='bilinear', align_corners=False)
        mod = (up(f['jitter']) * (1.0 - f['strength']) + up(f['envelope']) * f['strength']).clamp_min(0.0)
        spectrum = torch.fft.fft2(x.to(torch.float32), dim=(-2, -1))
        x = torch.fft.ifft2(torch.polar(spectrum.abs() * mod, spectrum.angle()), dim=(-2, -1)).real
        x = x.to(out_dtype).clamp(0.0, 1.0)
    return x
