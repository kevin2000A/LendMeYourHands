"""Post-training on LIBERO from a pretrained checkpoint.

Usage, once per process under `accelerate launch`:
    python scripts/posttrain_libero.py configs/posttrain/libero.yaml [--main-camera-mask-prob 0.15]

The checkpoint named by `resume` in the config is loaded strictly and weights only, and video latents are
encoded during training. During training, each sample has its main camera masked with the given probability.
The top half of the vertical canvas then leaves attention and the video loss, and the main-camera image of the
understanding expert is set to zero. Validation and evaluation see the unmasked inputs. A probability of 0
disables the masking.
"""
import argparse
import json
import os
from pathlib import Path
import sys

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strict_init  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config")
parser.add_argument("--main-camera-mask-prob", type=float, default=0.15)
parser.add_argument("--pretrain-step", type=int, default=None, help="Step the initial checkpoint must carry.")
args = parser.parse_args()
strict_init.install(expected_step=args.pretrain_step, full_coverage=True)

import torch  # noqa: E402
import wam.training.losses as losses  # noqa: E402

MASK_P = float(args.main_camera_mask_prob)
assert 0.0 <= MASK_P < 1.0, MASK_P
build_unmasked = losses.build_wam_inputs
mask_count = {"samples": 0, "masked": 0, "calls": 0}


def build_main_masked(model, sample, *a, **k):
    inputs = build_unmasked(model, sample, *a, **k)
    if not model.mot.training:  # the trainer puts only the trainable modules in train mode, evaluation sets eval mode
        return inputs
    assert inputs.get("video_spatial_valid_mask") is None, "unexpected existing spatial mask"
    assert inputs.get("vlm_context_cache") is None, "a cache of understanding features would bypass the image mask"
    names = inputs.get("video_canvas_view_names")
    if names is not None:  # one 'top|bottom' string per sample
        assert all(str(n).split("|") == ["image", "wrist_image"] for n in names), names
    lat = inputs["input_latents"]  # [B, C, T, h, w], rows below h / 2 show the main camera and the rest the wrist
    batch, h, w = int(lat.shape[0]), int(lat.shape[-2]), int(lat.shape[-1])
    assert h % 4 == 0, h  # the half height has to align with the 2x2 patches
    drop = torch.rand(batch, device=lat.device) < MASK_P
    mask_count["calls"] += 1
    mask_count["samples"] += batch
    mask_count["masked"] += int(drop.sum())
    if mask_count["calls"] % 500 == 0 and os.environ.get("RANK", "0") == "0":
        print("MAIN_CAMERA_MASK", json.dumps(mask_count), flush=True)
    if not bool(drop.any()):
        return inputs
    valid = torch.ones((batch, h, w), dtype=torch.bool, device=lat.device)  # [B, h, w] at latent resolution
    valid[drop, : h // 2] = False
    inputs["video_spatial_valid_mask"] = valid
    imgs = inputs.get("vlm_current_images")
    assert imgs is not None, "current images of the understanding expert are missing"
    if isinstance(imgs, torch.Tensor):  # [B, V, C, H, W]
        assert imgs.ndim == 5 and imgs.shape[1] == 2, imgs.shape
        imgs = imgs.clone()
        imgs[drop, 0] = 0
    else:  # sequence of [V, C, H, W]
        imgs = list(imgs)
        for b in torch.nonzero(drop).flatten().tolist():
            assert imgs[b].ndim == 4 and imgs[b].shape[0] == 2, imgs[b].shape
            imgs[b] = imgs[b].clone()
            imgs[b][0] = 0
    inputs["vlm_current_images"] = imgs
    return inputs


if MASK_P > 0:
    losses.build_wam_inputs = build_main_masked
from wam.runtime import run_training  # noqa: E402

cfg = OmegaConf.load(args.config)
world = int(os.environ["WORLD_SIZE"])
print(f"GLOBAL_BATCH {cfg.batch_size * cfg.gradient_accumulation_steps * world} (paper setting 128)", flush=True)
assert cfg.video_latent_cache == "off" and "video_latent_cache" not in cfg.data
assert cfg.model.mot_attention_backend == "flex" and cfg.model.skip_dit_load_from_pretrain
run_training(cfg)
