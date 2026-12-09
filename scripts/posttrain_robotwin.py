"""Post-training on RoboTwin 2.0 from a pretrained checkpoint, with end-effector actions.

Usage, once per process under `accelerate launch`:
    python scripts/posttrain_robotwin.py configs/posttrain/robotwin.yaml

Training reads the clean demonstrations of the 50 tasks and randomizes each sample with the probability set by
`data.train.domain_randomization.p`, 0.8 in the released config. Video latents are encoded during training, and
the checkpoint named by `resume` is loaded strictly and weights only.
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strict_init  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config")
parser.add_argument("--pretrain-step", type=int, default=None, help="Step the initial checkpoint must carry.")
args = parser.parse_args()
strict_init.install(expected_step=args.pretrain_step, full_coverage=True)

from omegaconf import OmegaConf  # noqa: E402
import wam.runtime as runtime  # noqa: E402

cfg = OmegaConf.load(args.config)
world = int(os.environ["WORLD_SIZE"])
print(f"GLOBAL_BATCH {cfg.batch_size * cfg.gradient_accumulation_steps * world} (paper setting 256)", flush=True)
assert cfg.video_latent_cache == "off" and "video_latent_cache" not in cfg.data
assert cfg.model.mot_attention_backend == "flex" and cfg.model.skip_dit_load_from_pretrain
assert cfg.model.action_dit_pretrained_path is None and not cfg.model.action_dit_use_interpolated_init
runtime.run_training(cfg)
