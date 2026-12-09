# Checkpoints

All weights are in the Hugging Face collection
[Lend Me Your Hands](https://huggingface.co/collections/kevin0002/lend-me-your-hands-6b16d5865a972226a80d6a26),
one model per repository.

| File | Repository | Training |
| --- | --- | --- |
| `ego_step090000.pt` | [`LendMeYourHands-pretrain`](https://huggingface.co/kevin0002/LendMeYourHands-pretrain) | egocentric human video, 90,000 steps, with camera conditioning |
| `libero_plus_ego90k_step21700.pt` | [`LendMeYourHands-libero`](https://huggingface.co/kevin0002/LendMeYourHands-libero) | LIBERO, 21,700 steps, global batch 128, main camera masked in 15% of samples |
| `robotwin_ego90k_step21450.pt` | [`LendMeYourHands-robotwin`](https://huggingface.co/kevin0002/LendMeYourHands-robotwin) | RoboTwin 2.0, 21,450 steps, global batch 256 |

The pretraining run uses 64 GPUs and a global batch of 1,024. Both post-trained models start from
`ego_step090000.pt` and use `configs/posttrain/<benchmark>.yaml`. The LIBERO model is evaluated on
LIBERO-Plus and LIBERO-PRO.

Each post-training repository also holds `norm_stats.json`. Training reads it through `WAM_NORM_STATS`,
and inference needs the same file.

## Loading

Set `WAM_MODEL_ROOT` and `WAM_OUTPUT_DIR` and source `scripts/env.sh` first, so the frozen backbones
resolve to your local files.

```python
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch
from wam.training.checkpoint import configure_model_from_weights, load_wam_checkpoint

cfg = OmegaConf.load("configs/posttrain/libero.yaml")
path = "ego_step090000.pt"
configure_model_from_weights(cfg.model, path)
model = instantiate(cfg.model, device="cpu", model_dtype=torch.bfloat16)
payload = load_wam_checkpoint(model, path)
print(payload["step"])
```

The post-training entries load `WAM_INIT_CHECKPOINT` through `scripts/strict_init.py`, which requires every
module to be covered.
The online action policy uses 10 denoising steps by default. Pass `num_inference_steps` to change it.
