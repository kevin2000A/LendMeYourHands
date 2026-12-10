<p align="center">
  <img src="assets/banner.jpg" alt="Lend Me Your Hands: Exploring Egocentric-Only Pretraining of World Action Models" width="100%">
</p>

<!-- Authors and affiliations go here once they are public. -->

<p align="center">
  <a href="https://arxiv.org/pdf/2612.15069"><img src="https://img.shields.io/badge/Paper-PDF-2e6da4?style=flat-square&logo=readthedocs&logoColor=white" alt="Paper"></a>
  <a href="https://arxiv.org/abs/2612.15069"><img src="https://img.shields.io/badge/arXiv-2612.15069-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://kevin2000a.github.io/lend_me_your_hands/"><img src="https://img.shields.io/badge/Project-Page-3f6b2e?style=flat-square&logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/collections/kevin0002/lend-me-your-hands-6b16d5865a972226a80d6a26"><img src="https://img.shields.io/badge/Hugging%20Face-Models-ffc107?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face models"></a>
  <a href="https://huggingface.co/datasets/kevin0002/LendMeYourHands-data"><img src="https://img.shields.io/badge/Hugging%20Face-Data-ffc107?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face data"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  <b>17.5k hours</b> of egocentric human video &nbsp;·&nbsp; <b>0 hours</b> of robot data in pretraining
</p>

This repository holds the training code. The model is a world action model built on Wan2.2-TI2V-5B. A video
expert and an action expert are trained jointly with flow matching, and a frozen understanding expert supplies
language and image context. We pretrain on egocentric human video only and post-train on LIBERO and
RoboTwin 2.0.

```
src/wam/    model, data loading, trainer, inference policy
configs/    pretraining and post-training configs, accelerate and DeepSpeed settings
scripts/    training entries, data preparation, multi-node launcher
docs/       checkpoints.md, data.md, skel.md
assets/     README images
```

## Installation

```bash
pip install -e .
pip install -e '.[kernels]'
```

The second command installs the two kernel packages that the understanding expert loads through the remote code
of RynnBrain. They build CUDA extensions, so they need torch and `nvcc` already present, which is why they are
an extra rather than a plain dependency.

We use Python 3.11, PyTorch 2.10 and CUDA 12.8. Exact versions are pinned in `pyproject.toml`. Run every
command from the repository root. Models go to `checkpoints/`, data to `data/` and outputs to
`outputs/<task>/` by default. Set `WAM_MODEL_ROOT` to keep models elsewhere.

```bash
export WAM_MODEL_ROOT="${WAM_MODEL_ROOT:-$PWD/checkpoints}"
hf download Wan-AI/Wan2.2-TI2V-5B --local-dir "$WAM_MODEL_ROOT/Wan-AI/Wan2.2-TI2V-5B"
converted=DiffSynth-Studio/Wan-Series-Converted-Safetensors
for file in Wan2.2_VAE.safetensors models_t5_umt5-xxl-enc-bf16.safetensors; do
  curl --fail --location --create-dirs --output "$WAM_MODEL_ROOT/$converted/$file" \
    "https://modelscope.cn/models/$converted/resolve/master/$file"
done
hf download Alibaba-DAMO-Academy/RynnBrain1.1-2B --local-dir "$WAM_MODEL_ROOT/Alibaba-DAMO-Academy/RynnBrain1.1-2B"
```

| Path under `WAM_MODEL_ROOT` | Content |
| --- | --- |
| `Wan-AI/Wan2.2-TI2V-5B` | video backbone, VAE, text encoder, tokenizer |
| `DiffSynth-Studio/Wan-Series-Converted-Safetensors` | VAE and text encoder as safetensors |
| `Alibaba-DAMO-Academy/RynnBrain1.1-2B` | understanding expert |
| `FastWAM/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt` | action expert initialization, pretraining only |

Pretraining also needs the last file. Create it from the Wan2.2 weights with the
[FastWAM preparation script](https://github.com/yuantianyuan01/FastWAM/blob/main/scripts/preprocess_action_dit_backbone.py),
run in a FastWAM checkout with `--model-config configs/model/fastwam.yaml --device cuda --dtype bfloat16`
and `--output` set to that path.

## Checkpoints

All weights are in the Hugging Face collection
[Lend Me Your Hands](https://huggingface.co/collections/kevin0002/lend-me-your-hands-6b16d5865a972226a80d6a26).
File names, training details and loading code are in [docs/checkpoints.md](docs/checkpoints.md).

| Repository | Training |
| --- | --- |
| [`LendMeYourHands-pretrain`](https://huggingface.co/kevin0002/LendMeYourHands-pretrain) | egocentric pretraining, 90,000 steps |
| [`LendMeYourHands-libero`](https://huggingface.co/kevin0002/LendMeYourHands-libero) | LIBERO, from the egocentric model |
| [`LendMeYourHands-robotwin`](https://huggingface.co/kevin0002/LendMeYourHands-robotwin) | RoboTwin 2.0, from the egocentric model |

## Post-training

Each benchmark reads its data, text embeddings and statistics from `data/<benchmark>/` by default.
These variables override single locations.

| Variable | Default | Content |
| --- | --- | --- |
| `WAM_INIT_CHECKPOINT` | `$WAM_MODEL_ROOT/ego_step090000.pt` | pretrained weights to start from |
| `WAM_NORM_STATS` | `data/<benchmark>/norm_stats.json` | state and action statistics from the benchmark's HF repository |
| `WAM_TEXT_CACHE` | `data/<benchmark>/text_cache/` | Wan T5 embeddings of the task instructions |
| `WAM_OUTPUT_DIR` | `outputs/<task>/` | logs and checkpoints |

This starts a single-node LIBERO run once the LeRobot data and text embeddings are in `data/libero/`.

```bash
hf download kevin0002/LendMeYourHands-pretrain ego_step090000.pt --local-dir "${WAM_MODEL_ROOT:-checkpoints}"
hf download kevin0002/LendMeYourHands-libero norm_stats.json --local-dir data/libero
NODE_RANK=0 MASTER_IP=127.0.0.1 MASTER_PORT=29500 \
  bash scripts/launch.sh 1 8 scripts/posttrain_libero.py configs/posttrain/libero.yaml
```

For more nodes, set `MASTER_IP` to the first node's address and give each node its own `NODE_RANK`.
Both runs encode video during training, so neither needs a prepared cache of video latents.
The paper used these settings.

| Benchmark | Entry and config | Nodes x GPUs | Global batch | Data root |
| --- | --- | --- | --- | --- |
| LIBERO | `posttrain_libero.py`, `libero.yaml` | 2 x 8 | 128 | `WAM_LIBERO_ROOT` |
| RoboTwin 2.0 | `posttrain_robotwin.py`, `robotwin.yaml` | 2 x 8 | 256 | `WAM_ROBOTWIN_ROOT` |

- **LIBERO.** `WAM_LIBERO_ROOT` holds the four `libero_*_no_noops_lerobot` datasets, 1,712 episodes and
  277,713 frames in the release the paper used. The main camera is masked in 15% of samples, and
  `--main-camera-mask-prob 0` turns this off.
- **RoboTwin 2.0.** `WAM_ROBOTWIN_ROOT` holds the 50 `*-demo_clean-50` datasets with end-effector actions.
  Training randomizes each sample with probability 0.8, so the model is trained on clean demonstrations and
  evaluated in the randomized scenes. `data.train.domain_randomization.p` sets that probability.

The randomization is photometric, with an AdaIN style tier and a Fourier amplitude tier on top, and it changes
no geometry. `src/wam/datasets/lerobot/transforms/domain_randomization.py` holds the ranges.

## Pretraining

Due to dataset licensing terms, our public dataset release ([`kevin0002/LendMeYourHands-data`](https://huggingface.co/datasets/kevin0002/LendMeYourHands-data))
currently includes processed annotations for **OpenAoE** and **Gen-HumanEgo** (without raw videos).
We sincerely thank the **InclusionAI / OpenAoE team** and the **GenRobot / Gen-HumanEgo team** for making their
egocentric datasets openly available under licenses that permit derived annotations. Processed annotations for the
remaining egocentric sources in the mixture are pending upstream license confirmation. See
[docs/data.md](docs/data.md#released-annotations) to download the annotations and materialize training directories
against the official upstream media with `scripts/materialize_annotations.py`.

Build a mixture from one local dataset prepared as in [docs/data.md](docs/data.md#preparing-your-own-data).
Add `--skel-filtered` if it carries [SKEL arm labels](docs/skel.md).

```bash
python scripts/make_local_ego_mixture.py data/my_ego data/ego/mixture.json --validation-episodes 3
```

For the paper's eight-source mixture, arrange the datasets as in [docs/data.md](docs/data.md#paths) and render it.

```bash
python scripts/render_mixture.py configs/pretrain/ego_mixture.json data/ego/mixture.json --data-root data/ego
```

The config reads `data/ego/mixture.json`, or `WAM_EGO_MIXTURE` if set. Run this on each of the 8 nodes, with
`MASTER_IP` set to the first node and `NODE_RANK` counting from 0 to 7 on the others.

```bash
NODE_RANK=0 MASTER_IP=<address of node 0> MASTER_PORT=29500 \
  bash scripts/launch.sh 8 8 scripts/pretrain.py configs/pretrain/ego.yaml
```

The run uses 64 GPUs and a global batch of 1,024. It writes weight files every 10,000 steps, saves the full
training state every 2,000 steps, and stops at 100,000. The released checkpoint is step 90,000. To continue an
interrupted run, set `WAM_RESUME_STATE` to a saved state directory under `WAM_OUTPUT_DIR`, which restores the
weights, the optimizer, the scheduler and the sampler. To train the action expert from scratch instead of the
FastWAM initialization, copy `ego.yaml` and set `model.action_dit_use_interpolated_init` to `false` and
`model.action_dit_pretrained_path` to `null`. The video expert still starts from Wan.

## Citation

```bibtex
@misc{song2026lend,
  title         = {Lend Me Your Hands: Exploring Egocentric-Only Pretraining of World Action Models},
  author        = {Kaiwen Song and Tenghui Wang and Kerui Ren and Yuping He and Jinkai Cui and Haoyu Guo and Chunhua Shen and Tao Lu and Junting Dong and Mulin Yu and Juyong Zhang},
  year          = {2026},
  eprint        = {2612.15069},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.15069}
}
```

## License

MIT. See `LICENSE`.
