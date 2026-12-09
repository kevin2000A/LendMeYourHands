#!/usr/bin/env bash
# Runtime settings shared by pretraining and post-training. The default paths are relative to the checkout.
#
#   WAM_MODEL_ROOT     directory that holds Wan-AI/Wan2.2-TI2V-5B, DiffSynth-Studio/Wan-Series-Converted-Safetensors,
#                      Alibaba-DAMO-Academy/RynnBrain1.1-2B, and
#                      FastWAM/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
#   WAM_OUTPUT_DIR     output directory of the run
#
# Each config under configs/ lists the further variables it reads as ${oc.env:...}.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WAM_MODEL_ROOT="${WAM_MODEL_ROOT:-$REPO/checkpoints}"
export WAM_OUTPUT_DIR="${WAM_OUTPUT_DIR:-$REPO/outputs}"
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_THREADING_LAYER=GNU
export WAM_VIDEO_BACKEND=torchcodec
export WAM_MODEL_IDENTITY_MODE=trusted_wan22_local_filenames
export DIFFSYNTH_MODEL_BASE_PATH="${WAM_MODEL_ROOT}" DIFFSYNTH_SKIP_DOWNLOAD=true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WAM_BENCHMARK_REPLAY_SEED=42
export WAM_FRAME_WARNING_DIR="${WAM_OUTPUT_DIR}/logs/frame_warnings"
export WANDB_MODE="${WANDB_MODE:-offline}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_ENABLE_MONITORING=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600 TORCH_NCCL_DUMP_ON_TIMEOUT=1
unset NCCL_ASYNC_ERROR_HANDLING WAM_TORCHCODEC_DIRECT_BYTES WAM_BENCHMARK_TELEMETRY
