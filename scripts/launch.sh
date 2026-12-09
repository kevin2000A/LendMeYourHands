#!/usr/bin/env bash
# Start one node of a training run. Run it on every node with the same arguments and its own NODE_RANK.
#
#   NODE_RANK=0 MASTER_IP=<ip of node 0> MASTER_PORT=29500 \
#     bash scripts/launch.sh <nodes> <gpus per node> <entry script> <config> [entry arguments]
#
# Settings of the paper, as nodes x GPUs per node with the batch size per GPU of the config:
#   pretrain.py            configs/pretrain/ego.yaml         8 x 8, global batch 1024
#   posttrain_libero.py    configs/posttrain/libero.yaml     2 x 8, global batch 128
#   posttrain_robotwin.py  configs/posttrain/robotwin.yaml   2 x 8, global batch 256
set -Eeuo pipefail
NODES=${1:?nodes}; GPUS=${2:?gpus per node}; ENTRY=${3:?entry script}; CONFIG=${4:?config}; shift 4
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export WAM_OUTPUT_DIR="${WAM_OUTPUT_DIR:-$REPO/outputs/$(basename "$CONFIG" .yaml)}"
source scripts/env.sh
: "${NODE_RANK:?set NODE_RANK}" "${MASTER_IP:?set MASTER_IP}" "${MASTER_PORT:?set MASTER_PORT}"
mkdir -p "$WAM_OUTPUT_DIR"
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE
python -m accelerate.commands.launch --config_file configs/accelerate.yaml \
    --num_machines "$NODES" --num_processes "$((NODES * GPUS))" --machine_rank "$NODE_RANK" \
    --main_process_ip "$MASTER_IP" --main_process_port "$MASTER_PORT" \
    --deepspeed_multinode_launcher standard "$ENTRY" "$CONFIG" "$@"
