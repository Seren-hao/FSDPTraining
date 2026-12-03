#!/bin/bash
# ============================================================
# DeepSeek-V4.1-Flash Distributed Training Launch Script
# ============================================================

set -euo pipefail

export HCCL_NPU_SOCKET_PORT_RANGE="auto"
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# ==============================================================================
# 1. Device detection and environment initialization
# ==============================================================================

DEVICE_NAME=A5 #$(detect_device_name)
echo "[INFO] Detected device type: $DEVICE_NAME"

export CPU_AFFINITY_CONF=1,npu0:144-155,npu1:156-167,npu2:48-59,npu3:60-71,npu4:72-83,npu5:84-95,npu6:168-179,npu7:180-191

if [ $# -ne 1 ]; then
    echo "用法: $0 '<IP列表>'"
    echo "示例: $0 '177.5.22.1 177.5.23.1'"
    exit 1
fi

read -r -a IPs <<< "$1"
LOCAL_INTERFACES=$(ifconfig | awk '
    /^[^[:space:]]/ {interface = $1; sub(/:$/, "", interface)}
    $1 == "inet" {print $2, interface}
')

NPUS_PER_NODE=8
MASTER_PORT=6300
NODE_RANK=""

SCRIPT_NAME=$(basename "$0")

if [[ "$SCRIPT_NAME" =~ ([0-9]+)p ]]; then
    WORLD_SIZE_KEY="${BASH_REMATCH[1]}"
else
    WORLD_SIZE_KEY=""
fi

echo "脚本名: $SCRIPT_NAME"
echo "WORLD_SIZE_KEY: $WORLD_SIZE_KEY"
if [[ "$DEVICE_NAME" == "A3" ]]; then
    if [[ "$WORLD_SIZE_KEY" == "8" ]]; then
        NPUS_PER_NODE=8
    else
        NPUS_PER_NODE=16
    fi
fi

# Match the node rank and communication interface using the same local IP.
for i in "${!IPs[@]}"; do
    SOCKET=$(awk -v ip="${IPs[$i]}" '$1 == ip {print $2; exit}' <<< "$LOCAL_INTERFACES")
    if [[ -n "$SOCKET" ]]; then
        LOCAL_HOST=${IPs[$i]}
        NODE_RANK=$i
        break
    fi
done

if [[ -z "$NODE_RANK" ]]; then
    echo "[Error] No local IP matches the supplied IP list: $1" >&2
    exit 1
fi
echo "本机匹配的IP: $LOCAL_HOST; Node Rank: $NODE_RANK"
export HCCL_SOCKET_IFNAME="$SOCKET"
export GLOO_SOCKET_IFNAME="$SOCKET"
MASTER_ADDR=${IPs[0]}
NNODES=${#IPs[@]}
time=$(date +%m%d_%H%M)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO_ROOT"


# --- Cluster Configuration ---
NNODES=${NNODES:-1}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29500}

# --- Training Arguments ---
CONFIG_FILE=${CONFIG_FILE:-"tests/poc/deepseek_v41/config_4k_16p_A5_fp8.yaml"}

echo "============================================================"
echo "DeepSeek-V4.1-Flash Multimodal Training"
echo "  SOCKET: $SOCKET"
echo "  NNODES: $NNODES"
echo "  NPUS_PER_NODE: $NPUS_PER_NODE"
echo "  MASTER_ADDR: $MASTER_ADDR"
echo "  MASTER_PORT: $MASTER_PORT"
echo "  NODE RANK: $NODE_RANK"
echo "  CONFIG: $CONFIG_FILE"
echo "============================================================"

torchrun \
    --nnodes=$NNODES \
    --nproc_per_node=$NPUS_PER_NODE \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    --node_rank=$NODE_RANK \
    fsdp_training/train/trainer.py \
    "$CONFIG_FILE" 2>&1| tee dsv41_16p_$NODE_RANK.log
