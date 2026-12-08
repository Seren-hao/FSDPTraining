#!/usr/bin/env bash
source /usr/local/Ascend/cann/set_env.sh || exit $?
export HCCL_NPU_SOCKET_PORT_RANGE="auto"
export ASCEND_LAUNCH_BLOCKING=0
export ACLNN_CACHE_LIMIT=100000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6000}
NNODES=1
NODE_RANK=0

if [ "$NPUS_PER_NODE" -ne 8 ]; then
    echo "deepseekv4_32E_4k_bf16_config.yaml requires 8 processes on a single node." >&2
    exit 1
fi

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
echo "Changing working directory to ${REPO_ROOT}"
cd "${REPO_ROOT}"


logfile=$(date +%Y%m%d)_$(date +%H%M%S)
config_path=${CONFIG_PATH:-tests/poc/deepseek_v4/deepseekv4_32E_4k_bf16_config.yaml}
mkdir -p logs
torchrun $DISTRIBUTED_ARGS fsdp_training/train/trainer.py \
    "${config_path}" \
    2>&1 | tee logs/train_dsv4_${logfile}.log
exit "${PIPESTATUS[0]}"
