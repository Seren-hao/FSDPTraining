#!/usr/bin/env bash
set -eo pipefail

source /usr/local/Ascend/cann/set_env.sh
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=2
export ASCEND_LAUNCH_BLOCKING=0
export ACLNN_CACHE_LIMIT=100000
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6000}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
FSDP_TURBO_ROOT=${FSDP_TURBO_ROOT:-$(cd -- "${REPO_ROOT}/../FSDPTurbo" 2>/dev/null && pwd || true)}
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${FSDP_TURBO_ROOT}:${PYTHONPATH:-}"

logfile=$(date +%Y%m%d)_$(date +%H%M%S)
config_path=${CONFIG_PATH:-examples/flux3_image_klein/flux3_image_klein_config.yaml}
mkdir -p logs
torchrun $DISTRIBUTED_ARGS fsdp_training/train/trainer.py \
    "${config_path}" \
    2>&1 | tee "logs/train_flux3_image_klein_${logfile}.log"
