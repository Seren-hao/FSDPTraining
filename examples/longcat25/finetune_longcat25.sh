set -eo pipefail

# 根据实际情况修改 ascend-toolkit 路径
source /usr/local/Ascend/cann/set_env.sh
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=2
export ASCEND_LAUNCH_BLOCKING=0
export ACLNN_CACHE_LIMIT=100000
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MM_FSDP_BACKEND=pytorch

NPUS_PER_NODE=${NPUS_PER_NODE:-8}   # A3 系列设置为16，950 系列设置为8
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6000}

DISTRIBUTED_ARGS=(
    --nproc_per_node "$NPUS_PER_NODE"
    --nnodes "$NNODES"
    --node_rank "$NODE_RANK"
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
echo "Changing working directory to ${REPO_ROOT}"
cd "${REPO_ROOT}"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/../FSDPTurbo${PYTHONPATH:+:$PYTHONPATH}"

logfile="$(date +%Y%m%d_%H%M%S)_node${NODE_RANK}"
config_path=examples/longcat25/longcat25_config.yaml
mkdir -p logs
torchrun "${DISTRIBUTED_ARGS[@]}" fsdp_training/train/trainer.py \
    ${config_path} \
    2>&1 | tee "logs/train_${logfile}.log"
