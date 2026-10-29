# modify this according to your actual environment
source /usr/local/Ascend/cann/set_env.sh
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=2
export ASCEND_LAUNCH_BLOCKING=0
export ACLNN_CACHE_LIMIT=100000
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# modify this according to your actual environment
NPUS_PER_NODE=2
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# cd to the repo root regardless of where the script is launched from, so that
# relative paths (trainer script / yaml / logs / plugin imports) resolve consistently
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
echo "Changing working directory to ${REPO_ROOT}"
cd "${REPO_ROOT}"

logfile=$(date +%Y%m%d)_$(date +%H%M%S)
config_path=examples/toy/toy_config.yaml
mkdir -p logs
torchrun $DISTRIBUTED_ARGS fsdp_training/train/trainer.py \
    ${config_path} \
    2>&1 | tee logs/train_${logfile}.log
