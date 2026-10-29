# 根据实际情况修改 ascend-toolkit 路径
source /usr/local/Ascend/cann/set_env.sh
export HCCL_NPU_SOCKET_PORT_RANGE="auto"
export ASCEND_LAUNCH_BLOCKING=1
export ACLNN_CACHE_LIMIT=100000
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

NPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# 无论从何处启动，都切到仓库根目录，保证相对路径（trainer 脚本 / yaml / logs / plugin）一致
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
echo "Changing working directory to ${REPO_ROOT}"
cd "${REPO_ROOT}"

logfile=$(date +%Y%m%d)_$(date +%H%M%S)
config_path=examples/deepseek_v41/deepseek_v41_config.yaml
mkdir -p logs
torchrun $DISTRIBUTED_ARGS fsdp_training/train/trainer.py \
    ${config_path} \
    2>&1 | tee logs/train_dsv41_${logfile}.log
