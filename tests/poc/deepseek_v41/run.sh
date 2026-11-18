# 根据实际情况修改 ascend-toolkit 路径
source /usr/local/Ascend/cann/set_env.sh
export HCCL_NPU_SOCKET_PORT_RANGE="auto"
export ASCEND_LAUNCH_BLOCKING=1
export ACLNN_CACHE_LIMIT=100000
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:?Set MASTER_ADDR to the rank-0 node address}
MASTER_PORT=${MASTER_PORT:-6000}
NNODES=${NNODES:-2}
NODE_RANK=${NODE_RANK:?Set NODE_RANK for this node}
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

if [ "$WORLD_SIZE" -ne 16 ]; then
    echo "config_16p_A5.yaml requires 16 processes; NPUS_PER_NODE * NNODES must equal 16." >&2
    exit 1
fi

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# 无论从何处启动，都切到仓库根目录，保证相对路径（trainer 脚本 / yaml / logs / plugin）一致
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
echo "Changing working directory to ${REPO_ROOT}"
cd "${REPO_ROOT}"

logfile=$(date +%Y%m%d)_$(date +%H%M%S)
config_path=tests/poc/deepseek_v41/config_16p_A5.yaml
mkdir -p logs
torchrun $DISTRIBUTED_ARGS fsdp_training/train/trainer.py \
    ${config_path} \
    2>&1 | tee logs/train_dsv41_${logfile}.log
