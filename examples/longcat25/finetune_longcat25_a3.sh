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

NPUS_PER_NODE=${NPUS_PER_NODE:-16}   # Atlas A3训练系列产品设置为16，Ascend 950PR&950DT系列产品设置为8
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

logfile="$(date +%Y%m%d_%H%M%S)_node${NODE_RANK}"
config_path=examples/longcat25/longcat25_config_a3.yaml
mkdir -p logs
torchrun "${DISTRIBUTED_ARGS[@]}" fsdp_training/train/trainer.py \
    ${config_path} \
    2>&1 | tee "logs/train_${logfile}.log"

STEP_TIME=$(awk -F 'elapsed time per iteration [(]ms[)]:' '/elapsed time per iteration/ {split($2, a, "|"); n++; vals[n]=a[1]+0} END {if (n > 0) {end=(n < 200 ? n : 200); start=(end > 100 ? end - 99 : 1); sum=0; cnt=0; for (i=start; i<=end; i++) {sum+=vals[i]; cnt++}; if (cnt > 0) printf("%.1f", sum/cnt)}}' "logs/train_${logfile}.log")
GBS=$(awk -F 'global batch size:' '/global batch size:/ {split($2, a, "|"); printf("%d", a[1]+0); exit}' "logs/train_${logfile}.log")
if [[ -n "$STEP_TIME" && -n "$GBS" ]]; then
    SAMPLES_PER_SECOND=$(awk -v gbs="$GBS" -v st="$STEP_TIME" 'BEGIN{if (st > 0) printf "%.3f\n", gbs*1000/st}')
    echo "Elapsed Time Per iteration (ms): $STEP_TIME" | tee -a "logs/train_${logfile}.log"
    echo "Average Samples per Second: $SAMPLES_PER_SECOND" | tee -a "logs/train_${logfile}.log"
fi
