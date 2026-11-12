#!/usr/bin/env bash
set -euo pipefail

# 运行前激活训练环境，并根据实际情况加载 CANN 环境。
export OMP_NUM_THREADS=1
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=2
export ASCEND_LAUNCH_BLOCKING=0
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# 根据实际情况修改主节点地址和当前节点序号。
NPUS_PER_NODE=8 # A3 系列设置为16，950 系列设置为8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=2
NODE_RANK=0

# 根据实际情况指定通信网卡。
# export HCCL_SOCKET_IFNAME=eth0
# export GLOO_SOCKET_IFNAME=eth0

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# 切换到仓库根目录，确保相对路径正确。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
echo "Changing working directory to ${REPO_ROOT}"
cd "${REPO_ROOT}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

logfile=$(date +%Y%m%d_%H%M%S)_node${NODE_RANK}
config_path=examples/glm53/glm53_config.yaml
mkdir -p logs
MM_FSDP_BACKEND=pytorch torchrun $DISTRIBUTED_ARGS fsdp_training/train/trainer.py \
    "${config_path}" \
    2>&1 | tee "logs/train_glm53_${logfile}.log"
