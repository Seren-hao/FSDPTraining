#!/usr/bin/env bash
set -euo pipefail

# 运行前请先激活 Python 训练环境并加载配套 CANN 环境：
# source /usr/local/Ascend/cann/set_env.sh

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MULTI_STREAM_MEMORY_REUSE=${MULTI_STREAM_MEMORY_REUSE:-1}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
export ASCEND_LAUNCH_BLOCKING=0
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export MM_FSDP_BACKEND=pytorch
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-600}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-1800}

# 按集群实际网卡配置通信接口：
# export HCCL_SOCKET_IFNAME=eth0
# export GLOO_SOCKET_IFNAME=eth0
# export TP_SOCKET_IFNAME=eth0

# 16 机 128 卡全层全参默认分布式参数（A5 每机 8 卡，可通过环境变量覆盖）
NNODES=${NNODES:-16}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6000}
CONFIG_PATH=${CONFIG_PATH:-${CONFIG_FILE:-examples/glm54/glm54_pretrain_16k_128p_A5_config.yaml}}

DISTRIBUTED_ARGS="
    --nproc_per_node ${NPUS_PER_NODE}
    --nnodes ${NNODES}
    --node_rank ${NODE_RANK}
    --master_addr ${MASTER_ADDR}
    --master_port ${MASTER_PORT}
"

mkdir -p logs
LOG_FILE="logs/train_glm54_$(date +%Y%m%d_%H%M%S)_node${NODE_RANK}.log"

python -m torch.distributed.run ${DISTRIBUTED_ARGS} \
    fsdp_training/train/trainer.py "${CONFIG_PATH}" "$@" \
    2>&1 | tee "${LOG_FILE}"
