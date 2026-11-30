#!/usr/bin/env bash
set -eo pipefail

# 根据实际情况修改 ascend-toolkit 路径
source /usr/local/Ascend/cann/set_env.sh
export HCCL_CONNECT_TIMEOUT=1200
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

NPUS_PER_NODE=8 # Atlas A3训练系列产品设置为16，Ascend 950PR&950DT系列产品设置为8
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
config_path=examples/minimax_m3_1_flash/minimax_m3_1_flash_config.yaml
log_path="logs/train_$logfile.log"
mkdir -p logs
torchrun $DISTRIBUTED_ARGS fsdp_training/train/trainer.py \
    "$config_path" 2>&1 | tee "$log_path"

awk '
    /elapsed time per iteration [(]ms[)]:/ && steps < 200 {
        split($0, fields, "elapsed time per iteration [(]ms[)]:")
        if (fields[2] + 0 > 0) times[++steps] = fields[2] + 0
    }
    /global batch size:/ && !batch {
        split($0, fields, "global batch size:")
        batch = fields[2] + 0
    }
    END {
        if (!steps || !batch) exit
        start = steps > 100 ? steps - 99 : 1
        for (i = start; i <= steps; i++) total += times[i]
        average = total / (steps - start + 1)
        printf "Elapsed Time Per iteration (ms): %.1f\n", average
        printf "Average Samples per Second: %.3f\n", batch * 1000 / average
    }
' "$log_path" | tee -a "$log_path"
