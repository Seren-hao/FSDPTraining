#!/usr/bin/env bash
set -eo pipefail

source "${ASCEND_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export NON_MEGATRON=true
export DIFFSYNTH_ATTENTION_IMPLEMENTATION="${DIFFSYNTH_ATTENTION_IMPLEMENTATION:-torch}"
export HCCL_DETERMINISTIC=True
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1200}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

NPUS_PER_NODE="${NPUS_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-6001}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
logfile=$(date +%Y%m%d)_$(date +%H%M%S)

MODEL_ROOT="${MODEL_ROOT:-./checkpoints/MiniMax-H3/Ref2VA}"
MODEL_PATHS="${MODEL_PATHS:-[\"${MODEL_ROOT}/text_encoder\",\"${MODEL_ROOT}/video_vae/source\",\"${MODEL_ROOT}/audio_vae\"]}"
PROCESSOR_PATH="${PROCESSOR_PATH:-${MODEL_ROOT}/processor}"
DATASET_BASE_PATH="${DATASET_BASE_PATH:-data/diffsynth_example_dataset/minimax_h3/MiniMax-H3-Ref2VA}"
DATASET_METADATA_PATH="${DATASET_METADATA_PATH:-${DATASET_BASE_PATH}/metadata.json}"
OUTPUT_PATH="${OUTPUT_PATH:-./data/minimax_h3/ref2va_cache}"
DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-8}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
NUM_FRAMES="${NUM_FRAMES:-124}"

echo "Changing working directory to ${REPO_ROOT}"
cd "${REPO_ROOT}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/preprocess_ref2va_${logfile}.log"
torchrun $DISTRIBUTED_ARGS fsdp_training/models/minimax_h3/data_process.py \
    --dataset_base_path "${DATASET_BASE_PATH}" \
    --dataset_metadata_path "${DATASET_METADATA_PATH}" \
    --data_file_keys "video,input_audio,references" \
    --extra_inputs "input_audio,references" \
    --height "${HEIGHT}" \
    --width "${WIDTH}" \
    --num_frames "${NUM_FRAMES}" \
    --dataset_repeat 1 \
    --dataset_num_workers "${DATASET_NUM_WORKERS}" \
    --model_paths "${MODEL_PATHS}" \
    --processor_path "${PROCESSOR_PATH}" \
    --trainable_models "dit" \
    --use_gradient_checkpointing \
    --output_path "${OUTPUT_PATH}" \
    2>&1 | tee "${LOG_FILE}"

echo "Precomputed caches are saved to ${OUTPUT_PATH}; use this path as the stage-2 dataset_dir." | tee -a "${LOG_FILE}"
