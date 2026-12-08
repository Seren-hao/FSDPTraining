#!/usr/bin/env bash
set -eo pipefail

BASE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CI_PYTHON="${CI_PYTHON:-python}"
if [[ $# -lt 2 || ! "$1" =~ ^(a2|a3|a5)$ ]]; then
    echo "Usage: $0 {a2|a3|a5} case [case ...]" >&2
    exit 2
fi
device="$1"
shift
cd "${BASE_DIR}/../.."

log_dir="${BASE_DIR}/run_logs/${device}"
json_dir="${BASE_DIR}/run_jsons/${device}"
mkdir -p "$log_dir" "$json_dir"

for test_case in "$@"; do
    if [[ ! "$test_case" =~ ^[a-zA-Z0-9_-]+$ ]]; then
        echo "[ST] Invalid case name: ${test_case}" >&2
        exit 2
    fi
    # Temporarily disable the DeepSeek-V4.1 ST case.
    # if [[ "$test_case" == "finetune_deepseek_v41" ]]; then
    #     echo "[ST] SKIP ${test_case}: temporarily disabled"
    #     continue
    # fi
    script="${BASE_DIR}/shell_scripts/${test_case}.sh"
    baseline="${BASE_DIR}/baseline_results/${device}/${test_case}.json"
    log_file="${log_dir}/${test_case}.log"
    json_file="${json_dir}/${test_case}.json"
    # Remove only this case's previous metrics so a failed run cannot expose stale results.
    rm -f "$json_file"
    if [[ ! -f "$script" || ! -f "$baseline" ]]; then
        echo "[ST] Missing script or ${device} baseline: ${test_case}" >&2
        exit 1
    fi
    "$CI_PYTHON" "${BASE_DIR}/acquire_json.py" \
        --baseline-json "$baseline" --device-model "$device"
    echo "[ST] Run ${test_case} (${device}, 8-card contract)"
    # pipefail preserves a training failure; pytest must not run in that case.
    bash "$script" 2>&1 | tee "$log_file"
    "$CI_PYTHON" -m pytest -x -s "${BASE_DIR}/test_ci_st.py::TestCIST::test_time" \
        --baseline-json "$baseline" \
        --generate-log "$log_file" \
        --generate-json "$json_file"
    echo "[ST] PASS ${test_case}; log=${log_file}; metrics=${json_file}"
done
