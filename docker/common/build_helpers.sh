#!/usr/bin/env bash
# 通用宿主机构建逻辑，由统一入口在选择类型后加载。

# 检查宿主机所需命令。
require_build_commands() {
    local required_command
    for required_command in docker curl sha256sum mktemp tee; do
        command -v "$required_command" >/dev/null || {
            echo "ERROR: Missing command: $required_command" >&2
            return 1
        }
    done
}

# 只清理本次构建的临时目录。
cleanup_build_context() {
    if [[ -n "$1" ]]; then rm -rf -- "$1"; fi
}

download_miniconda() {
    local url="$1" checksum="$2" destination="$3" log_file="$4"
    # 下载后校验 SHA256，失败则终止构建。
    curl --fail --location --show-error --retry 3 --connect-timeout 20 \
        "$url" --output "$destination" 2>&1 | tee -a "$log_file"
    echo "${checksum}  ${destination}" | sha256sum --check - | tee -a "$log_file"
}

# 组装 Docker 构建参数，并将输出同时写入终端和日志。
run_docker_build() {
    local context="$1" dockerfile="$2" image_tag="$3" base_image="$4" no_cache="$5" log_file="$6"
    local proxy_name status
    local -a build_args pipe_results
    # 构建阶段通过宿主机网络访问本机网络。
    build_args=(build --network=host --file "${context}/${dockerfile}" --tag "$image_tag"
        --build-arg "BASE_IMAGE=${base_image}")
    # 只传变量名，避免在命令行中展开代理凭据。
    for proxy_name in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
        if [[ -n "${!proxy_name:-}" ]]; then
            build_args+=(--build-arg "$proxy_name")
        fi
    done
    if "$no_cache"; then build_args+=(--no-cache); fi
    # 立即保存流水线状态，优先返回 Docker 的失败码。
    if docker "${build_args[@]}" "$context" 2>&1 | tee -a "$log_file"; then
        pipe_results=("${PIPESTATUS[@]}")
    else
        pipe_results=("${PIPESTATUS[@]}")
    fi
    status="${pipe_results[0]}"
    if ((status == 0)); then status="${pipe_results[1]}"; fi
    echo "Build exit code: $status; log: $log_file"
    return "$status"
}
