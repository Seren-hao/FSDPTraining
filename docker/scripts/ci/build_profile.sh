#!/usr/bin/env bash
# CI 专用配置与上下文准备，由统一构建入口调用。

# 读取 CI 版本配置，确定镜像和 Miniconda 安装包。
configure_image_build() {
    CONFIG="${CONFIG:-${SCRIPT_DIR}/scripts/ci/ci_versions.json}"
    # 通用变量优先，同时兼容原有 CI 环境变量。
    PYTHON_BIN="${FSDP_BUILD_PYTHON:-${CI_BUILD_PYTHON:-python3}}"
    LOG_DIR="${FSDP_BUILD_LOG_DIR:-${CI_BUILD_LOG_DIR:-${TMPDIR:-/tmp}/fsdptraining-ci-logs}}"
    DOCKERFILE="docker/Dockerfile.ci"
    local helper="${SCRIPT_DIR}/scripts/ci/build_ci_envs.py" plan
    local -a config_command=("$PYTHON_BIN" "$helper" --config "$CONFIG" "--version=$VERSION")
    if [[ -n "$TAG" ]]; then
        config_command+=("--tag=$TAG")
    fi
    if [[ -n "$BASE_IMAGE" ]]; then
        config_command+=(--base-image "$BASE_IMAGE")
    fi
    # 一次读取五行结果，不使用 eval，也不重复解析配置。
    plan="$("${config_command[@]}" --build-plan)"
    {
        IFS= read -r BASE_IMAGE
        IFS= read -r IMAGE_TAG
        IFS= read -r MINICONDA_URL
        IFS= read -r MINICONDA_SHA256
        IFS= read -r RESOLVED_CONFIG
    } <<< "$plan"
}

# 只复制白名单文件，避免带入源码、日志和权重。
prepare_image_context() {
    local context="$1" script
    mkdir -p "${context}/docker/scripts/ci" "${context}/docker/common"
    # 临时 Dockerfile 使用已解析的基础镜像作为默认值，避免 FROM 的空 ARG 警告。
    sed "s|^ARG BASE_IMAGE$|ARG BASE_IMAGE=${BASE_IMAGE}|" \
        "${SCRIPT_DIR}/Dockerfile.ci" > "${context}/docker/Dockerfile.ci"
    cp "${SCRIPT_DIR}/Dockerfile.ci.dockerignore" "${context}/.dockerignore"
    cp "${SCRIPT_DIR}/common/configure_yum_repo.sh" "${context}/docker/common/"
    for script in build_ci_envs.py check_env.py; do
        cp "${SCRIPT_DIR}/scripts/ci/${script}" "${context}/docker/scripts/ci/"
    done
    printf '%s\n' "$RESOLVED_CONFIG" > "${context}/docker/scripts/ci/ci_versions.json"
}
