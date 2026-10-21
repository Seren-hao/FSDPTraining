#!/usr/bin/env bash
# 通用镜像构建入口，按镜像类型加载配置并组织构建。
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
IMAGE_TYPE=""
CONFIG=""
BASE_IMAGE=""
IMAGE_TAG=""
VERSION="main"
TAG=""
NO_CACHE=false
DRY_RUN=false
CONTEXT=""

usage() {
    cat <<'EOF'
Usage: bash docker/build.sh --image-type ci|runtime [OPTIONS]
       bash ci/build_ci_envs.sh [OPTIONS]

  --image-type TYPE   Required for direct invocation: ci or runtime
                      runtime is reserved and not implemented yet
  --config FILE       Environment configuration (relative to current directory)
  --base-image IMAGE  Override the base image; must match configured CANN/NPU/OS
  -v, --version VER   Version label for generated tags (default: main)
  --tag TAG           Override the tag body (without repository); append -ci
                      if absent. Default: version + software stack + architecture
  --no-cache          Disable Docker build cache
  --dry-run           Validate and print the plan; no downloads or Docker calls
  -h, --help          Show this help

Default tags use the base image CANN/NPU/OS and target environment Python/TorchNPU.
The host needs Python >= 3.11, Docker >= 18.09, curl and sha256sum.
HTTP(S)/NO_PROXY variables are forwarded without printing their values.
No image push, container startup or training is performed.
EOF
}

# 防止 CI 包装入口被冲突参数切换为其他类型。
set_image_type() {
    if [[ -z "$1" ]]; then
        echo "ERROR: --image-type requires a value" >&2
        exit 2
    fi
    if [[ -n "$IMAGE_TYPE" && "$IMAGE_TYPE" != "$1" ]]; then
        echo "ERROR: Conflicting --image-type values: $IMAGE_TYPE and $1" >&2
        exit 2
    fi
    IMAGE_TYPE="$1"
}

# 解析镜像类型、版本配置和构建参数。
while (($#)); do
    case "$1" in
        --image-type|--config|--base-image|--tag|-v|--version)
            if (($# < 2)) || [[ -z "$2" || "$2" == --* ]]; then
                echo "ERROR: $1 requires a value" >&2
                exit 2
            fi
            case "$1" in
                --image-type) set_image_type "$2" ;;
                --config) CONFIG="$2" ;;
                --base-image) BASE_IMAGE="$2" ;;
                --tag) TAG="$2" ;;
                -v|--version) VERSION="$2" ;;
            esac
            shift 2 ;;
        --image-type=*) set_image_type "${1#*=}"; shift ;;
        --tag=*|--version=*)
            option="${1%%=*}"
            value="${1#*=}"
            if [[ -z "$value" ]]; then
                echo "ERROR: $option requires a value" >&2
                exit 2
            fi
            case "$option" in
                --tag) TAG="$value" ;;
                --version) VERSION="$value" ;;
            esac
            shift ;;
        --no-cache) NO_CACHE=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# 未实现的类型直接退出，不进入下载和构建流程。
case "$IMAGE_TYPE" in
    ci) source "${SCRIPT_DIR}/scripts/ci/build_profile.sh" ;;
    runtime)
        echo "ERROR: runtime image builds are not implemented yet; no build was started." >&2
        exit 2 ;;
    "") echo "ERROR: --image-type is required (ci or runtime)" >&2; usage >&2; exit 2 ;;
    *) echo "ERROR: Unsupported image type: $IMAGE_TYPE (expected ci or runtime)" >&2; exit 2 ;;
esac
source "${SCRIPT_DIR}/common/build_helpers.sh"
# 校验配置，确定基础镜像、输出标签和安装包信息。
configure_image_build
echo "Image type: $IMAGE_TYPE"
echo "Base image: $BASE_IMAGE"
echo "Output image: $IMAGE_TAG"
echo "Docker cache disabled: $NO_CACHE"
# dry-run 只校验配置，不执行实际构建。
if "$DRY_RUN"; then
    echo "Dry run: no downloads, build, container startup or repository changes."
    exit 0
fi

# 检查宿主机构建工具和 Docker 服务。
require_build_commands
docker info >/dev/null
# 临时上下文只保留必要文件，退出时自动清理。
CONTEXT="$(mktemp -d "${TMPDIR:-/tmp}/fsdptraining-${IMAGE_TYPE}-context.XXXXXX")"
trap 'cleanup_build_context "$CONTEXT"' EXIT
prepare_image_context "$CONTEXT"
mkdir -p "$LOG_DIR"
LOG_FILE="$(mktemp "${LOG_DIR}/build-$(date -u +%Y%m%dT%H%M%SZ).XXXXXX.log")"
echo "Build log: $LOG_FILE"
# 下载并校验安装包，再构建镜像并保留日志。
download_miniconda "$MINICONDA_URL" "$MINICONDA_SHA256" "${CONTEXT}/miniconda.sh" "$LOG_FILE"
run_docker_build "$CONTEXT" "$DOCKERFILE" "$IMAGE_TAG" "$BASE_IMAGE" "$NO_CACHE" "$LOG_FILE"
