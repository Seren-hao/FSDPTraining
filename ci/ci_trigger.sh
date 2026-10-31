#!/usr/bin/env bash
set -e

if [[ $# -lt 3 || $# -gt 4 || ! "$3" =~ ^(ut|st|all)$ ]]; then
    echo "Usage: $0 WORKSPACE branch {ut|st|all} [validated-revision]" >&2
    exit 2
fi
WORKSPACE="$1"
branch="$2"
type="$3"

# 镜像预装 CANN 和目标分支的 Conda 环境。
source /usr/local/Ascend/cann/set_env.sh
source /opt/conda/etc/profile.d/conda.sh
conda activate "ci_${branch}"
cd "${WORKSPACE}/CODE"

# pip 源写入全局配置。
cat > /etc/pip.conf <<'EOF'
[global]
index-url = https://mirrors.huaweicloud.com/repository/pypi/simple
trusted-host = mirrors.huaweicloud.com
EOF

# 将 FSDPTurbo 包复制到本仓库。
cd "${WORKSPACE}"
git clone https://gitcode.com/Ascend/FSDPTurbo.git
cp -r FSDPTurbo/fsdp_turbo "${WORKSPACE}/CODE/"
cd "${WORKSPACE}/CODE"

# 安装本仓库依赖
pip install -e '.[test]'

# 安装 MindSpeed-Ops，提供 GDN 所需的 Triton 算子。
git clone https://gitcode.com/Ascend/MindSpeed-Ops.git "${WORKSPACE}/MindSpeed-Ops"
pip install -e "${WORKSPACE}/MindSpeed-Ops" --no-build-isolation --no-deps
echo "[CI] pip list:"
pip list
echo "[CI] npu-smi info:"
npu-smi info

export TRITON_CACHE_DIR="/home/ci_resource/triton_cache/"
mkdir -p "$TRITON_CACHE_DIR"
echo "[CI] TRITON_CACHE_DIR: $TRITON_CACHE_DIR"
case_check_args=()
if [[ -n "${4:-}" ]]; then
    case_check_args=(--validated-revision "$4")
fi
exec python tests/run_tests.py --type "$type" "${case_check_args[@]}"
