#!/usr/bin/env bash
set -e

if [[ $# -ne 3 || ! "$3" =~ ^(ut|st|all)$ ]]; then
    echo "Usage: $0 WORKSPACE branch {ut|st|all}" >&2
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

# 保留重命名的旧、新路径。
# 失败时清空列表并继续测试，避免误跳过或读取旧结果。
if ! git -c core.quotePath=false diff-tree -r --name-only --no-commit-id --no-renames \
    "origin/${branch}" HEAD > "${WORKSPACE}/modify.txt"; then
    echo "[CI] Cannot generate modify.txt; run tests without change filtering."
    : > "${WORKSPACE}/modify.txt"
fi
echo "[CI] modify.txt:"
cat "${WORKSPACE}/modify.txt"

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
echo "[CI] pip list:"
pip list
echo "[CI] npu-smi info:"
npu-smi info

export TRITON_CACHE_DIR="/home/ci_resource/triton_cache/"
mkdir -p "$TRITON_CACHE_DIR"
echo "[CI] TRITON_CACHE_DIR: $TRITON_CACHE_DIR"
exec python tests/run_tests.py --type "$type" --modify-file "${WORKSPACE}/modify.txt"
