#!/usr/bin/env bash
# CI 镜像构建入口，转发参数并保留构建退出码。
# 默认按软件栈命名；--version 指定版本标识，--tag 覆盖标签主体（自动补 -ci）。
set -euo pipefail

# 从脚本位置定位仓库，并固定使用 CI 构建类型。
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${REPO_ROOT}/docker/build.sh" --no-cache --image-type ci "$@"
