#!/usr/bin/env bash
# 本地构建的辅助脚本
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

exec docker build --platform linux/arm64 --progress=plain \
    --file "${REPO_ROOT}/docker/Dockerfile.ci" \
    --build-arg "BUILD_TIMESTAMP=$(date -u +%Y%m%dT%H%M%SZ)" \
    "$@" "$REPO_ROOT"
