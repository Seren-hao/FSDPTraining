#!/usr/bin/env bash
# 配置 openEuler yum 软件源，并刷新软件包索引。
set -euo pipefail

. /etc/os-release
if [[ "${ID,,}" != openeuler || "$VERSION_ID" != 24.03 ]]; then
    echo "ERROR: Only openEuler 24.03 is supported" >&2
    exit 1
fi
# 按系统 SP 版本选择匹配的软件源。
RELEASE="openEuler-${VERSION_ID}-LTS"
if [[ "$VERSION" =~ (SP[0-9]+) ]]; then
    RELEASE+="-${BASH_REMATCH[1]}"
fi
# 备份镜像内原有源配置，再写入构建所需的源。
mkdir -p /etc/yum.repos.d/fsdp-ci-backup
shopt -s nullglob
for repo_file in /etc/yum.repos.d/*.repo; do
    mv "$repo_file" /etc/yum.repos.d/fsdp-ci-backup/
done
for section in everything update EPOL; do
    case "$section" in
        EPOL) REPO_PATH="EPOL/main" ;;
        *) REPO_PATH="$section" ;;
    esac
    cat >> /etc/yum.repos.d/fsdp-ci.repo <<EOF
[$section]
name=FSDPTraining-$section
baseurl=https://repo.huaweicloud.com/openeuler/$RELEASE/$REPO_PATH/\$basearch/
enabled=1
gpgcheck=1
gpgkey=https://repo.huaweicloud.com/openeuler/$RELEASE/everything/\$basearch/RPM-GPG-KEY-openEuler

EOF
done
yum clean all
yum makecache
