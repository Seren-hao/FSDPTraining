"""
宿主机校验配置并生成构建计划。
Docker 内创建、验收 CI Conda 环境。

宿主机只使用标准库，不导入训练依赖。环境构建通过 conda run 选择环境并加载
CANN，安装固定版本的 Torch、TorchNPU、Triton-Ascend，再用 pip 安装预编译的
FLA-NPU wheel，最后检查依赖及安装产物并导出清单。项目依赖由使用镜像的 CI
作业安装。
"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from urllib.parse import urlsplit


SCRIPT_DIR = Path(__file__).resolve().parent
PLATFORM = {"architecture": "aarch64", "os": "openeuler24.03", "npu": "910b"}
REQUIRED_PACKAGES = ("torch", "torch-npu", "triton-ascend")
# 预编译 FLA-NPU wheel 的运行时依赖（与 wheel 的 Requires-Dist 一致），与核心包一次解析。
FLA_RUNTIME_PACKAGES = ("pyyaml", "numpy", "decorator", "sympy", "scipy", "attrs",
                        "protobuf", "psutil", "expecttest", "packaging")
CONDA_CHANNELS = ("https://repo.anaconda.com/pkgs/main", "https://repo.anaconda.com/pkgs/r")
# 包管理只检查 Conda 内部依赖，不混入 CANN 附带的 Python 工具包。
PIP = ("python", "-I", "-m", "pip")
SAFE_NAME = re.compile(r"^ci_[A-Za-z0-9][A-Za-z0-9_-]*$")
SAFE_VERSION = re.compile(r"^[0-9][A-Za-z0-9.+_-]*$")
# FLA-NPU 的 wheel 项目名，如 flash-linear-attention-npu-a2 / -a3 / -a5。
SAFE_PACKAGE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
# wheel 来源：release 取正式版索引（默认），daily 取每日构建索引，url 直接装给定的文件。
FLA_INDEX_URLS = {
    "release": "https://mirrors.huaweicloud.com/ascend/repos/pypi/",
    "daily": "https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/",
}
FLA_KEYS = {"package", "version", "channel", "url", "soc"}
FLA_REQUIRED_KEYS = {"package", "version", "soc"}


# 配置读取与校验：仅使用标准库，不要求宿主机安装训练依赖。
def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_url(value):
    require(isinstance(value, str), "URLs must be strings")
    require(not any(char.isspace() for char in value), "URLs must not contain whitespace")
    parsed = urlsplit(value)
    require(parsed.scheme == "https" and bool(parsed.hostname), "URLs must use HTTPS")
    require(not parsed.username and not parsed.password, "Credential-bearing URLs are not supported")


def parse_base_image(image):
    """从基础镜像标签解析平台；允许带 registry 端口和 SHA256 digest 的引用。"""
    require(isinstance(image, str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@-]*", image))
            and "://" not in image, "Invalid base_image reference")
    reference, separator, digest = image.partition("@")
    require(not separator or bool(re.fullmatch(r"sha256:[a-f0-9]{64}", digest)),
            "Invalid base_image SHA256 digest")
    # 只取镜像名之后的冒号，避免将 registry 的端口当成标签。
    tag = reference.rsplit("/", 1)[-1].partition(":")[2]
    match = re.fullmatch(
        r"(?P<cann>[0-9][A-Za-z0-9._-]*)-(?P<npu>910b|910c|950)-"
        r"(?P<os>[a-z][a-z0-9.]*)-py(?P<python>[0-9]+\.[0-9]+)", tag
    )
    require(match is not None,
            "base_image tag must be <CANN>-<NPU>-<OS>-py<major.minor>; "
            "untagged, latest and digest-only references cannot be inferred")
    return match.groupdict()


def validate_config(config):
    require(isinstance(config, dict), "Configuration must be a JSON object")
    base_platform = parse_base_image(config.get("base_image"))
    platform_config = config.get("platform", {})
    require(isinstance(platform_config, dict), "platform must be an object")
    for key, expected in PLATFORM.items():
        require(platform_config.get(key) == expected, f"Only {key}={expected} is supported")
    for key in ("cann", "npu", "os"):
        require(platform_config.get(key) == base_platform[key],
                f"platform.{key}={platform_config.get(key)!r} does not match "
                f"base_image {key}={base_platform[key]!r}")
    installer = config.get("miniconda", {})
    require(isinstance(installer, dict), "miniconda must be an object")
    validate_url(installer.get("url"))
    require(bool(re.fullmatch(r"[a-f0-9]{64}", str(installer.get("sha256", "")))),
            "miniconda.sha256 must contain 64 lowercase hex characters")
    validate_url(config.get("pip_index_url"))
    require(isinstance(config.get("extra_index_urls"), list), "extra_index_urls must be a list")
    for index in config["extra_index_urls"]:
        validate_url(index)
    environments = config.get("environments")
    require(isinstance(environments, dict) and bool(environments), "environments must be a nonempty object")
    require(config.get("default_env") in environments, "default_env must name a configured environment")
    for name, environment in environments.items():
        validate_environment(name, environment)


def validate_environment(name, environment):
    require(bool(SAFE_NAME.fullmatch(name)), f"Invalid environment name: {name}")
    require(isinstance(environment, dict), f"{name} must be an object")
    require(set(environment) == {"python", "packages", "fla"},
            f"{name}: only python, packages and fla are supported")
    require(environment.get("python") == "3.12", f"{name}: this project currently supports Python 3.12 only")
    packages = environment.get("packages")
    require(isinstance(packages, dict), f"{name}.packages must be an object")
    # 防止误把项目依赖或其他工具重新加入基础环境。
    require(set(packages) == set(REQUIRED_PACKAGES),
            f"{name}: packages must contain exactly {', '.join(REQUIRED_PACKAGES)}")
    for package, version in packages.items():
        require(isinstance(version, str) and bool(SAFE_VERSION.fullmatch(version)),
                f"{name}: invalid version for {package}")
    fla = environment.get("fla")
    require(isinstance(fla, dict), f"{name}.fla must be an object")
    require(FLA_REQUIRED_KEYS <= set(fla) and set(fla) <= FLA_KEYS,
            f"{name}.fla supports {', '.join(sorted(FLA_KEYS))} "
            f"and requires {', '.join(sorted(FLA_REQUIRED_KEYS))}")
    # package 是 wheel 项目名（按产品档位分区），version 是它的精确版本号，
    # 由 pip 直接安装，不再从源码编译。
    require(isinstance(fla.get("package"), str) and bool(SAFE_PACKAGE.fullmatch(fla["package"])),
            f"{name}: invalid FLA package name")
    require(isinstance(fla.get("version"), str) and bool(SAFE_VERSION.fullmatch(fla["version"])),
            f"{name}: invalid FLA version")
    channel = fla.get("channel", "release")
    require(channel in (*FLA_INDEX_URLS, "url"),
            f"{name}: FLA channel must be one of {', '.join(sorted((*FLA_INDEX_URLS, 'url')))}")
    url = fla.get("url", "")
    if channel == "url":
        # 直链模式：GitHub Release 资产等，必须是本平台的 wheel 文件。
        require(isinstance(url, str) and bool(url), f"{name}: FLA url is required when channel is url")
        validate_url(url)
        filename = urlsplit(url).path.rsplit("/", 1)[-1]
        expected = f"{fla['package'].replace('-', '_')}-{fla['version']}"
        require(filename.endswith(".whl") and filename.startswith(expected) and "aarch64" in filename,
                f"{name}: FLA url must be {expected}-<tags>-aarch64.whl")
    else:
        require(not url, f"{name}: FLA url is only used when channel is url")
    require(fla.get("soc") == "ascend910b", f"{name}: FLA target must be ascend910b")


def read_config(config_path, base_image=None):
    """读取版本配置并应用基础镜像覆盖参数，不依赖项目元数据。"""
    with Path(config_path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    require(isinstance(config, dict), "Configuration must be a JSON object")
    if base_image:
        config["base_image"] = base_image
    validate_config(config)
    return config


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# 一次返回所需字段和最终配置，不重复启动 Python 取值。
def build_plan(config, version, tag=None):
    """基础镜像提供平台字段，目标 Conda 环境提供 Python 和 TorchNPU 版本。"""
    base_platform = parse_base_image(config["base_image"])
    platform_config = config["platform"]
    environment = config["environments"][config["default_env"]]
    if tag is None:
        # 版本、CANN、TorchNPU、芯片、系统、Python、架构。
        tag = "-".join([
            version,
            f"cann{base_platform['cann']}",
            f"torch_npu{environment['packages']['torch-npu']}",
            base_platform["npu"],
            base_platform["os"],
            f"py{environment['python']}",
            platform_config["architecture"],
        ])
    # 已带 -ci 的自定义标签不重复追加
    image_tag = tag if tag.endswith("-ci") else f"{tag}-ci"
    require(bool(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", image_tag)),
            "Invalid image tag: use ASCII letters, digits, _, . or -; "
            "start with a letter, digit or _; maximum 128 characters including -ci")
    return {
        "base_image": config["base_image"],
        "image_tag": f"fsdptraining:{image_tag}",
        "miniconda.url": config["miniconda"]["url"],
        "miniconda.sha256": config["miniconda"]["sha256"],
    }


def print_configuration(config, stream=None):
    print("Configuration valid; shared CANN:", config["platform"]["cann"], file=stream)
    for name, environment in config["environments"].items():
        packages = ", ".join(f"{package}=={version}" for package, version in environment["packages"].items())
        print(f"  {name}: Python {environment['python']}; {packages}", file=stream)
        fla = environment["fla"]
        print(f"    FLA-NPU {fla['package']}=={fla['version']} "
              f"({fla.get('channel', 'release')}); target {fla['soc']}", file=stream)


def run(command, **kwargs):
    command = [str(argument) for argument in command]
    # 命令日志写入标准错误，标准输出留给命令本身的数据。
    print(f"[RUN] {shlex.join(command)}", file=sys.stderr, flush=True)
    return subprocess.run(command, check=True, **kwargs)


# 镜像内的构建步骤：共享同一组路径和配置，主流程只负责按顺序调用。
class EnvironmentBuilder:
    """只在 Docker builder 阶段使用；每个环境独立安装和验收。"""

    def __init__(self, config, args):
        self.config = config
        self.config_path = Path(args.config).resolve()
        self.conda_root = Path(args.conda_root).resolve()
        self.output = Path(args.output).resolve()
        self.conda = self.conda_root / "bin/conda"

    def run_in_environment(self, name, command, **kwargs):
        # Conda 负责选择环境；CANN 初始化后重新确保该环境的 Python 和包优先。
        environment = os.environ.copy()
        environment.update(kwargs.pop("env", None) or {})
        environment["CI_ENV"] = name
        initialize_cann = '''\
                        set -eo pipefail
                        source /usr/local/Ascend/cann/set_env.sh
                        set -eo pipefail
                        export PATH="${CONDA_PREFIX}/bin:${PATH}"
                        ENV_SITE="$(python -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
                        export PYTHONPATH="${ENV_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
                        exec "$@"
                        '''
        return run([self.conda, "run", "--no-capture-output", "--name", name,
                    "bash", "-c", initialize_cann, "bash", *command], env=environment, **kwargs)

    def create_environment(self, name, environment):
        run([self.conda, "create", "--yes", "--name", name, f"python={environment['python']}", "pip"])

    def install_packages(self, name, environment):
        # 三个核心包与 FLA 的运行时依赖一起解析，避免装 FLA 时升级核心包。
        command = [*PIP, "install", "--no-cache-dir", "--index-url", self.config["pip_index_url"]]
        for index in self.config["extra_index_urls"]:
            command.extend(["--extra-index-url", index])
        pins = [f"{package}=={version}" for package, version in environment["packages"].items()]
        command.extend([*pins, *FLA_RUNTIME_PACKAGES])
        self.run_in_environment(name, command)

    def install_fla(self, name, fla):
        """按 fla.channel 安装 wheel：正式版索引、每日构建索引，或给定文件直链。"""
        channel = fla.get("channel", "release")
        if channel == "url":
            requirement = fla["url"]
        else:
            requirement = f"{fla['package']}==={fla['version']}"
        command = [*PIP, "install", "--no-cache-dir", "--no-deps",
                   "--index-url", self.config["pip_index_url"]]
        if channel != "url":
            command.extend(["--extra-index-url", FLA_INDEX_URLS[channel]])
        if channel == "daily":
            # 每日包是预发布版本。
            command.append("--pre")
        command.append(requirement)
        self.run_in_environment(name, command)

    def check_environment(self, name):
        # 构建阶段和最终镜像共用验收逻辑，不执行 NPU 设备计算。
        self.run_in_environment(name, [*PIP, "check"])
        self.run_in_environment(name, ["python", SCRIPT_DIR / "check_env.py", "--config", self.config_path])

    def check_and_export(self, name, destination):
        self.check_environment(name)
        with (destination / "pip-freeze.txt").open("w", encoding="utf-8") as handle:
            self.run_in_environment(name, [*PIP, "freeze", "--all"], stdout=handle)
        with (destination / "conda-explicit.txt").open("w", encoding="utf-8") as handle:
            run([self.conda, "list", "--name", name, "--explicit"], stdout=handle)

    def build_environment(self, name, environment):
        """创建环境 → 安装核心包与 FLA-NPU wheel → 检查安装产物、导出清单。"""
        destination = self.output / name
        destination.mkdir()
        self.create_environment(name, environment)
        self.install_packages(name, environment)
        self.install_fla(name, environment["fla"])
        self.check_and_export(name, destination)

    def build(self):
        self.output.mkdir(parents=True, exist_ok=True)
        write_json(self.output / "ci_versions.json", self.config)
        for channel in CONDA_CHANNELS:
            run([self.conda, "tos", "accept", "--override-channels", "--channel", channel])
        for name, environment in self.config["environments"].items():
            self.build_environment(name, environment)
        print("All CI environments passed dependency and FLA installation checks.", flush=True)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(SCRIPT_DIR / "ci_versions.json"))
    parser.add_argument("--base-image")
    parser.add_argument("--version", default="main", help="Version label for generated tags (default: main)")
    parser.add_argument("--tag", help="Override the tag body, without the repository name; append -ci if absent")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--validate", action="store_true", help="Validate inputs and print configured versions")
    action.add_argument("--build-plan", action="store_true", help="Print host build fields and resolved configuration")
    action.add_argument("--build", action="store_true", help="Build all configured Conda environments inside Docker")
    action.add_argument("--check", action="store_true", help="Check existing environments without installing packages")
    parser.add_argument("--conda-root", default="/opt/conda")
    parser.add_argument("--output", default="/opt/ci-metadata")
    return parser.parse_args()


def main():
    args = parse_arguments()
    config = read_config(args.config, args.base_image)
    if args.build:
        EnvironmentBuilder(config, args).build()
    elif args.check:
        builder = EnvironmentBuilder(config, args)
        for name in config["environments"]:
            builder.check_environment(name)
    elif args.build_plan:
        # 前四行是宿主机所需字段，第五行是覆盖参数生效后的单行 JSON。
        # 配置摘要输出到 stderr，确保 build_profile.sh 读取的五行协议不混入日志。
        print_configuration(config, sys.stderr)
        print(*build_plan(config, args.version, args.tag).values(), json.dumps(config), sep="\n")
    else:
        print_configuration(config)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
