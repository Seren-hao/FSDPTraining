"""
宿主机校验配置并生成构建计划。
Docker 内创建、验收 CI Conda 环境。

宿主机只使用标准库，不导入训练依赖。环境构建通过 conda run 选择环境并加载
CANN，安装固定版本的 Torch、TorchNPU、Triton-Ascend，编译安装 FLA-NPU，
再检查依赖及安装产物并导出清单。项目依赖由使用镜像的 CI 作业安装。
"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit


SCRIPT_DIR = Path(__file__).resolve().parent
PLATFORM = {"architecture": "aarch64", "os": "openeuler24.03", "npu": "910b"}
REQUIRED_PACKAGES = ("torch", "torch-npu", "triton-ascend")
# 固定 FLA 源码的 pyproject.toml 声明的构建依赖，以及 PyTorch 扩展编译所需 ninja。
FLA_BUILD_PACKAGES = ("setuptools>=70.1", "wheel", "packaging", "psutil", "ninja")
CONDA_CHANNELS = ("https://repo.anaconda.com/pkgs/main", "https://repo.anaconda.com/pkgs/r")
# 包管理只检查 Conda 内部依赖，不混入 CANN 附带的 Python 工具包。
PIP = ("python", "-I", "-m", "pip")
SAFE_NAME = re.compile(r"^ci_[A-Za-z0-9][A-Za-z0-9_-]*$")
SAFE_VERSION = re.compile(r"^[0-9][A-Za-z0-9.+_-]*$")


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
    validate_url(fla.get("repository"))
    require(isinstance(fla.get("version"), str) and bool(SAFE_VERSION.fullmatch(fla["version"])),
            f"{name}: invalid FLA version")
    # 提交号是源码版本选择，不做额外的源码或 wheel 哈希校验。
    require(bool(re.fullmatch(r"[a-f0-9]{40}", str(fla.get("revision", "")))),
            f"{name}: FLA revision must be a full Git commit ID")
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
        print(f"    FLA-NPU {environment['fla']['version']}; target {environment['fla']['soc']}", file=stream)


def run(command, **kwargs):
    command = [str(argument) for argument in command]
    # 命令日志写入标准错误，标准输出留给命令本身的数据。
    print(f"[RUN] {shlex.join(command)}", file=sys.stderr, flush=True)
    return subprocess.run(command, check=True, **kwargs)


def fetch_fla_source(fla, source):
    """只拉取指定提交，避免分支更新改变安装内容。"""
    run(["git", "init", source])
    run(["git", "-C", source, "remote", "add", "origin", fla["repository"]])
    run(["git", "-C", source, "fetch", "--depth", "1", "origin", fla["revision"]])
    run(["git", "-C", source, "checkout", "--detach", "FETCH_HEAD"])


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

    def install_packages(self, name, environment, source):
        # 三个核心包与 FLA 构建、运行依赖一起解析，避免安装 FLA 时升级核心包。
        command = [*PIP, "install", "--no-cache-dir", "--index-url", self.config["pip_index_url"]]
        for index in self.config["extra_index_urls"]:
            command.extend(["--extra-index-url", index])
        pins = [f"{package}=={version}" for package, version in environment["packages"].items()]
        command.extend([*pins, *FLA_BUILD_PACKAGES, "-r", source / "requirements.txt"])
        self.run_in_environment(name, command)

    def install_fla(self, name, fla, source, destination):
        """在当前环境编译 wheel，安装后从源码目录之外验收打包产物。"""
        build_environment = {"FLA_NPU_SOC": fla["soc"], "FLA_NPU_DISABLE_PTH": "1",
                             "MAX_JOBS": "8", "CMAKE_BUILD_PARALLEL_LEVEL": "8"}
        self.run_in_environment(name,
                                [*PIP, "wheel", "--no-build-isolation", "--no-deps", ".", "-w", "dist"],
                                cwd=source, env=build_environment)
        wheels = list((source / "dist").glob("flash_linear_attention_npu-*.whl"))
        require(len(wheels) == 1, f"Expected one FLA wheel, found {len(wheels)}")
        self.run_in_environment(name, [*PIP, "install", "--no-deps", wheels[0]])
        # 检查 API、动态库和内核配置，不执行设备计算。
        self.run_in_environment(name, ["python", source / "scripts/check_packaged_wheel_api.py"], cwd=destination)
        write_json(destination / "fla.json", {**fla, "wheel": wheels[0].name})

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
        """创建环境 → 安装核心包与 FLA → 检查安装产物、导出清单。"""
        destination = self.output / name
        destination.mkdir()
        self.create_environment(name, environment)
        # 源码和 wheel 只保留到安装完成，最终镜像不带入构建目录。
        with tempfile.TemporaryDirectory(prefix=f"fla-{name}-") as temporary:
            source = Path(temporary) / "source"
            fetch_fla_source(environment["fla"], source)
            self.install_packages(name, environment, source)
            self.install_fla(name, environment["fla"], source, destination)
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
