import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from packaging.version import Version

from project_dependencies import read_project


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_REPOSITORY = "https://gitcode.com/Ascend/FSDPTraining.git"
REQUIRED_PACKAGES = ("torch", "torch-npu", "triton-ascend")
# 预编译 FLA-NPU wheel 的运行时依赖（与 wheel 的 Requires-Dist 一致），与核心包一次解析。
FLA_RUNTIME_PACKAGES = ("pyyaml", "numpy", "decorator", "sympy", "scipy", "attrs",
                        "protobuf", "psutil", "expecttest", "packaging")
CONDA_CHANNELS = ("https://repo.anaconda.com/pkgs/main", "https://repo.anaconda.com/pkgs/r")
# 包管理只检查 Conda 内部依赖，不混入 CANN 附带的 Python 工具包。
PIP = ("python", "-I", "-m", "pip")
SAFE_NAME = re.compile(r"^ci_[A-Za-z0-9][A-Za-z0-9_.-]*$")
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
        r"(?P<cann>[0-9][A-Za-z0-9._-]*)-(?P<npu>910b)-"
        r"(?P<os>openeuler24\.03)-py(?P<python>3\.12)", tag
    )
    require(match is not None,
            "BASE_IMAGE tag must be <CANN>-910b-openeuler24.03-py3.12")
    return match.groupdict()


def validate_config(config):
    require(isinstance(config, dict), "Configuration must be a JSON object")
    parse_base_image(config.get("base_image"))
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
    torch = Version(packages["torch"])
    torch_npu = Version(packages["torch-npu"])
    require((torch.major, torch.minor, torch.micro) == (torch_npu.major, torch_npu.minor, torch_npu.micro),
            f"{name}: torch {torch} and torch-npu {torch_npu} must have the same major.minor.patch version")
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
    """构建时从 Docker ARG 记录基础镜像，验收时读取镜像中的已解析配置。"""
    with Path(config_path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    require(isinstance(config, dict), "Configuration must be a JSON object")
    if base_image:
        config["base_image"] = base_image
    validate_config(config)
    return config


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_image_tag(config, timestamp, output):
    """用基础镜像的 CANN 和默认 Conda 环境的版本生成 Docker tag。"""
    require(bool(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", timestamp)),
            "BUILD_TIMESTAMP must use UTC YYYYMMDDTHHMMSSZ")
    datetime.strptime(timestamp, "%Y%m%dT%H%M%SZ")
    base_platform = parse_base_image(config["base_image"])
    environment = config["environments"][config["default_env"]]
    tag = "-".join([
        "FSDPTraining",
        base_platform["cann"],
        environment["packages"]["torch-npu"],
        base_platform["npu"],
        base_platform["os"],
        f"py{environment['python'].replace('.', '')}",
        "ci",
        timestamp,
    ])
    require(bool(re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", tag)),
            f"Invalid Docker image tag: {tag}")
    (output / "image-tag").write_text(tag + "\n", encoding="utf-8")
    print(f"[CI image] tag={tag}", flush=True)


def run(command, **kwargs):
    command = [str(argument) for argument in command]
    # 命令日志写入标准错误，标准输出留给命令本身的数据。
    print(f"[RUN] {shlex.join(command)}", file=sys.stderr, flush=True)
    return subprocess.run(command, check=True, **kwargs)


def fetch_project_files(environments, project_dir):
    """为 ci_<branch> 环境获取对应分支的 pyproject.toml。"""
    project_dir.mkdir(parents=True, exist_ok=True)
    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    with TemporaryDirectory(prefix="fsdp-ci-projects-") as repository:
        git = ["git", "-C", repository]
        run([*git, "init", "--bare", "--quiet"])
        for name in environments:
            branch = name.removeprefix("ci_")
            run([*git, "fetch", "--no-tags", "--depth=1", PROJECT_REPOSITORY, f"refs/heads/{branch}"],
                env=git_env)
            project = run([*git, "show", "FETCH_HEAD:pyproject.toml"], stdout=subprocess.PIPE).stdout
            (project_dir / f"{name}.toml").write_bytes(project)


# 镜像内的构建步骤：共享同一组路径和配置，主流程只负责按顺序调用。
class EnvironmentBuilder:
    """每个 CI 环境独立安装和验收。"""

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

    def install_project_dependencies(self, name, environment, destination, project):
        build_system = project["build-system"]
        project_metadata = project["project"]
        requirements = [
            *build_system["requires"],
            *project_metadata.get("dependencies", ()),
            *project_metadata.get("optional-dependencies", {}).get("test", ()),
            # MindSpeed-Ops 在 CI 作业中关闭构建隔离，需要预装这些工具。
            "pybind11>=2.11,<4",
            "wheel>=0.41",
        ]
        write_json(destination / "build-system.json", build_system)
        platform_packages = [
            f"{package}=={version}" for package, version in environment["packages"].items()
        ]
        fla = environment["fla"]
        platform_packages.append(f"{fla['package']}==={fla['version']}")
        constraints = destination / "platform-constraints.txt"
        constraints.write_text("\n".join(platform_packages) + "\n", encoding="utf-8")
        self.run_in_environment(name, [
            *PIP, "install", "--no-cache-dir", "--index-url", self.config["pip_index_url"],
            "--constraint", constraints, *requirements,
        ])

    def check_environment(self, name):
        # 验收 Python 依赖和预编译 wheel，不执行 NPU 设备计算。
        self.run_in_environment(name, [*PIP, "check"])
        self.run_in_environment(name, ["python", SCRIPT_DIR / "check_env.py", "--config", self.config_path])

    def check_and_export(self, name, destination):
        self.check_environment(name)
        with (destination / "pip-freeze.txt").open("w", encoding="utf-8") as handle:
            self.run_in_environment(name, [*PIP, "freeze", "--all"], stdout=handle)
        with (destination / "conda-explicit.txt").open("w", encoding="utf-8") as handle:
            run([self.conda, "list", "--name", name, "--explicit"], stdout=handle)

    def build_environment(self, name, environment, project):
        destination = self.output / name
        destination.mkdir()
        self.create_environment(name, environment)
        self.install_packages(name, environment)
        self.install_fla(name, environment["fla"])
        self.install_project_dependencies(name, environment, destination, project)
        self.check_and_export(name, destination)

    def build(self, project_dir):
        environments = self.config["environments"]
        projects = {name: read_project(project_dir / f"{name}.toml") for name in environments}
        self.output.mkdir(parents=True, exist_ok=True)
        print(f"[CI image] base={self.config['base_image']}", flush=True)
        for channel in CONDA_CHANNELS:
            run([self.conda, "tos", "accept", "--override-channels", "--channel", channel])
        for name, environment in environments.items():
            self.build_environment(name, environment, projects[name])
        write_json(self.output / "ci_versions.json", self.config)
        print("All CI environments passed dependency and FLA installation checks.", flush=True)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--base-image")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--fetch-projects", action="store_true", help="Fetch pyproject.toml for each CI environment")
    action.add_argument("--build", action="store_true", help="Build all configured Conda environments inside Docker")
    action.add_argument("--check", action="store_true", help="Check existing environments without installing packages")
    action.add_argument("--write-image-tag", metavar="BUILD_TIMESTAMP", help="Write and print the final Docker tag")
    parser.add_argument("--conda-root", default="/opt/conda")
    parser.add_argument("--project-dir", type=Path, default=Path("/opt/ci-projects"))
    parser.add_argument("--output", type=Path, default=Path("/opt/ci-metadata"))
    args = parser.parse_args()
    if (args.fetch_projects or args.build) and not args.base_image:
        parser.error("--fetch-projects and --build require --base-image")
    if args.config is None:
        config_dir = SCRIPT_DIR if args.fetch_projects or args.build else args.output
        args.config = config_dir / "ci_versions.json"
    return args


def main():
    args = parse_arguments()
    config = read_config(args.config, args.base_image)
    if args.fetch_projects:
        fetch_project_files(config["environments"], args.project_dir)
    elif args.build:
        EnvironmentBuilder(config, args).build(args.project_dir)
    elif args.check:
        builder = EnvironmentBuilder(config, args)
        for name in config["environments"]:
            builder.check_environment(name)
    else:
        write_image_tag(config, args.write_image_tag, args.output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
