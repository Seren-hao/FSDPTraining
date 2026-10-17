"""Check the installed FLA package without running device computations."""

import argparse
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent


# 检查 FLA 版本、导入、算子注册和对应芯片的内核配置。
def check_fla(config):
    from packaging.version import Version

    actual = metadata.version("flash-linear-attention-npu")
    if Version(actual.split("+", 1)[0]) != Version(config["version"]):
        raise ValueError(f"Expected FLA {config['version']}, got {actual}")
    # 加载后端以完成 FLA 算子注册，但不调用算子。
    importlib.import_module("torch_npu")
    import torch
    import fla_npu
    from fla_npu.ops import ascendc

    # 检查注册和打包产物。
    for operator in ("npu_chunk_fwd_o", "npu_causal_conv1d", "npu_causal_conv1d_bwd"):
        if not hasattr(torch.ops.npu, operator):
            raise ValueError(f"FLA operator is not registered: {operator}")
    if not callable(ascendc.causal_conv1d) or not callable(ascendc.fast_gelu_custom):
        raise ValueError("Missing packaged FLA Python APIs")
    packaged_opp = Path(fla_npu.__file__).resolve().parent / "opp/vendors"
    soc = config["soc"]
    if not any(packaged_opp.glob(f"*/op_impl/ai_core/tbe/kernel/config/{soc}/*.json")):
        raise ValueError(f"FLA wheel does not contain {soc} kernel configurations")
    print(f"FLA {actual} passed import, registration, API and kernel configuration checks ({soc}).")


# 按所选 CI 环境读取 FLA 版本和编译目标。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(SCRIPT_DIR / "ci_versions.json"))
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    name = os.environ.get("CI_ENV", config["default_env"])
    check_fla(config["environments"][name]["fla"])


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
