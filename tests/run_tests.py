#!/usr/bin/env python3
"""Discover and run UT, ST, or UT followed by ST without a case table."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def get_npu_model():
    import torch_npu

    if not torch_npu.npu.is_available():
        raise RuntimeError("NPU 不可用")
    name = torch_npu.npu.get_device_name()
    print(f"[CI] NPU 可用: {name}", flush=True)
    # Same naming rules as MindSpeed's mindspeed/ops/npu_matmul_add.py.
    if "Ascend910_95" in name or "Ascend950" in name:
        return "a5"
    if "Ascend910_93" in name:
        return "a3"
    if "Ascend910B" in name or "A2G" in name:
        return "a2"
    raise RuntimeError(f"Unsupported NPU model: {name}")


def run_command(command):
    print(f"[CI] Run: {shlex.join(command)}", flush=True)
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def run_ut():
    # Let pytest collect test_*.py / *_test.py recursively, including new files.
    return run_command([sys.executable, "-m", "pytest", "-x", "tests/ut"])


def run_st(model):
    targets = sorted(path.stem for path in (ROOT / "tests/st/shell_scripts").glob("*.sh") if path.is_file())
    if not targets:
        raise ValueError("No ST scripts found in tests/st/shell_scripts")
    import torch_npu

    available = torch_npu.npu.device_count()
    if available < 8:
        raise ValueError(f"ST requires 8 NPU cards, only {available} visible")
    # st_run.sh validates each script's baseline for the detected device.
    return run_command(["bash", str(ROOT / "tests/st/st_run.sh"), model, *targets])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", choices=("ut", "st", "all"), required=True)
    args = parser.parse_args(argv)
    try:
        if args.type == "ut":
            return run_ut()
        if args.type == "st":
            return run_st(get_npu_model())

        # --type all: run ST only after UT succeeds.
        ut_exit_code = run_ut()
        if ut_exit_code != 0:
            return ut_exit_code
        return run_st(get_npu_model())
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"[CI] ERROR: {error}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
