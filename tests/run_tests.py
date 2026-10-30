#!/usr/bin/env python3
"""Select CPU/NPU cases and run UT, ST, or UT followed by ST."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from case_registry import load_cases, read_case_tables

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


def run_ut(cases, model):
    selected = [case for case in cases["ut"] if "cpu" in case["devices"] or model in case["devices"]]
    targets = [case["path"] for case in selected]
    if not targets:
        raise ValueError(f"No UT cases for {model}")
    required = max(case["cards"] for case in selected)
    if required:
        import torch_npu

        available = torch_npu.npu.device_count()
        if available < required:
            raise ValueError(f"UT requires {required} NPU cards, only {available} visible")
    return run_command([sys.executable, "-m", "pytest", "-x", *targets])


def run_st(cases, model):
    selected = [case for case in cases["st"] if model in case["devices"]]
    targets = [Path(case["path"]).stem for case in selected]
    if not targets:
        raise ValueError(f"No ST cases/baselines registered for {model}")
    import torch_npu

    available = torch_npu.npu.device_count()
    if available < 8:
        raise ValueError(f"ST requires 8 NPU cards, only {available} visible")
    return run_command(["bash", str(ROOT / "tests/st/st_run.sh"), model, *targets])


def cases_already_checked(revision):
    """Reuse the earlier CI check only for the same commit and clean test files."""
    if not revision:
        return False
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", "tests"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    return (
        head.returncode == 0
        and status.returncode == 0
        and head.stdout.strip() == revision
        and not status.stdout.strip()
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", choices=("ut", "st", "all"))
    parser.add_argument(
        "--check-cases", action="store_true", help="Check the UT/ST tables against files without importing NPU or tests"
    )
    parser.add_argument(
        "--validated-revision", help="Commit already checked by the CPU CI job; mismatches trigger a full check"
    )
    args = parser.parse_args(argv)
    if not args.type and not args.check_cases:
        parser.error("provide --type or --check-cases")
    try:
        # Check-only mode ends here, without detecting NPU or running tests.
        if args.check_cases:
            load_cases(ROOT)
            print("[CI] UT/ST tables match test files and device baselines", flush=True)
            return 0

        # Prepare the case list before running tests.
        if cases_already_checked(args.validated_revision):
            cases = read_case_tables(ROOT)
            print("[CI] Reuse the CPU case check for this revision; read tables only", flush=True)
        else:
            cases = load_cases(ROOT)

        model = get_npu_model()
        if args.type == "ut":
            return run_ut(cases, model)
        if args.type == "st":
            return run_st(cases, model)

        # --type all: run ST only after UT succeeds.
        ut_exit_code = run_ut(cases, model)
        if ut_exit_code != 0:
            return ut_exit_code
        return run_st(cases, model)
    except (ImportError, OSError, RuntimeError, ValueError, SyntaxError) as error:
        print(f"[CI] ERROR: {error}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
