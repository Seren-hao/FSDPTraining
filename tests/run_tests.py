#!/usr/bin/env python3
"""Select CPU/NPU cases and run UT, ST, or UT followed by ST."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOC_IMAGE_SUFFIXES = {
    ".md",
    ".rst",
    ".pdf",
    ".doc",
    ".docx",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".bmp",
    ".ico",
}


def skip_ci(modify_file):
    """Only a known, non-empty list of documentation/images can skip tests."""
    try:
        files = [line.strip() for line in modify_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, UnicodeError) as error:
        print(f"[CI] Cannot read changed files; run tests: {error}", flush=True)
        return False
    print(f"[CI] Changed files: {files}", flush=True)
    return bool(files) and all(Path(file).suffix.lower() in DOC_IMAGE_SUFFIXES for file in files)


def get_npu_model():
    # Keep this import after the documentation-only skip decision.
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


def load_cases():
    cases = yaml.safe_load((ROOT / "tests/test_cases.yaml").read_text(encoding="utf-8"))
    if not isinstance(cases, dict) or set(cases) != {"ut", "st"}:
        raise ValueError("test_cases.yaml must contain ut and st mappings")
    for kind, groups in cases.items():
        allowed = {"cpu", "a2", "a3", "a5"} if kind == "ut" else {"a2", "a3", "a5"}
        if not isinstance(groups, dict) or set(groups) - allowed:
            raise ValueError(f"Invalid device groups for {kind}")
        for targets in groups.values():
            if not isinstance(targets, list) or not all(
                isinstance(target, str) and target.strip() for target in targets
            ):
                raise ValueError(f"{kind} targets must be a list of non-empty strings")
    return cases


def run_command(command):
    print(f"[CI] Run: {shlex.join(command)}", flush=True)
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def run_ut(cases, model):
    targets = list(dict.fromkeys(cases["ut"].get("cpu", []) + cases["ut"].get(model, [])))
    if not targets:
        raise ValueError(f"No UT cases for {model}")
    return run_command([sys.executable, "-m", "pytest", "-x", *targets])


def run_st(cases, model):
    targets = list(dict.fromkeys(cases["st"].get(model, [])))
    if not targets:
        raise ValueError(f"No ST cases/baselines registered for {model}")
    return run_command(["bash", str(ROOT / "tests/st/st_run.sh"), model, *targets])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", required=True, choices=("ut", "st", "all"))
    parser.add_argument("--modify-file", type=Path, default=ROOT.parent / "modify.txt")
    args = parser.parse_args(argv)
    if skip_ci(args.modify_file):
        print("[CI] Documentation/images only; skip UT and ST", flush=True)
        return 0
    try:
        model = get_npu_model()
        cases = load_cases()
        if args.type in ("ut", "all"):
            code = run_ut(cases, model)
            if code:
                return code
        if args.type in ("st", "all"):
            return run_st(cases, model)
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        print(f"[CI] ERROR: {error}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
