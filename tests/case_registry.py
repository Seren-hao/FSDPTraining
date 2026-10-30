"""Read the UT/ST tables and check registration without importing tests or NPU."""

import ast
import re
from pathlib import PurePosixPath

CATALOG = "tests/TEST_CASES.md"
COLUMNS = ["文件", "运行设备", "NPU 卡数", "测试内容"]
NPU_DEVICES = {"a2", "a3", "a5"}


def read_case_tables(root):
    """Read two Markdown tables; paths are plain repository-relative text."""
    cases = {}
    kind = None
    table_lines = 0
    for line_number, line in enumerate((root / CATALOG).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line == "# UT、ST 用例表":
            continue
        if line in {"## UT", "## ST"}:
            if kind is not None and table_lines < 2:
                raise ValueError(f"{CATALOG}: {kind.upper()} table needs a header and separator")
            kind = line[3:].lower()
            if kind in cases:
                raise ValueError(f"Duplicate {kind.upper()} table in {CATALOG}")
            cases[kind] = []
            table_lines = 0
            continue
        location = f"{CATALOG}:{line_number}"
        if kind is None or not line.startswith("|") or not line.endswith("|"):
            raise ValueError(f"{location}: expected ## UT, ## ST or a table row")
        cells = [cell.strip() for cell in line[1:-1].split("|")]
        if len(cells) != 4:
            raise ValueError(f"{location}: expected four columns: {' / '.join(COLUMNS)}")
        if table_lines == 0:
            if cells != COLUMNS:
                raise ValueError(f"{location}: expected columns: {' / '.join(COLUMNS)}")
        elif table_lines == 1:
            if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                raise ValueError(f"{location}: invalid Markdown table separator")
        else:
            path, devices, cards, description = cells
            if not re.fullmatch(r"[0-8]", cards):
                raise ValueError(f"{location}: NPU card count must be an integer from 0 to 8")
            if not description:
                raise ValueError(f"{location}: test description must not be empty")
            cases[kind].append(
                {
                    "path": path,
                    "devices": [device.strip().lower() for device in devices.split(",")],
                    "cards": int(cards),
                    "description": description,
                }
            )
        table_lines += 1
    if set(cases) != {"ut", "st"} or table_lines < 2:
        raise ValueError(f"{CATALOG} must contain UT and ST tables with headers and separators")
    return cases


def validate_file(path, root, directory):
    """Reject ambiguous paths, missing files and symlinks outside the test directory."""
    relative = PurePosixPath(path)
    if relative.as_posix() != path or ".." in relative.parts or "\\" in path or "::" in path:
        raise ValueError(f"Invalid test file path: {path}")
    target = root / path
    base = root / directory
    if not relative.is_relative_to(directory):
        raise ValueError(f"Test file must be under {directory}/: {path}")
    if not target.is_file() or target.is_symlink() or not target.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Test file missing or outside {directory}/: {path}")
    return relative


def validate_devices(case, allowed):
    devices = case["devices"]
    if not devices or not set(devices) <= allowed or len(devices) != len(set(devices)):
        raise ValueError(f"Invalid devices for {case['path']}: {devices}")


def add_registration(registered, path, kind):
    if path in registered:
        raise ValueError(f"Duplicate {kind} registration: {path}; list devices in one row")
    registered.add(path)


def check_file_sets(registered, discovered, label):
    """Show both missing and stale rows so contributors can fix the table at once."""
    missing = sorted(discovered - registered)
    extra = sorted(registered - discovered)
    errors = []
    if missing:
        errors.append(f"Unregistered {label}: " + ", ".join(missing))
    if extra:
        errors.append(f"Registered {label} not found: " + ", ".join(extra))
    if errors:
        raise ValueError("\n".join(errors) + f"\nUpdate {CATALOG} to match the files, or remove unused files.")


def contains_tests(target):
    tree = ast.parse(target.read_text(encoding="utf-8-sig"), filename=str(target))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            return True
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            return True
    return False


def discover_ut(root):
    """Scan tests/ as well as tests/ut/ so misplaced UT files cannot be skipped."""
    discovered = set()
    for target in sorted((root / "tests").rglob("*.py")):
        relative = target.relative_to(root)
        if relative.parts[1] == "st":
            continue
        if any(part in {"__pycache__", ".pytest_cache"} for part in relative.parts):
            continue
        named_test = target.name.startswith("test_") or target.name.endswith("_test.py")
        if contains_tests(target) or named_test:
            discovered.add(relative.as_posix())
    return discovered


def validate_ut(cases, root):
    """Require one row per UT file and an explicit CPU or NPU requirement."""
    if not cases:
        raise ValueError("UT table must contain at least one file")
    registered = set()
    for case in cases:
        path = case["path"]
        relative = validate_file(path, root, "tests/ut")
        if relative.suffix != ".py" or not (relative.name.startswith("test_") or relative.name.endswith("_test.py")):
            raise ValueError(f"UT filename must match test_*.py or *_test.py: {path}")
        add_registration(registered, path, "UT")
        validate_devices(case, {"cpu"} | NPU_DEVICES)
        if "cpu" in case["devices"]:
            if case["devices"] != ["cpu"] or case["cards"] != 0:
                raise ValueError(f"CPU UT must use CPU only and 0 NPU cards: {path}")
        elif not 1 <= case["cards"] <= 8:
            raise ValueError(f"NPU UT requires 1..8 cards: {path}")
    check_file_sets(registered, discover_ut(root), "UT files")


def discover_files(root, directory, pattern):
    return {target.relative_to(root).as_posix() for target in (root / directory).rglob(pattern)}


def validate_st(cases, root):
    """Match all ST scripts and device baselines to table rows."""
    registered = set()
    expected_baselines = set()
    for case in cases:
        path = case["path"]
        relative = validate_file(path, root, "tests/st/shell_scripts")
        if relative.parent.as_posix() != "tests/st/shell_scripts" or relative.suffix != ".sh":
            raise ValueError(f"ST path must be tests/st/shell_scripts/<name>.sh: {path}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", relative.stem):
            raise ValueError(f"Invalid ST script name: {path}")
        add_registration(registered, path, "ST")
        validate_devices(case, NPU_DEVICES)
        if case["cards"] != 8:
            raise ValueError(f"ST requires 8 NPU cards: {path}")
        for device in case["devices"]:
            baseline = f"tests/st/baseline_results/{device}/{relative.stem}.json"
            if not (root / baseline).is_file():
                raise ValueError(f"ST baseline missing: {baseline}")
            expected_baselines.add(baseline)
    scripts = discover_files(root, "tests/st/shell_scripts", "*.sh")
    check_file_sets(registered, scripts, "ST scripts")
    baselines = discover_files(root, "tests/st/baseline_results", "*.json")
    check_file_sets(expected_baselines, baselines, "ST device baselines")


def load_cases(root):
    cases = read_case_tables(root)
    validate_ut(cases["ut"], root)
    validate_st(cases["st"], root)
    return cases
