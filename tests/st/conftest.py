"""MindSpeed-MM style ST command-line options."""

import pytest

from tests.st.acquire_json import load_baseline, transfer_logs_as_json, validate_steps


def pytest_addoption(parser):
    parser.addoption("--baseline-json", help="Device-specific baseline JSON")
    parser.addoption("--generate-log", help="Training output log")
    parser.addoption("--generate-json", help="Parsed training metrics JSON")


@pytest.fixture(scope="module")
def st_results(request):
    paths = [request.config.getoption(option) for option in ("--baseline-json", "--generate-log", "--generate-json")]
    if not all(paths):
        raise pytest.UsageError("ST comparison requires --baseline-json, --generate-log and --generate-json")
    baseline = load_baseline(paths[0])
    actual = transfer_logs_as_json(paths[1], paths[2])
    validate_steps(actual, len(baseline["time"]))
    return baseline, actual
