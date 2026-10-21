"""Parse FSDPTraining logs and compare the three ST metrics, without torch."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|nan|inf(?:inity)?)"
STEP = re.compile(r"\biteration\s+(\d+)\s*/\s*(\d+)\s*\|", re.I)
MEMORY = re.compile(
    rf"\[Rank\s+(\d+)\].*?memory \(MB\)\s*\|\s*allocated:\s*({NUMBER})" rf"\s*\|\s*max allocated:\s*({NUMBER})",
    re.I,
)


def number(value):
    value = float(value)
    # JSON null keeps disabled NaN/Inf metrics serializable; enabled checks reject it.
    return value if math.isfinite(value) else None


def parse_log(text):
    result = {"steps": [], "totals": [], "time": [], "loss": [], "memo info": []}
    memory = {}
    for line in text.splitlines():
        step = STEP.search(line)
        if step:
            result["steps"].append(int(step[1]))
            result["totals"].append(int(step[2]))
            for key, labels in (
                ("time", [r"elapsed time per iteration \(ms\)"]),
                ("loss", ["loss", "lm loss"]),
            ):
                value = None
                for label in labels:
                    match = re.search(rf"\|\s*{label}:\s*({NUMBER})(?=\s*(?:\||$))", line, re.I)
                    if match:
                        value = number(match[1])
                        break
                result[key].append(value)
        match = MEMORY.search(line)
        if match:
            rank = int(match[1])
            memory[rank] = {
                "rank": rank,
                "allocated memory": number(match[2]),
                "max allocated memory": number(match[3]),
            }
    result["memo info"] = [memory[rank] for rank in sorted(memory)]
    return result


def transfer_logs_as_json(log_file, output_json_file):
    result = parse_log(Path(log_file).read_text(encoding="utf-8", errors="replace"))
    Path(output_json_file).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def read_json(file):
    result = json.loads(Path(file).read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {file}")
    return result


def finite_values(values, name, count=None, positive=False):
    if not isinstance(values, list) or not values or (count is not None and len(values) != count):
        raise ValueError(f"{name}: missing values or wrong length (expected {count})")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name}: values must be finite numbers")
        if positive and value <= 0:
            raise ValueError(f"{name}: values must be positive")
    return values


def compare_time(expected, actual, warm_up=2, rtol=0.05):
    finite_values(expected, "baseline time", positive=True)
    finite_values(actual, "actual time", len(expected), positive=True)
    if isinstance(warm_up, bool) or not isinstance(warm_up, int) or not 0 <= warm_up < len(expected):
        raise ValueError("warm_up must be a non-negative integer smaller than the sample count")
    baseline_mean, actual_mean = mean(expected[warm_up:]), mean(actual[warm_up:])
    limit = baseline_mean * (1 + rtol)
    if actual_mean > limit:
        raise AssertionError(
            f"Time regression: {actual_mean:.6f} ms > {limit:.6f} ms "
            f"(baseline {baseline_mean:.6f} ms, warm_up={warm_up})"
        )
    return {"baseline_mean_ms": baseline_mean, "actual_mean_ms": actual_mean, "limit_ms": limit, "warm_up": warm_up}


def load_baseline(file, device_model=None):
    file = Path(file)
    model = device_model or file.parent.name
    baseline = read_json(file)
    metadata = baseline.get("_meta", {})
    if (
        model not in {"a2", "a3", "a5"}
        or file.parent.name != model
        or not isinstance(metadata, dict)
        or ("device_model" in metadata and metadata["device_model"] != model)
    ):
        raise ValueError(f"Baseline directory and optional _meta.device_model must match {model}")
    compare_time(baseline.get("time"), baseline.get("time"), baseline.get("warm_up", 2))
    if metadata.get("status") == "copied_reference":
        print("[ST] MM reference baseline; not measured in FSDPTraining on this device", flush=True)
    return baseline


def validate_steps(actual, expected_count):
    if (
        actual.get("steps") != list(range(1, expected_count + 1))
        or actual.get("totals") != [expected_count] * expected_count
    ):
        raise ValueError(f"Training must log exactly steps 1..{expected_count}, without duplicates")


def compare_loss(expected, actual, rtol=0.01):
    finite_values(expected, "baseline loss")
    finite_values(actual, "actual loss", len(expected))
    for step, (reference, value) in enumerate(zip(expected, actual), start=1):
        if abs(value - reference) > abs(reference) * rtol:
            raise AssertionError(f"Loss step {step}: {value} differs from {reference} by more than {rtol:.0%}")


def memory_by_rank(records, name):
    if not isinstance(records, list) or not records:
        raise ValueError(f"{name}: missing memory records")
    result = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{name}: invalid memory record")
        rank = record.get("rank")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0 or rank in result:
            raise ValueError(f"{name}: invalid or duplicate rank {rank}")
        values = finite_values([record.get(key) for key in ("allocated memory", "max allocated memory")], name)
        if any(value < 0 for value in values):
            raise ValueError(f"{name}: negative memory")
        result[rank] = record
    return result


def compare_memory(expected, actual, rtol=0.1):
    expected = memory_by_rank(expected, "baseline memory")
    actual = memory_by_rank(actual, "actual memory")
    if expected.keys() != actual.keys():
        raise ValueError("Memory rank sets differ between baseline and actual")
    for rank, record in expected.items():
        for key in ("allocated memory", "max allocated memory"):
            if actual[rank][key] > record[key] * (1 + rtol):
                raise AssertionError(f"Memory regression: rank {rank} {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate the device baseline before launching ST")
    parser.add_argument("--baseline-json", required=True)
    parser.add_argument("--device-model", required=True, choices=("a2", "a3", "a5"))
    args = parser.parse_args()
    load_baseline(args.baseline_json, args.device_model)
