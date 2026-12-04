"""Convert official Qwen4 HF weight layouts for strict Training meta loading."""
import argparse
from pathlib import Path
from shutil import copy2

from transformers import Qwen4MoeForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        raise FileExistsError(f"Choose a new destination: {args.destination}")
    model, report = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.source, dtype="auto", device_map="cpu", use_kernels=False, output_loading_info=True
    )
    if any(report.get(field) for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Unexpected checkpoint layout: {report}")
    model.save_pretrained(args.destination, save_original_format=False, max_shard_size="4GB")
    for asset in args.source.iterdir():
        if asset.is_file() and asset.suffix in {".model", ".json", ".py"} and not (args.destination / asset.name).exists():
            if asset.name != "model.safetensors.index.json":
                copy2(asset, args.destination / asset.name)


if __name__ == "__main__":
    main()
