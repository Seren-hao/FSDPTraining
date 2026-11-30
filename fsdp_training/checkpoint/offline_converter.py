"""Standalone Hugging Face and DCP checkpoint conversion CLI."""

import argparse
from typing import Optional, Sequence

from fsdp_training.checkpoint.convert import build_weight_transform
from fsdp_training.checkpoint.offline_utils import (
    dequantize_hf_sharded,
    hf_to_dcp_sharded,
    merge_dcp_to_hf_sharded,
    quantize_hf_sharded,
)
from fsdp_training.utils.register import ckpt_register, import_plugin


def _build_required_transform(model_id: str, hf_dir: str):
    if model_id not in ckpt_register:
        supported = ", ".join(sorted(ckpt_register))
        raise ValueError(
            f"No weight transform pipeline registered for model_id={model_id!r}. "
            f"Currently registered model ids: {supported}"
        )
    return build_weight_transform(model_id, hf_dir=hf_dir)


def hf_to_dcp(
    model_id: str,
    hf_dir: str,
    dcp_dir: str,
    num_workers: int = 0,
) -> None:
    """Convert a Hugging Face checkpoint to a sharded DCP release checkpoint."""
    transform = _build_required_transform(model_id, hf_dir)
    hf_to_dcp_sharded(
        hf_dir=hf_dir,
        dcp_dir=dcp_dir,
        weight_transform=transform,
        num_workers=num_workers,
    )


def dcp_to_hf(
    model_id: str,
    dcp_dir: str,
    hf_dir: str,
    origin_hf_dir: str,
    to_bf16: bool = False,
    num_workers: int = 0,
    keep_origin_mtp_weights: bool = False,
) -> None:
    """Convert a DCP checkpoint directory to Hugging Face safetensors."""
    transform = _build_required_transform(model_id, origin_hf_dir)
    merge_dcp_to_hf_sharded(
        load_dir=dcp_dir,
        save_dir=hf_dir,
        model_assets_dir=origin_hf_dir,
        weight_transform=transform,
        to_bf16=to_bf16,
        num_workers=num_workers,
        keep_origin_mtp_weights=keep_origin_mtp_weights,
    )


def dequantize(
    model_id: str,
    hf_dir: str,
    save_dir: str,
    num_workers: int = 0,
) -> None:
    """Convert a quantized HF checkpoint into a high-precision HF checkpoint (run before hf_to_dcp)."""
    transform = _build_required_transform(model_id, hf_dir)
    dequantize_hf_sharded(
        hf_dir=hf_dir,
        save_dir=save_dir,
        weight_transform=transform,
        num_workers=num_workers,
    )


def quantize(
    model_id: str,
    hf_dir: str,
    save_dir: str,
    origin_hf_dir: str,
    num_workers: int = 0,
) -> None:
    """Convert a high-precision HF checkpoint back into the quantized format of ``origin_hf_dir``.

    Run after dcp_to_hf. ``origin_hf_dir`` is the original quantized checkpoint;
    it provides the per-weight format, the inference-only scales and the assets.
    """
    transform = _build_required_transform(model_id, origin_hf_dir)
    quantize_hf_sharded(
        hf_dir=hf_dir,
        save_dir=save_dir,
        origin_hf_dir=origin_hf_dir,
        weight_transform=transform,
        num_workers=num_workers,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert checkpoints with an FSDPTraining weight transform pipeline."
    )
    parser.add_argument(
        "command",
        choices=("hf_to_dcp", "dcp_to_hf", "dequantize", "quantize"),
        help=(
            "Conversion direction. dequantize: quantized HF -> high-precision HF; "
            "quantize: high-precision HF -> quantized HF in the format of --origin_hf_dir."
        ),
    )
    parser.add_argument(
        "--model_id",
        required=True,
        help="Registered weight transform pipeline ID.",
    )
    parser.add_argument(
        "--hf_dir",
        required=True,
        help=(
            "HF input for hf_to_dcp, dequantize and quantize; HF output for dcp_to_hf."
        ),
    )
    parser.add_argument(
        "--dcp_dir",
        help="DCP output for hf_to_dcp; DCP checkpoint directory for dcp_to_hf.",
    )
    parser.add_argument(
        "--save_dir",
        help="HF output for dequantize and quantize.",
    )
    parser.add_argument(
        "--origin_hf_dir",
        help=(
            "dcp_to_hf: original HF assets and shard layout (the high-precision checkpoint). "
            "quantize: original quantized HF checkpoint whose format is restored."
        ),
    )
    parser.add_argument(
        "--to_bf16",
        action="store_true",
        help="Convert exported floating-point weights to BF16.",
    )
    parser.add_argument(
        "--keep_origin_mtp_weights",
        action="store_true",
        help="Keep original MTP weights when they are absent from DCP.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help=(
            "Number of shards converted in parallel threads (default: 0, serial). "
            "Each worker holds a whole shard in memory, so peak memory is roughly "
            "max(N, 1) x 4 x the largest shard size; the transform itself runs "
            "under a lock, so N > 0 mainly overlaps I/O. Keep 0 when memory is "
            "limited; 2-4 is usually enough otherwise."
        ),
    )
    parser.add_argument(
        "--plugin",
        nargs="*",
        default=None,
        help="Optional plugin packages to import before selecting a pipeline.",
    )
    return parser


def auto_loading_converter(model_id: str, parser: argparse.ArgumentParser) -> None:
    """Register the selected built-in converter, reporting usage errors via the CLI parser."""
    if model_id in ckpt_register:
        return
    if not model_id.isidentifier():
        parser.error(f"Unregistered model_id={model_id!r}; use --plugin for nonstandard IDs.")
    model_module = f"fsdp_training.models.{model_id}"
    converter_module = f"{model_module}.convert"
    try:
        import_plugin([converter_module], strict=True)
    except ModuleNotFoundError as error:
        if error.name not in (model_module, converter_module):
            raise
        parser.error(
            f"No converter module {converter_module!r}; provide --plugin for an external converter."
        )
    if model_id not in ckpt_register:
        parser.error(
            f"Module {converter_module!r} did not register a weight transform "
            f"for model_id={model_id!r}."
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.num_workers < 0:
        parser.error("--num_workers must be greater than or equal to 0")

    if args.plugin:
        import_plugin(args.plugin)

    auto_loading_converter(args.model_id, parser)

    if args.command in ("dequantize", "quantize"):
        if args.save_dir is None:
            parser.error(f"--save_dir is required for {args.command}")
        if args.command == "dequantize":
            dequantize(
                model_id=args.model_id,
                hf_dir=args.hf_dir,
                save_dir=args.save_dir,
                num_workers=args.num_workers,
            )
            return
        if args.origin_hf_dir is None:
            parser.error("--origin_hf_dir is required for quantize")
        quantize(
            model_id=args.model_id,
            hf_dir=args.hf_dir,
            save_dir=args.save_dir,
            origin_hf_dir=args.origin_hf_dir,
            num_workers=args.num_workers,
        )
        return

    if args.dcp_dir is None:
        parser.error(f"--dcp_dir is required for {args.command}")
    if args.command == "hf_to_dcp":
        hf_to_dcp(
            model_id=args.model_id,
            hf_dir=args.hf_dir,
            dcp_dir=args.dcp_dir,
            num_workers=args.num_workers,
        )
        return

    if args.origin_hf_dir is None:
        parser.error("--origin_hf_dir is required for dcp_to_hf")
    dcp_to_hf(
        model_id=args.model_id,
        dcp_dir=args.dcp_dir,
        hf_dir=args.hf_dir,
        origin_hf_dir=args.origin_hf_dir,
        to_bf16=args.to_bf16,
        keep_origin_mtp_weights=args.keep_origin_mtp_weights,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
