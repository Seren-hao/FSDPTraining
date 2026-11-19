# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

"""Estimate LongCat-2.5 online image training FLOPs per global step, excluding MTP."""

import argparse
import math
import sys
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from transformers.image_processing_base import BatchFeature


class _Cost(NamedTuple):
    forward: int
    backward: int
    fa_score_recompute: int


def _matmul(rows, macs_per_row, *, calls=1, gradients=2):
    forward = 2 * rows * macs_per_row * calls
    return _Cost(forward, gradients * forward, 0)


def _attention_core(pairs, heads, qk_width, value_width, *, calls, training, recompute_score):
    score = 2 * calls * pairs * heads * qk_width
    weighted_value = 2 * calls * pairs * heads * value_width
    forward = score + weighted_value
    return _Cost(forward, 2 * forward if training else 0, score if training and recompute_score else 0)


def _over_embedding_flops(config, tokens):
    hidden = config.hidden_size
    neighbors = config.oe_neighbor_num
    splits = config.oe_split_num

    tables = (neighbors - 1) * splits
    return _matmul(tokens, (hidden // tables) * hidden, calls=tables)


def _sparse_mla_pairs(sequence_length, topk):
    ramp = min(sequence_length, topk)
    return ramp * (ramp + 1) // 2 + (sequence_length - ramp) * topk


def _mla_flops(config, tokens, sparse_pairs, blocks):
    hidden = config.hidden_size
    heads = config.num_attention_heads
    q_rank = config.q_lora_rank
    kv_rank = config.kv_lora_rank
    qk_nope = config.qk_nope_head_dim
    qk_rope = config.qk_rope_head_dim
    value = config.v_head_dim

    qk = qk_nope + qk_rope
    projections = (
        hidden * q_rank                            # q_a_proj
        + q_rank * heads * qk                      # q_b_proj
        + hidden * (kv_rank + qk_rope)             # kv_a_proj_with_mqa
        + kv_rank * heads * (qk_nope + value)        # kv_b_proj
        + heads * value * hidden                   # o_proj
    )
    calls = 2 * blocks
    return {
        "decoder.mla.projections": _matmul(tokens, projections, calls=calls),
        "decoder.mla.attention": _attention_core(
            sparse_pairs, heads, qk, value, calls=calls, training=True, recompute_score=False,
        ),
    }


def _indexer_flops(config, tokens, pairs, blocks):
    hidden = config.hidden_size
    heads = config.index_n_heads
    head_width = config.index_head_dim
    q_rank = config.q_lora_rank

    # The two shortcut attentions share selection. The indexer inputs are detached so projections only get dW.
    projections = q_rank * heads * head_width + hidden * head_width + hidden * heads
    return {
        "decoder.indexer.projections": _matmul(tokens, projections, calls=blocks, gradients=1),
        "decoder.indexer.score": _matmul(pairs, heads * head_width, calls=blocks),
    }


def _dense_ffn_flops(config, tokens, blocks):
    hidden = config.hidden_size
    intermediate = config.ffn_hidden_size

    return _matmul(tokens, hidden * intermediate, calls=3 * 2 * blocks)


def _moe_flops(config, tokens, blocks):
    hidden = config.hidden_size
    intermediate = config.expert_ffn_hidden_size
    experts = config.n_routed_experts
    identity_experts = config.zero_expert_num
    topk = config.moe_topk

    # LongCatMoE dispatches every slot, mapping identity slots to expert 0 with zero combine weight.
    return {
        "decoder.moe.router": _matmul(tokens, hidden * (experts + identity_experts), calls=blocks),
        "decoder.moe.experts": _matmul(tokens * topk, hidden * intermediate, calls=3 * blocks),
    }


def _head_flops(config, tokens):
    hidden = config.hidden_size
    vocab_size = config.vocab_size

    return _matmul(tokens, hidden * vocab_size)


def _vision_geometry(grids, merge, window_patches):
    patches = full_pairs = window_pairs = 0
    for temporal, height, width in grids:
        if min(temporal, height, width) < 1 or height % merge or width % merge:
            raise ValueError("Image grids must be positive and H/W must be divisible by spatial_merge_size.")
        patches += temporal * height * width
        full_pairs += temporal * (height * width) ** 2
        # Qwen's windows are formed separately per temporal slice. Do not include edge padding.
        window_h = sum(min(window_patches, height - start) ** 2 for start in range(0, height, window_patches))
        window_w = sum(min(window_patches, width - start) ** 2 for start in range(0, width, window_patches))
        window_pairs += temporal * window_h * window_w
    return patches, full_pairs, window_pairs


def _vit_flops(config, grids, frozen):
    vision = config.visual_config
    if not vision:
        raise ValueError("Online visual mode requires visual_config in the model JSON.")
    hidden = vision["hidden_size"]
    intermediate = vision["intermediate_size"]
    output = vision["out_hidden_size"]
    heads = vision["num_heads"]
    depth = vision["depth"]
    full_indices = vision["fullatt_block_indexes"]
    patch = vision["patch_size"]
    temporal_patch = vision["temporal_patch_size"]
    channels = vision["in_channels"]
    merge = vision["spatial_merge_size"]
    window_pixels = vision["window_size"]

    window_patches = window_pixels // (patch * merge) * merge
    if window_patches < 1 or hidden % heads:
        raise ValueError("ViT window and head sizes must match the patch grid and hidden size.")
    patches, full_pairs, window_pairs = _vision_geometry(grids, merge, window_patches)
    merged_tokens = patches // merge**2
    full_layers = sum(layer in full_indices for layer in range(depth))
    matmul_gradients = 0 if frozen else 2
    merged_width = hidden * merge**2

    costs = {
        # Conv3d uses nonoverlapping patches. pixel_values does not require dInput.
        "vision.vit.patch_conv3d": _matmul(patches, channels * temporal_patch * patch**2 * hidden,
                                          gradients=0 if frozen else 1),
        "vision.vit.attention_projections": _matmul(patches, hidden**2, calls=4 * depth,
                                                  gradients=matmul_gradients),
        "vision.vit.dense_ffn": _matmul(patches, hidden * intermediate, calls=3 * depth, gradients=matmul_gradients),
        "vision.vit.patch_merger": _matmul(merged_tokens, merged_width * (merged_width + output),
                                        gradients=matmul_gradients),
    }
    for kind, pairs, calls in (("full", full_pairs, full_layers), ("window", window_pairs, depth - full_layers)):
        if calls:
            costs[f"vision.vit.{kind}_attention"] = _attention_core(
                pairs, heads, hidden // heads, hidden // heads, calls=calls, training=not frozen, recompute_score=True,
            )
    return costs, merged_tokens


def _rvq_flops(config, tokens, frozen):
    quantizer = config.visual_quantizer_config
    if not quantizer:
        raise ValueError("Online visual mode requires visual_quantizer_config in the model JSON.")
    output = config.visual_config["out_hidden_size"]
    levels = quantizer["depth"]
    codebook_size = quantizer["codebook_size"]
    codebook_dim = quantizer["codebook_dim"]
    quant_conv = quantizer["quant_conv"]

    # FP32 codebook search runs under no_grad even when ViT/RVQ is trainable.
    costs = {"vision.rvq.codebook_search_fp32": _matmul(tokens, codebook_dim * codebook_size, calls=levels,
                                                      gradients=0)}
    if quant_conv:
        # Despite its name, quant_conv is an MLP with two Linear layers.
        costs["vision.rvq.quant_projection"] = _matmul(tokens, output * (output + codebook_dim),
                                                      gradients=0 if frozen else 2)
    return costs


def _visual_bridge_flops(config, bridge_tokens):
    hidden = config.hidden_size
    intermediate = config.visual_config["bridge_intermediate_size"]

    return _matmul(bridge_tokens, hidden * intermediate, calls=3)


def get_mm_inputs(width: int, height: int, visual_config: dict) -> "BatchFeature":
    """Process a representative RGB image with the LongCat training settings."""
    from PIL import Image
    from transformers import Qwen2VLImageProcessor as LongCatImageProcessor

    processor = LongCatImageProcessor(
        size={"shortest_edge": visual_config["min_pixels"], "longest_edge": visual_config["max_pixels"]},
        image_mean=visual_config["image_mean"],
        image_std=visual_config["image_std"],
        patch_size=visual_config["patch_size"],
        temporal_patch_size=visual_config["temporal_patch_size"],
        merge_size=visual_config["spatial_merge_size"],
    )
    return processor([Image.new("RGB", (width, height))], return_tensors="pt")


def _estimate(config, args, image_grids, blocks):
    index_topk = config.index_topk

    tokens = args.gbs * args.seq_length
    dense_pairs = tokens * args.seq_length
    sparse_pairs = args.gbs * _sparse_mla_pairs(args.seq_length, index_topk)
    costs = {
        "over_embedding.projections": _over_embedding_flops(config, tokens),
        "decoder.dense_ffn": _dense_ffn_flops(config, tokens, blocks),
        "lm_head.main": _head_flops(config, tokens),
    }
    costs.update(_mla_flops(config, tokens, sparse_pairs, blocks))
    costs.update(_indexer_flops(config, tokens, dense_pairs, blocks))
    costs.update(_moe_flops(config, tokens, blocks))

    vit, visual_tokens = _vit_flops(config, image_grids, args.freeze_vit)
    if visual_tokens > tokens:
        raise ValueError("Online image placeholders exceed the total decoder input tokens.")
    costs.update(vit)
    costs.update(_rvq_flops(config, visual_tokens, args.freeze_vit))
    costs["vision.bridge"] = _visual_bridge_flops(config, visual_tokens)
    return costs


def _write_costs(costs):
    module_totals = {name: sum(cost) for name, cost in costs.items()}
    lm = {name: value for name, value in module_totals.items() if not name.startswith("vision.")}
    vision = {name: value for name, value in module_totals.items() if name.startswith("vision.")}
    total = sum(module_totals.values())

    rows = []
    for section, modules in (("LM subtotal", lm), ("Vision subtotal", vision)):
        rows.append((section, sum(modules.values())))
        rows.extend((f"  {name}", value) for name, value in modules.items())
    rows.append(("Total", total))

    sys.stdout.write("Theoretical TFLOPs per global step (excludes MTP)\n")
    sys.stdout.write(f"{'Module':<34} {'Total (TFLOPs/step)':>20}\n")
    for name, value in rows:
        sys.stdout.write(f"{name:<34} {value / 1e12:20.6f}\n")
    return total


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf_ckpt_path", required=True, help="Hugging Face checkpoint directory, model ID, or config JSON.")
    parser.add_argument("--gbs", required=True, type=int, help="Global sequence rows per optimizer step.")
    parser.add_argument("--seq-length", required=True, type=int, help="Unpadded decoder sequence length per sample.")
    parser.add_argument("--width", required=True, type=int, help="Input image width in pixels, before preprocessing.")
    parser.add_argument("--height", required=True, type=int, help="Input image height in pixels, before preprocessing.")
    parser.add_argument("--image_num", type=int, default=1, help="Number of same-size images per sequence (default: 1).")
    parser.add_argument("--freeze-vit", action="store_true", help="Count ViT and RVQ forward only.")
    parser.add_argument("--reference-indexer-kl", action="store_true",
                        help="Compatibility flag for callers using the reference Indexer KL option.")
    parser.add_argument("--n_npu", type=int, help="Total number of NPUs used for the global step.")
    parser.add_argument("--latency", type=float, help="End-to-end latency of one optimizer step in seconds.")
    parser.add_argument("--hardware_flops", type=float, help="Dense peak FLOP/s per NPU, e.g. 1000e12 for 1000 TFLOP/s.")
    args = parser.parse_args()
    if min(args.gbs, args.seq_length, args.width, args.height, args.image_num) < 1:
        parser.error("--gbs, --seq-length, --width, --height and --image_num must be positive.")
    if (args.n_npu is None) != (args.latency is None):
        parser.error("--n_npu and --latency must be supplied together.")
    if args.n_npu is not None and args.n_npu < 1:
        parser.error("--n_npu must be positive.")
    if args.latency is not None and (not math.isfinite(args.latency) or args.latency <= 0):
        parser.error("--latency must be finite and positive.")
    if args.hardware_flops is not None:
        if not math.isfinite(args.hardware_flops) or args.hardware_flops <= 0:
            parser.error("--hardware_flops must be finite and positive.")
        if args.n_npu is None:
            parser.error("--hardware_flops requires --n_npu and --latency.")
    return parser, args


def main() -> None:
    """Display the per-module FLOPs and optional MFU estimate."""
    parser, args = _parse_args()
    try:
        from transformers import PretrainedConfig

        config = PretrainedConfig.from_pretrained(args.hf_ckpt_path)
        blocks = config.num_layers
        visual_config = config.visual_config
        if not visual_config:
            raise ValueError("The checkpoint configuration must include LongCat visual_config.")
        mm_inputs = get_mm_inputs(args.width, args.height, visual_config)
        image_grids = mm_inputs["image_grid_thw"].tolist() * (args.gbs * args.image_num)
        costs = _estimate(config, args, image_grids, blocks)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(f"Shortcut blocks: {blocks}\n")
    total_flops = _write_costs(costs)
    if args.n_npu is not None:
        average_flops = total_flops / (args.n_npu * args.latency)
        sys.stdout.write(f"Average throughput per NPU: {average_flops / 1e12:.6f} TFLOP/s\n")
        if args.hardware_flops is not None:
            sys.stdout.write(f"MFU: {100 * average_flops / args.hardware_flops:.2f}%\n")


if __name__ == "__main__":
    main()


'''
python fsdp_training/tools/flops_tool/flops_longcat25.py \
    --hf_ckpt_path /mnt/weight/meituan-longcat/LongCat-2.5 \
    --gbs 8 \
    --seq-length 4096 \
    --image_num 1 \
    --width 1024 \
    --height 1024 \
    --n_npu 8
'''
