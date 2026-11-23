#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Precompute FLUX.3 Image Klein text embeddings and VAE latents."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKLFlux2
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


TEXT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
PAD_MULTIPLE = 80
MAX_SEQUENCE_LENGTH = 8192


def _patchify(latents: torch.Tensor) -> torch.Tensor:
    """Convert VAE latents to the 2x2-packed FLUX.3 token layout."""
    batch, channels, height, width = latents.shape
    latents = latents.view(batch, channels, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(batch, channels * 4, height // 2, width // 2)


def _image_ids(height: int, width: int, rope_scale: float = 0.5, layer: int = 0) -> torch.Tensor:
    """Build the (t, h, w, l) position ids for an image token grid."""
    ids = torch.cartesian_prod(
        torch.arange(1),
        torch.arange(height),
        torch.arange(width),
        torch.tensor([layer]),
    ).float()
    ids[:, 1:3] *= rope_scale
    return ids


def _text_ids(length: int) -> torch.Tensor:
    """Build the (t, h, w, l) position ids for a text token window."""
    positions = torch.arange(length)
    return torch.stack(
        (torch.zeros_like(positions), torch.zeros_like(positions), torch.zeros_like(positions), positions),
        dim=-1,
    )


def _load_image(path: Path, resolution: int) -> torch.Tensor:
    """Load an RGB image and normalize it to [-1, 1]."""
    image = Image.open(path).convert("RGB").resize((resolution, resolution), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def _encode_text(
    text_encoder: Qwen3VLForConditionalGeneration,
    processor,
    prompt: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode one prompt into the stacked eight-layer Qwen3-VL feature."""
    text = processor.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    tokenizer = processor.tokenizer
    real_length = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQUENCE_LENGTH,
    )["input_ids"].shape[1]
    padded_length = min(math.ceil(real_length / PAD_MULTIPLE) * PAD_MULTIPLE, MAX_SEQUENCE_LENGTH)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        padding_side="right",
        truncation=True,
        max_length=padded_length,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    positions = (attention_mask.long().cumsum(-1) - 1).masked_fill(attention_mask == 0, 1)
    position_ids = positions[None].expand(4, -1, -1)
    with torch.no_grad():
        output = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )
    hidden = torch.stack([output.hidden_states[index] for index in TEXT_LAYERS], dim=1)
    prompt_embeds = hidden.permute(0, 2, 1, 3).reshape(1, padded_length, -1)[0]
    return prompt_embeds.to(dtype).cpu(), _text_ids(padded_length)


def _encode_image(
    vae: AutoencoderKLFlux2,
    image: torch.Tensor,
    device: torch.device,
    layer: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode one image into normalized packed latent tokens."""
    image = image.to(device=device, dtype=vae.dtype)
    with torch.no_grad():
        latents = vae.encode(image).latent_dist.mode()
    latents = _patchify(latents)
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=vae.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
        device=device, dtype=vae.dtype
    )
    latents = (latents - mean) / std
    height, width = latents.shape[-2:]
    tokens = latents.flatten(2).transpose(1, 2)[0]
    return tokens.to(dtype).cpu(), _image_ids(height, width, layer=layer)


def _load_processor(text_dir: Path):
    """Load the Qwen3-VL processor with right padding for fixed-length cache entries."""
    processor = AutoProcessor.from_pretrained(text_dir)
    processor.tokenizer.padding_side = "right"
    return processor


def parse_args() -> argparse.Namespace:
    """Parse command-line paths and smoke-test options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp32"),
        default="bf16",
        help="Cache dtype. Use fp32 to compare against a float32 reference run.",
    )
    parser.add_argument("--device", default="npu:0")
    parser.add_argument(
        "--with-image-cond",
        action="store_true",
        help="Also encode each image as a reference-image condition (for the image-to-image branch).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the offline text and VAE encoders over an image directory."""
    args = parse_args()
    device = torch.device(args.device)
    text_dir = args.model_root / "text_encoder"
    vae_dir = args.model_root / "vae"

    cache_dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    processor = _load_processor(text_dir)
    try:
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            text_dir,
            dtype=cache_dtype,
        )
    except TypeError:
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            text_dir,
            torch_dtype=cache_dtype,
        )
    text_encoder.to(device).eval()
    vae = AutoencoderKLFlux2.from_pretrained(vae_dir, torch_dtype=cache_dtype).to(device).eval()

    image_paths = sorted(
        path
        for path in args.image_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if args.max_samples > 0:
        image_paths = image_paths[: args.max_samples]
    if not image_paths:
        raise ValueError(f"No images found under {args.image_dir}.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, image_path in enumerate(image_paths):
        caption_path = image_path.with_suffix(".txt")
        caption = (
            caption_path.read_text(encoding="utf-8").strip()
            if caption_path.is_file()
            else f"A high quality image of {image_path.stem.replace('_', ' ')}."
        )
        prompt_embeds, txt_ids = _encode_text(text_encoder, processor, caption, device, cache_dtype)
        image = _load_image(image_path, args.resolution)
        latents, img_ids = _encode_image(vae, image, device, dtype=cache_dtype)
        sample = {
            "latents": latents,
            "img_ids": img_ids,
            "prompt_embeds": prompt_embeds,
            "txt_ids": txt_ids,
        }
        if args.with_image_cond:
            cond_latents, cond_ids = _encode_image(vae, image, device, layer=-1, dtype=cache_dtype)
            sample["image_cond_latents"] = cond_latents
            sample["image_cond_ids"] = cond_ids
        torch.save(sample, args.output_dir / f"{index:04d}.pt")
        entry = {
            "file": f"{index:04d}.pt",
            "image": image_path.name,
            "caption": caption,
            "image_tokens": int(latents.shape[0]),
            "text_tokens": int(prompt_embeds.shape[0]),
        }
        if args.with_image_cond:
            entry["image_cond_tokens"] = int(sample["image_cond_latents"].shape[0])
        manifest.append(entry)
        print(f"[{index + 1}/{len(image_paths)}] {image_path.name}: {caption}")

    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
