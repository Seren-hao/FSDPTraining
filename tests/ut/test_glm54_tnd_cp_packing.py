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
"""Pure-CPU unit tests for GLM54 packed-TND KV-AllGather CP and LLaMA-Factory (lf) compatibility."""

from __future__ import annotations

from contextlib import contextmanager
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("transformers.models.glm_loop.configuration_glm_loop")
pytest.importorskip("fsdp_turbo.models.glm.glm54")

from transformers.models.glm_loop.configuration_glm_loop import GlmLoopConfig

from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import (
    install_tnd_context_parallel,
    shifted_targets,
)
from fsdp_turbo.distributed.context_parallel.loss import cp_chunk_lm_loss
from fsdp_turbo.memory.chunk_loss.chunk_loss import calculate_lm_loss, chunk_loss
from fsdp_turbo.models.glm.glm54 import Glm54ForConditionalGeneration, split_glm54_tnd_batch
from fsdp_turbo.models.glm.glm54.context_parallel import (
    build_local_vision_plan,
    compute_packed_3d_position_ids,
)
from fsdp_training.data.datasets.lf.func_utils.collator import MultiModalDataCollatorForSeq2Seq
import fsdp_training.data.datasets.lf.registery.templates  # noqa: F401
from fsdp_training.data.datasets.lf.registery import template_register as TEMPLATES


@contextmanager
def _single_rank_gloo():
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        yield dist.new_group(ranks=[0])
    finally:
        dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_tiny_glm54_config(indexer_loss_coeff: float = 0.1) -> GlmLoopConfig:
    cfg = GlmLoopConfig(
        image_token_id=90,
        image_start_token_id=91,
        image_end_token_id=92,
        video_token_id=93,
        video_start_token_id=94,
        video_end_token_id=95,
        pad_token_id=0,
        vocab_size=128,
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 4,
            "loop_prelude_layers": 1,
            "loop_layers": 2,
            "loop_cycles": 2,
            "loop_coda_layers": 1,
            "loop_swa_window": 4,
            "first_k_dense_replace": 1,
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "layer_types": ["indexed_attention"] * 4,
            "indexer_types": ["full", "full", "shared", "full"],
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "q_lora_rank": 16,
            "kv_lora_rank": 16,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 8,
            "v_head_dim": 8,
            "head_dim": 8,
            "index_n_heads": 2,
            "index_head_dim": 16,
            "index_topk": 8,
            "indexer_rope_interleave": True,
            "rope_interleave": True,
            "position_embedding_type": "mrope-interleave",
            "rope_parameters": {
                "mrope_section": [1, 1, 2],
                "partial_rotary_factor": 1.0,
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
            "max_position_embeddings": 128,
            "use_cache": False,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "projection_intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "image_size": 28,
            "in_channels": 3,
            "attention_bias": True,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
        },
    )
    cfg.text_config.indexer_loss_coeff = float(indexer_loss_coeff)
    return cfg


def _make_doc(
    seed: int,
    length: int,
    img_offset: int,
    n_img_tokens: int = 4,
    grid_h: int = 4,
    grid_w: int = 4,
    image_token_id: int = 90,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, 80, (length,), generator=g, dtype=torch.long)
    mm = torch.zeros(length, dtype=torch.long)
    labels = ids.clone()
    ids[img_offset : img_offset + n_img_tokens] = image_token_id
    mm[img_offset : img_offset + n_img_tokens] = 1
    labels[: img_offset + n_img_tokens] = -100
    n_patches = grid_h * grid_w
    pixel_values = torch.randn(n_patches, 3 * 2 * 14 * 14, generator=g, dtype=torch.float32) * 0.1
    image_grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    return {
        "input_ids": ids,
        "labels": labels,
        "mm_token_type_ids": mm,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
    }


def _pack_docs(docs: list[dict[str, torch.Tensor]]) -> dict[str, object]:
    lengths = [int(d["input_ids"].numel()) for d in docs]
    return {
        "input_ids": torch.cat([d["input_ids"] for d in docs], dim=0).unsqueeze(0),
        "labels": torch.cat([d["labels"] for d in docs], dim=0).unsqueeze(0),
        "mm_token_type_ids": torch.cat([d["mm_token_type_ids"] for d in docs], dim=0).unsqueeze(0),
        "pixel_values": torch.cat([d["pixel_values"] for d in docs], dim=0),
        "image_grid_thw": torch.cat([d["image_grid_thw"] for d in docs], dim=0),
        "sfa_layout": "TND",
        "actual_seq_len": torch.tensor(lengths, dtype=torch.int32).cumsum(0),
    }


def _pack_docs_lf(
    docs: list[dict[str, torch.Tensor]],
    pad_len: int = 0,
) -> dict[str, object]:
    """Build a batch following LLaMA-Factory MultiModalDataCollatorForSeq2Seq output contract."""
    lengths = [int(d["input_ids"].numel()) for d in docs]
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    input_ids = torch.cat([d["input_ids"] for d in docs], dim=0)
    labels = torch.cat([d["labels"] for d in docs], dim=0)
    attn_mask = torch.ones_like(input_ids)
    if pad_len > 0:
        input_ids = torch.cat([input_ids, torch.zeros(pad_len, dtype=torch.long)], dim=0)
        labels = torch.cat([labels, torch.full((pad_len,), -100, dtype=torch.long)], dim=0)
        attn_mask = torch.cat([attn_mask, torch.zeros(pad_len, dtype=torch.long)], dim=0)
        # Mirror lf collator.py:214 folding right-padding into cu_seqlens[-1]
        cu[-1] += pad_len
    return {
        "input_ids": input_ids.unsqueeze(0),
        "labels": labels.unsqueeze(0),
        "attention_mask": attn_mask.unsqueeze(0),
        "cu_seqlens": torch.tensor([cu], dtype=torch.int32),
        "pixel_values": torch.cat([d["pixel_values"] for d in docs], dim=0),
        "image_grid_thw": torch.cat([d["image_grid_thw"] for d in docs], dim=0),
        "rope_deltas": torch.zeros((1, 1), dtype=torch.long),
    }


def test_packed_3d_mrope_and_cross_boundary_vision_plan():
    torch.manual_seed(0)
    cfg = _make_tiny_glm54_config()
    model = Glm54ForConditionalGeneration(cfg).eval()
    doc0 = _make_doc(1, length=12, img_offset=4, n_img_tokens=4)  # image tokens at [4, 5, 6, 7]
    doc1 = _make_doc(2, length=10, img_offset=1, n_img_tokens=4)  # image tokens at [13, 14, 15, 16]
    packed = _pack_docs([doc0, doc1])

    # Per-document 3D MRoPE must match standalone get_rope_index bit-for-bit
    pos_packed = compute_packed_3d_position_ids(
        model.model,
        packed["input_ids"],
        [0, 12, 22],
        mm_token_type_ids=packed["mm_token_type_ids"],
        image_grid_thw=packed["image_grid_thw"],
    )
    # Omitting mm_token_type_ids (lf collator contract) must infer identical 3D MRoPE
    pos_inferred = compute_packed_3d_position_ids(
        model.model,
        packed["input_ids"],
        [0, 12, 22],
        mm_token_type_ids=None,
        image_grid_thw=packed["image_grid_thw"],
    )
    pos0, _ = model.model.get_rope_index(
        doc0["input_ids"].unsqueeze(0), doc0["mm_token_type_ids"].unsqueeze(0), image_grid_thw=doc0["image_grid_thw"]
    )
    pos1, _ = model.model.get_rope_index(
        doc1["input_ids"].unsqueeze(0), doc1["mm_token_type_ids"].unsqueeze(0), image_grid_thw=doc1["image_grid_thw"]
    )
    expected = torch.cat([pos0, pos1], dim=-1)
    assert torch.equal(pos_packed, expected)
    assert torch.equal(pos_inferred, expected)

    # Split right across the middle of doc0's image [4,5,6,7] at cut=6, plus an image-free tail [18, 22)
    plan_a = build_local_vision_plan(
        packed["input_ids"], 90, 2, packed["pixel_values"], packed["image_grid_thw"], local_start=0, local_end=6
    )
    plan_b = build_local_vision_plan(
        packed["input_ids"], 90, 2, packed["pixel_values"], packed["image_grid_thw"], local_start=6, local_end=18
    )
    plan_c = build_local_vision_plan(
        packed["input_ids"], 90, 2, packed["pixel_values"], packed["image_grid_thw"], local_start=18, local_end=22
    )
    assert len(plan_a.items) == 1 and plan_a.items[0].local_feature_rows.tolist() == [0, 1]
    assert len(plan_b.items) == 2 and plan_b.items[0].local_feature_rows.tolist() == [2, 3]
    assert len(plan_c.items) == 0 and plan_c.dummy_pixel_values is not None


def test_tnd_single_doc_matches_bsnd_and_doc_isolation():
    torch.manual_seed(7)
    cfg = _make_tiny_glm54_config(indexer_loss_coeff=0.1)
    model_bsnd = Glm54ForConditionalGeneration(cfg).train()
    model_tnd = Glm54ForConditionalGeneration(cfg).train()
    model_tnd.load_state_dict(model_bsnd.state_dict())

    with _single_rank_gloo() as cp1_group:
        install_tnd_context_parallel(model_tnd, cp1_group, SimpleNamespace(tnd_exchange_style="full_prefix"))
        model_tnd.register_forward_pre_hook(
            lambda m, args, kw: (args, split_glm54_tnd_batch(m, kw) or kw), with_kwargs=True
        )

        doc0 = _make_doc(11, length=14, img_offset=2, n_img_tokens=4)
        bsnd_in = {
            "input_ids": doc0["input_ids"].unsqueeze(0),
            "labels": doc0["labels"].unsqueeze(0),
            "mm_token_type_ids": doc0["mm_token_type_ids"].unsqueeze(0),
            "pixel_values": doc0["pixel_values"],
            "image_grid_thw": doc0["image_grid_thw"],
        }
        tnd_in = _pack_docs([doc0])

        out_bsnd = model_bsnd(**bsnd_in)
        out_bsnd.loss.backward()
        out_tnd = model_tnd(**tnd_in)
        out_tnd.loss.backward()

        assert torch.allclose(out_tnd.loss, out_bsnd.loss, atol=1e-5, rtol=1e-4), (out_tnd.loss, out_bsnd.loss)
        assert torch.allclose(out_tnd.indexer_loss, out_bsnd.indexer_loss, atol=1e-5, rtol=1e-4)
        for (n, p_b), (_, p_t) in zip(model_bsnd.named_parameters(), model_tnd.named_parameters()):
            if p_b.grad is None:
                assert p_t.grad is None, f"grad presence mismatch on {n}"
            else:
                assert p_t.grad is not None, f"missing grad on {n}"
                err = (p_t.grad - p_b.grad).abs().max().item()
                assert err < 1e-4, f"grad mismatch on {n}: max_abs={err}"

        # BSND without mm_token_type_ids + with collator rope_deltas must match BSND exactly
        with torch.no_grad():
            bsnd_lf_in = {
                "input_ids": doc0["input_ids"].unsqueeze(0),
                "labels": doc0["labels"].unsqueeze(0),
                "pixel_values": doc0["pixel_values"],
                "image_grid_thw": doc0["image_grid_thw"],
                "rope_deltas": torch.zeros((1, 1), dtype=torch.long),
            }
            out_bsnd_lf = model_bsnd(**bsnd_lf_in)
            assert torch.allclose(out_bsnd_lf.logits, out_bsnd.logits.detach(), atol=1e-6, rtol=1e-6)

        # Document isolation: changing doc1 must not change doc0 logits at all
        doc1a = _make_doc(21, length=10, img_offset=1, n_img_tokens=4)
        doc1b = _make_doc(99, length=10, img_offset=1, n_img_tokens=4)
        with torch.no_grad():
            logits_a = model_tnd(**_pack_docs([doc0, doc1a])).logits[:, :14]
            logits_b = model_tnd(**_pack_docs([doc0, doc1b])).logits[:, :14]
        assert torch.allclose(logits_a, logits_b, atol=1e-6, rtol=1e-6)


def test_lf_cu_seqlens_infer_mm_types_and_trailing_pad_isolation():
    """Verify Turbo GLM54 consumes lf cu_seqlens natively, infers mm_token_type_ids, and isolates right padding."""
    torch.manual_seed(19)
    cfg = _make_tiny_glm54_config(indexer_loss_coeff=0.1)
    model = Glm54ForConditionalGeneration(cfg).eval()

    with _single_rank_gloo() as cp1_group:
        install_tnd_context_parallel(model, cp1_group, SimpleNamespace(tnd_exchange_style="full_prefix"))
        model.register_forward_pre_hook(
            lambda m, args, kw: (args, split_glm54_tnd_batch(m, kw) or kw), with_kwargs=True
        )

        doc0 = _make_doc(41, length=12, img_offset=3, n_img_tokens=4)
        doc1 = _make_doc(42, length=8, img_offset=1, n_img_tokens=4)

        # Reference unpadded native TND batch
        ref_batch = _pack_docs([doc0, doc1])
        # lf batch with 4 trailing right-padding tokens folded into cu_seqlens[-1] and no mm_token_type_ids/sfa_layout
        lf_padded = _pack_docs_lf([doc0, doc1], pad_len=4)
        # Deliberately pass a corrupted 3D position_ids to ensure Turbo recomputes authoritative per-doc 3D MRoPE
        lf_padded["position_ids"] = torch.full((3, 1, 24), 99, dtype=torch.long)

        sliced = split_glm54_tnd_batch(model, lf_padded)
        assert sliced is not None
        assert "cu_seqlens" not in sliced and "rope_deltas" not in sliced and "sfa_layout" not in sliced
        assert sliced["mm_token_type_ids"] is not None
        assert list(model.tnd_context_parallel.plan.cu_ends) == [0, 12, 20, 24]
        assert model.tnd_context_parallel.shared["tnd_valid_end"] == 20

        with torch.no_grad():
            ref_out = model(**ref_batch)
            lf_out = model(**lf_padded)

        # Real document logits [0:20] and LM loss (padding labels=-100) must match unpadded reference bit-for-bit
        assert torch.allclose(lf_out.logits[:, :20], ref_out.logits, atol=1e-6, rtol=1e-6)
        assert torch.allclose(lf_out.loss, ref_out.loss, atol=1e-6, rtol=1e-6)


class _DummyGlmTokenizer:
    """Minimal right-padding tokenizer stub compatible with MultiModalDataCollatorForSeq2Seq."""

    padding_side = "right"
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        tokens = [("<|begin_of_image|>", 91), ("<|end_of_image|>", 92), ("<|image|>", 90)]
        while i < len(text):
            matched = False
            for tok, tid in tokens:
                if text.startswith(tok, i):
                    out.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                out.append(10)
                i += 1
        return out

    def pad(self, features, padding=True, max_length=None, pad_to_multiple_of=None, return_tensors="pt"):
        seq_len = max(len(f["input_ids"]) for f in features)
        if pad_to_multiple_of is not None and seq_len % pad_to_multiple_of != 0:
            seq_len = ((seq_len // pad_to_multiple_of) + 1) * pad_to_multiple_of
        padded = {}
        for key in features[0]:
            rows = []
            for f in features:
                vals = list(f[key])
                pad_val = self.pad_token_id if key == "input_ids" else 0
                rows.append(vals + [pad_val] * (seq_len - len(vals)))
            padded[key] = torch.tensor(rows, dtype=torch.long)
        return padded


class _DummyGlmImageProcessor:
    merge_size = 2

    def __call__(self, images, return_tensors="pt"):
        n = len(images)
        return {
            "pixel_values": torch.full((n * 16, 3 * 2 * 14 * 14), 0.05, dtype=torch.float32),
            "image_grid_thw": torch.tensor([[1, 4, 4]] * n, dtype=torch.long),
        }


def test_lf_collator_end_to_end_bsnd_packed_and_text_only_keepalive():
    """End-to-end test using the real lf MultiModalDataCollatorForSeq2Seq + template='glm5_next' with GLM54."""
    torch.manual_seed(29)
    cfg = _make_tiny_glm54_config(indexer_loss_coeff=0.1)
    model = Glm54ForConditionalGeneration(cfg).train()
    tokenizer = _DummyGlmTokenizer()
    processor = SimpleNamespace(
        image_processor=_DummyGlmImageProcessor(),
        video_processor=object(),
        image_max_pixels=256 * 256,
        image_min_pixels=32 * 32,
    )
    template = TEMPLATES["glm5_next"]
    collator = MultiModalDataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        template=template,
        processor=processor,
        model=model,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    from PIL import Image

    img1 = Image.new("RGB", (56, 56), color=(10, 20, 30))
    img2 = Image.new("RGB", (56, 56), color=(40, 50, 60))

    # Case A: BSND single multimodal sample via real lf collator
    bsnd_feat = {
        "input_ids": [91, 90, 90, 90, 90, 92, 11, 12, 13, 14],
        "attention_mask": [1] * 10,
        "labels": [-100] * 6 + [11, 12, 13, 14],
        "images": [img1],
        "videos": None,
        "audios": None,
    }
    bsnd_batch = collator([bsnd_feat])
    assert bsnd_batch["position_ids"].dim() == 3
    assert "rope_deltas" in bsnd_batch and "cu_seqlens" not in bsnd_batch
    model.zero_grad(set_to_none=True)
    out_bsnd = model(**bsnd_batch)
    assert torch.isfinite(out_bsnd.loss).item()
    out_bsnd.loss.backward()
    assert model.model.visual.patch_embed.proj.weight.grad is not None

    with _single_rank_gloo() as cp1_group:
        install_tnd_context_parallel(model, cp1_group, SimpleNamespace(tnd_exchange_style="full_prefix"))
        model.register_forward_pre_hook(
            lambda m, args, kw: (args, split_glm54_tnd_batch(m, kw) or kw), with_kwargs=True
        )

        # Case B: Packed-TND multimodal sample with right padding (10 + 8 = 18 -> padded to 24)
        packed_feat = {
            "input_ids": [91, 90, 90, 90, 90, 92, 11, 12, 13, 14, 91, 90, 90, 90, 90, 92, 21, 22],
            "attention_mask": [1] * 18,
            "position_ids": list(range(10)) + list(range(8)),
            "labels": [-100] * 6 + [11, 12, 13, 14] + [-100] * 6 + [21, 22],
            "cu_seqlens": [0, 10, 18],
            "images": [img1, img2],
            "videos": None,
            "audios": None,
        }
        packed_batch = collator([packed_feat])
        assert packed_batch["cu_seqlens"].tolist() == [[0, 10, 24]]
        model.zero_grad(set_to_none=True)
        out_packed = model(**packed_batch)
        assert list(model.tnd_context_parallel.plan.cu_ends) == [0, 10, 18, 24]
        assert torch.isfinite(out_packed.loss).item()
        out_packed.loss.backward()
        assert model.model.visual.patch_embed.proj.weight.grad is not None

        # Case C: Text-only packed sample triggers lf collator fake_input_ids + dummy image keepalive
        text_only_feat = {
            "input_ids": [15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
            "attention_mask": [1] * 10,
            "position_ids": list(range(6)) + list(range(4)),
            "labels": [-100, 16, 17, 18, 19, 20, -100, 22, 23, 24],
            "cu_seqlens": [0, 6, 10],
            "images": None,
            "videos": None,
            "audios": None,
        }
        text_only_batch = collator([text_only_feat])
        assert text_only_batch["pixel_values"] is not None
        model.zero_grad(set_to_none=True)
        out_text = model(**text_only_batch)
        # Trailing fake image + padding must be isolated after real token end 10
        assert list(model.tnd_context_parallel.plan.cu_ends)[:3] == [0, 6, 10]
        assert torch.isfinite(out_text.loss).item()
        out_text.loss.backward()
        assert model.model.visual.patch_embed.proj.weight.grad is not None


def _cp_worker(
    rank: int,
    world_size: int,
    port: int,
    state_path: str,
    batch_path: str,
    out_path: str,
    style: str,
    use_chunk: bool,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        cfg = _make_tiny_glm54_config(indexer_loss_coeff=0.1)
        model = Glm54ForConditionalGeneration(cfg).train()
        model.load_state_dict(torch.load(state_path, weights_only=True))
        group = dist.new_group(ranks=list(range(world_size)))
        install_tnd_context_parallel(model, group, SimpleNamespace(tnd_exchange_style=style))
        model.register_forward_pre_hook(
            lambda m, args, kw: (args, split_glm54_tnd_batch(m, kw) or kw), with_kwargs=True
        )
        batch = torch.load(batch_path, weights_only=False)
        if use_chunk:
            def forward_with_chunk():
                split = split_glm54_tnd_batch(model, batch)
                runtime = model.tnd_context_parallel
                plan = runtime.plan
                labels = split["labels"]
                local_shift = shifted_targets(labels, list(plan.cu_ends), list(plan.cuts), plan.rank)

                def loss_ctx(hidden, weight, bias, _labels=None):
                    return cp_chunk_lm_loss(
                        hidden,
                        labels,
                        weight,
                        runtime.group,
                        chunk_size=4,
                        chunk_loss_fn=lambda h, w, chunks, cs: chunk_loss(
                            h, w, bias, calculate_lm_loss, chunks, cs
                        ),
                        local_shift_labels=local_shift,
                    )

                orig_lm_head = model.lm_head
                orig_fwd = orig_lm_head.forward
                orig_lm_head.forward = (
                    lambda h, ctx=None: ctx(h, orig_lm_head.weight, orig_lm_head.bias) if ctx is not None else orig_fwd(h)
                )
                try:
                    return Glm54ForConditionalGeneration.forward(model, **split, loss_ctx=loss_ctx)
                finally:
                    orig_lm_head.forward = orig_fwd

            out = forward_with_chunk()
        else:
            out = model(**batch)
        out.loss.backward()

        grads = {}
        for name, param in model.named_parameters():
            g = param.grad.detach().clone() if param.grad is not None else torch.zeros_like(param)
            dist.all_reduce(g, op=dist.ReduceOp.SUM, group=group)
            g /= float(world_size)
            grads[name] = g
        if rank == 0:
            torch.save(
                {
                    "loss": out.loss.detach().cpu(),
                    "indexer_loss": out.indexer_loss.detach().cpu(),
                    "grads": {k: v.cpu() for k, v in grads.items()},
                },
                out_path,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "style,use_chunk,use_lf",
    [
        ("full_prefix", False, False),
        ("halo_prefix", False, False),
        ("halo_prefix", True, False),
        ("halo_prefix", True, True),
    ],
)
def test_cp2_matches_cp1_exact_loss_and_grads(tmp_path: Path, style: str, use_chunk: bool, use_lf: bool):
    torch.manual_seed(123)
    cfg = _make_tiny_glm54_config(indexer_loss_coeff=0.1)
    ref_model = Glm54ForConditionalGeneration(cfg).train()
    state_path = str(tmp_path / "state.pt")
    torch.save(ref_model.state_dict(), state_path)

    # 2 packed multimodal docs: total_len=24; CP=2 cuts at 12 (inside doc0 [0,14) AND doc1 [14,24))
    # Doc0 image at [10, 14) is intentionally split across CP rank 0 [0,12) and rank 1 [12,24)!
    doc0 = _make_doc(31, length=14, img_offset=10, n_img_tokens=4)
    doc1 = _make_doc(32, length=10, img_offset=2, n_img_tokens=4)
    packed = _pack_docs_lf([doc0, doc1]) if use_lf else _pack_docs([doc0, doc1])
    batch_path = str(tmp_path / "batch.pt")
    torch.save(packed, batch_path)

    # Reference CP=1 run
    with _single_rank_gloo() as cp1_group:
        install_tnd_context_parallel(ref_model, cp1_group, SimpleNamespace(tnd_exchange_style="full_prefix"))
        ref_model.register_forward_pre_hook(
            lambda m, args, kw: (args, split_glm54_tnd_batch(m, kw) or kw), with_kwargs=True
        )
        ref_out = ref_model(**packed)
        ref_out.loss.backward()
        ref_loss = ref_out.loss.detach().clone()
        ref_idx_loss = ref_out.indexer_loss.detach().clone()
        ref_grads = {
            k: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for k, p in ref_model.named_parameters()
        }

    # Spawn CP=2 gloo workers
    out_path = str(tmp_path / f"cp2_{style}_{int(use_chunk)}_{int(use_lf)}.pt")
    port = _free_port()
    mp.spawn(
        _cp_worker,
        args=(2, port, state_path, batch_path, out_path, style, use_chunk),
        nprocs=2,
        join=True,
    )
    cp_res = torch.load(out_path, weights_only=False)

    assert torch.allclose(cp_res["loss"], ref_loss, atol=1e-5, rtol=1e-4), (
        f"loss mismatch ({style}, chunk={use_chunk}, lf={use_lf}): cp2={cp_res['loss'].item()} vs cp1={ref_loss.item()}"
    )
    assert torch.allclose(cp_res["indexer_loss"], ref_idx_loss, atol=1e-5, rtol=1e-4), (
        f"indexer_loss mismatch ({style}, chunk={use_chunk}, lf={use_lf}): "
        f"cp2={cp_res['indexer_loss'].item()} vs cp1={ref_idx_loss.item()}"
    )
    max_err = 0.0
    worst_name = ""
    for name, ref_g in ref_grads.items():
        err = (cp_res["grads"][name] - ref_g).abs().max().item()
        if err > max_err:
            max_err = err
            worst_name = name
        assert err < 1e-4, f"grad mismatch on {name} ({style}, chunk={use_chunk}, lf={use_lf}): max_abs={err}"


def test_bsnd_attention_mask_classification_and_4d_mask_bypass(monkeypatch):
    """Verify _classify_bsnd_attention_mask and 4D mask skip for all-1 / right-aligned padding."""
    from fsdp_turbo.models.glm.glm54 import modeling_glm54 as m54

    # Classification checks
    assert m54._classify_bsnd_attention_mask(None) == (True, None)
    assert m54._classify_bsnd_attention_mask(torch.ones((1, 8), dtype=torch.long)) == (True, None)

    right_pad = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
    ok, qmask = m54._classify_bsnd_attention_mask(right_pad)
    assert ok is True and qmask is not None and torch.equal(qmask, right_pad.bool())

    left_pad = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
    assert m54._classify_bsnd_attention_mask(left_pad) == (False, None)

    hole_mask = torch.tensor([[1, 1, 0, 1, 1, 0]], dtype=torch.long)
    assert m54._classify_bsnd_attention_mask(hole_mask) == (False, None)

    # Verify Glm54TextModel.forward sets _pure_causal_mask and skips 4D mask on non-CPU devices
    cfg = _make_tiny_glm54_config(indexer_loss_coeff=0.1)
    model = Glm54ForConditionalGeneration(cfg).eval()
    text_model = model.model.language_model

    captured: list[dict] = []

    def _fake_super_forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None, **kw):
        captured.append({"attention_mask": attention_mask, "kwargs": dict(kw)})
        return SimpleNamespace(last_hidden_state=inputs_embeds)

    monkeypatch.setattr(m54.hf.GlmLoopTextModel, "forward", _fake_super_forward)

    class _FakeNonCpuEmbeds:
        def __init__(self, shape):
            self.shape = shape
            self.device = SimpleNamespace(type="npu")
            self.dtype = torch.bfloat16

    orig_empty = torch.empty

    def _safe_empty(shape, *, dtype=None, device=None):
        if getattr(device, "type", None) == "npu":
            return orig_empty(shape, dtype=dtype, device="cpu")
        return orig_empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(torch, "empty", _safe_empty)

    # 0) Short variable-length S=8 with loop_cycles=2 does NOT satisfy 16K SMLA constraints -> keeps HF mask for safe fallback
    fake_emb_short = _FakeNonCpuEmbeds((1, 8, 32))
    text_model.forward(inputs_embeds=fake_emb_short, attention_mask=torch.ones((1, 8), dtype=torch.long))
    c_short = captured[-1]
    assert c_short["attention_mask"] is None
    assert c_short["kwargs"].get("_pure_causal_mask") is True

    # Configure text_model metadata to match CATLASS SFA/SMLA 16K constraints (H=64, kv_lora_rank=512)
    monkeypatch.setattr(text_model.config, "num_attention_heads", 64)
    monkeypatch.setattr(text_model.config, "kv_lora_rank", 512)
    fake_emb = _FakeNonCpuEmbeds((1, 16384, 32))
    all1_16k = torch.ones((1, 16384), dtype=torch.long)
    right_pad_16k = torch.cat([torch.ones((1, 16000), dtype=torch.long), torch.zeros((1, 384), dtype=torch.long)], dim=1)

    # 1) All-1 2D mask at 16K -> skips 4D mask, _pure_causal_mask=True, no _bsnd_query_mask
    text_model.forward(inputs_embeds=fake_emb, attention_mask=all1_16k)
    c0 = captured[-1]
    assert isinstance(c0["attention_mask"], dict) and set(c0["attention_mask"]) == {"indexed_attention", "sliding_attention"}
    assert c0["attention_mask"]["indexed_attention"].numel() == 0
    assert c0["kwargs"].get("_pure_causal_mask") is True
    assert "_bsnd_query_mask" not in c0["kwargs"]

    # 2) Pure right-aligned padding at 16K -> skips 4D mask, _pure_causal_mask=True, passes _bsnd_query_mask
    text_model.forward(inputs_embeds=fake_emb, attention_mask=right_pad_16k)
    c1 = captured[-1]
    assert isinstance(c1["attention_mask"], dict) and c1["attention_mask"]["indexed_attention"].numel() == 0
    assert c1["kwargs"].get("_pure_causal_mask") is True
    assert torch.equal(c1["kwargs"]["_bsnd_query_mask"], right_pad_16k.bool())

    # 3) Left padding -> falls back to standard HF 4D mask path
    text_model.forward(inputs_embeds=fake_emb_short, attention_mask=left_pad)
    c2 = captured[-1]
    assert isinstance(c2["attention_mask"], torch.Tensor) and torch.equal(c2["attention_mask"], left_pad)
    assert c2["kwargs"].get("_pure_causal_mask", False) is False
    assert "_bsnd_query_mask" not in c2["kwargs"]


def test_bsnd_right_padding_matches_unpadded_loss_indexer_and_all_grads():
    """Verify BSND with all-1 and right-aligned 2D attention_mask matches unpadded reference exactly."""
    torch.manual_seed(37)
    cfg = _make_tiny_glm54_config(indexer_loss_coeff=0.1)
    model_ref = Glm54ForConditionalGeneration(cfg).train()
    model_all1 = Glm54ForConditionalGeneration(cfg).train()
    model_rpad = Glm54ForConditionalGeneration(cfg).train()
    model_all1.load_state_dict(model_ref.state_dict())
    model_rpad.load_state_dict(model_ref.state_dict())

    doc = _make_doc(73, length=12, img_offset=2, n_img_tokens=4)
    ref_in = {
        "input_ids": doc["input_ids"].unsqueeze(0),
        "labels": doc["labels"].unsqueeze(0),
        "pixel_values": doc["pixel_values"],
        "image_grid_thw": doc["image_grid_thw"],
    }
    all1_in = {
        **ref_in,
        "attention_mask": torch.ones((1, 12), dtype=torch.long),
        "rope_deltas": torch.zeros((1, 1), dtype=torch.long),
    }

    pad_len = 6
    pad_ids = torch.tensor([[7, 13, 19, 23, 29, 31]], dtype=torch.long)
    # Intentionally supply non-(-100) labels in the right-pad region to verify forward label masking safeguard
    rpad_in = {
        "input_ids": torch.cat([doc["input_ids"].unsqueeze(0), pad_ids], dim=1),
        "labels": torch.cat([doc["labels"].unsqueeze(0), pad_ids], dim=1),
        "attention_mask": torch.cat([torch.ones((1, 12), dtype=torch.long), torch.zeros((1, pad_len), dtype=torch.long)], dim=1),
        "pixel_values": doc["pixel_values"],
        "image_grid_thw": doc["image_grid_thw"],
        "rope_deltas": torch.zeros((1, 1), dtype=torch.long),
    }

    # Spy on Glm54Attention.forward to confirm _pure_causal_mask & _bsnd_query_mask propagation
    seen_flags: list[tuple[bool, bool]] = []
    for layer in model_rpad.model.language_model.layers:
        attn = layer.self_attn
        orig_fwd = attn.forward

        def _make_spy(fn):
            def _spy(*args, **kwargs):
                seen_flags.append((bool(kwargs.get("_pure_causal_mask", False)), kwargs.get("_bsnd_query_mask") is not None))
                return fn(*args, **kwargs)
            return _spy

        attn.forward = _make_spy(orig_fwd)

    out_ref = model_ref(**ref_in)
    out_ref.loss.backward()

    out_all1 = model_all1(**all1_in)
    out_all1.loss.backward()

    out_rpad = model_rpad(**rpad_in)
    out_rpad.loss.backward()

    assert len(seen_flags) > 0 and all(pure and has_qm for pure, has_qm in seen_flags)

    for tag, out_cand, model_cand in [("all1", out_all1, model_all1), ("right_pad", out_rpad, model_rpad)]:
        assert torch.allclose(out_cand.logits[:, :12], out_ref.logits, atol=1e-5, rtol=1e-4), f"{tag} logits mismatch"
        assert torch.allclose(out_cand.loss, out_ref.loss, atol=1e-5, rtol=1e-4), (tag, out_cand.loss, out_ref.loss)
        assert torch.allclose(out_cand.indexer_loss, out_ref.indexer_loss, atol=1e-5, rtol=1e-4), (
            tag, out_cand.indexer_loss, out_ref.indexer_loss
        )
        max_err = 0.0
        worst = ""
        for (name, p_ref), (_, p_cand) in zip(model_ref.named_parameters(), model_cand.named_parameters()):
            if p_ref.grad is None:
                assert p_cand.grad is None, f"{tag} unexpected grad on {name}"
            else:
                assert p_cand.grad is not None, f"{tag} missing grad on {name}"
                err = (p_cand.grad - p_ref.grad).abs().max().item()
                if err > max_err:
                    max_err = err
                    worst = name
                assert err < 1e-4, f"{tag} grad mismatch on {name}: max_abs={err}"
