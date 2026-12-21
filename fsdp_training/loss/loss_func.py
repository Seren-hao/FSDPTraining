from functools import partial, wraps
from typing import Optional

import torch
import torch.nn.functional as F

from fsdp_training.utils.constants import AVG_PER_STEP_TOKEN_NUM
from fsdp_training.distributed.parallel_state import get_parallel_state
from fsdp_training.distributed.context_parallel.communication import split_forward_gather_backward_with_cp



def fixed_cross_entropy(
    source: torch.Tensor,
    target: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    reduction: str = "sum",
    **kwargs,
) -> torch.Tensor:
    """Normalize cross entropy by a scalar, per-sample or per-token alpha.

    Supports ``sum`` and ``none`` reductions and returns a scalar loss.
    """
    loss = F.cross_entropy(source, target, ignore_index=ignore_index, reduction=reduction)
    if alpha is not None:
        alpha = alpha.to(loss.device)

    if reduction == "sum":
        loss = loss / alpha
    elif reduction == "none":
        if alpha.ndim == 0:
            loss = loss.sum() / alpha
        elif alpha.ndim >= 2 and alpha.shape[1] > 1:
            loss = loss.view(alpha.shape[0], -1)
            loss = (loss / alpha).sum()
        else:
            loss = loss.view(alpha.shape[0], -1)
            loss = (loss.sum(1) / alpha).sum()
    else:
        raise ValueError(f"Unsupported reduction mode: {reduction}. Use 'sum' or 'none'.")

    return loss


def get_loss_func_params(
    labels,
    loss_type,
    ignore_index=-100,
    chunk_size=1024,
    is_mtp=False,
    **kwargs
):
    labels = F.pad(labels, (0, 1), value=ignore_index)
    # Shift labels to match the input sequence for next-token prediction.
    shift_labels = labels[..., 1:].contiguous()

    loss_mask = shift_labels > -1

    # Retrieve loss_type arguments to determine loss reduction behavior.
    if loss_type == "per_sample_loss":
        if "cu_seqlens" in kwargs and kwargs.get("cu_seqlens", None) is not None:
            cu_seqlens = kwargs.get("cu_seqlens")
            lengths = cu_seqlens[:, 1:] - cu_seqlens[:, :-1]  # [1, num_samples]
            total_seq_len = loss_mask.size(1)
            positions = torch.arange(total_seq_len, device=loss_mask.device)[None, :]  # [1, T]
            sample_ids = (positions.unsqueeze(1) >= cu_seqlens[:, 1:].unsqueeze(2)).sum(dim=1)  # [1, T]
            valid_per_sample = torch.zeros_like(lengths, dtype=torch.int32)
            for i in range(lengths.size(1)):
                mask = (sample_ids == i)
                valid_per_sample[:, i] = loss_mask[mask].sum()
            result = torch.repeat_interleave(valid_per_sample, lengths[0], dim=1).float()  # [1, total_seq_len]
            alpha = torch.nn.functional.pad(result, (0, max(0, total_seq_len - result.size(1))), value=1 / lengths.size(1)) * lengths.size(1)

            ps = get_parallel_state()
            if ps.is_cp_enable():
                alpha = split_forward_gather_backward_with_cp(alpha, dim=1)
        else:
            # Average each sample's valid-token loss, then average over the original batch.
            alpha = loss_mask.sum(1) * loss_mask.shape[0]  # shape: [batch_size]
        reduction = "none"  # Keep per-token losses for sample-wise aggregation.
    elif loss_type == "per_token_loss":
        # Use raw sum loss without normalization here;
        if is_mtp:
            # MTP applies its shifted-token normalization together with the
            # original-token correction in MultiTokenPredictionBlock.
            alpha = torch.ones((), device=loss_mask.device)
        else:
            avg_per_step_token_num = kwargs.get(AVG_PER_STEP_TOKEN_NUM, None)
            if avg_per_step_token_num is None:
                raise KeyError(f"per_token_loss must use PrefetchGradAccDataLoader")
            torch.distributed.all_reduce(avg_per_step_token_num, op=torch.distributed.ReduceOp.AVG)
            alpha = avg_per_step_token_num
        reduction = "sum"
    elif loss_type == "default":
        # Default: normalize loss by total number of valid tokens in the batch.
        alpha = shift_labels.ne(ignore_index).sum().clamp_min(1)
        reduction = "sum"
    else:
        raise NotImplementedError(f"{loss_type} is not implemented!")

    ps = get_parallel_state()
    if ps.is_cp_enable():
        from fsdp_turbo.distributed.context_parallel.batch import pad_tensor_to_group, split_tensor_to_group

        # Training uses Turbo CP: labels must match its padded hidden shards.
        cp_group = ps.get_cp_group()
        shift_labels = pad_tensor_to_group(shift_labels, cp_group, dim=1, pad_value=ignore_index)
        shift_labels = split_tensor_to_group(shift_labels, cp_group, dim=1)

    loss_func_kwargs = [
        {
            "shift_labels": shift_labels,
            "ignore_index": ignore_index,
            "reduction": reduction,
            "alpha": alpha,
            "chunk_size": chunk_size,
        }
    ]

    return loss_func_kwargs


def build_loss_func(
    loss_type,
    ignore_index=-100,
    chunk_size=None,
    vocab_tile_size=None,
    is_mtp=False,
    weight_grad_tile_mb=None,
    store_logits=False,
    **kwargs
):
    """Build a batch loss; chunk_size is a positive total-token limit, not a sequence length."""
    outer_labels = kwargs.get("labels", None)
    _kwargs = {}
    _kwargs[AVG_PER_STEP_TOKEN_NUM] = kwargs.get(AVG_PER_STEP_TOKEN_NUM, None)
    _kwargs['cu_seqlens'] = kwargs.get('cu_seqlens', None)
    if vocab_tile_size is not None:
        # CCE path: vocab-tile streaming + 2D tile fused kernel + dual-stream pipelining
        # Supported reductions: 'default' and 'per_token_loss' (both scalar-sum + alpha
        # normalization). 'per_sample_loss' needs per-sample reduction and is not yet
        # supported (CCE's autograd Function currently returns a single scalar sum).
        if loss_type not in ("default", "per_token_loss"):
            raise NotImplementedError(
                f"CCE loss currently only supports loss_type='default'/'per_token_loss', got '{loss_type}'"
            )
        from fsdp_turbo.memory.chunk_loss.chunkloss_cce_fused import chunk_loss_cce_fused

        def loss_func(hidden_states, head_weight, head_bias, labels=None):
            if head_bias is not None:
                raise NotImplementedError(f"head_bias is not supported in CCE loss")
            labels = labels if labels is not None else outer_labels
            if labels is None:
                raise ValueError("labels must be provided either in build_loss_func or in loss_func call.")
            # Reuse get_loss_func_params to get shift_labels/alpha/ignore_index
            # CCE already flattens and chunks tokens internally; pass aligned, unsplit targets.
            loss_func_kwargs = get_loss_func_params(
                labels, loss_type, ignore_index, chunk_size=None, is_mtp=is_mtp, **_kwargs,
            )
            shift_labels = loss_func_kwargs[0]["shift_labels"]
            alpha = loss_func_kwargs[0]["alpha"]  # scalar (loss_mask.sum() or avg tokens)
            loss = chunk_loss_cce_fused(
                hidden_states, head_weight, shift_labels,
                vt=vocab_tile_size, ignore_index=ignore_index,
                seq_chunk_size=chunk_size, store_logits=store_logits,
            )
            # Alpha normalization (CCE forward outputs unnormalized sum loss)
            # Autograd automatically handles gradient scaling for / alpha during backward
            return loss / alpha

    elif chunk_size is not None:
        from fsdp_turbo.memory.chunk_loss.chunk_loss import chunk_loss, calculate_lm_loss
        if weight_grad_tile_mb is not None:
            chunk_loss = partial(chunk_loss, weight_grad_tile_mb=weight_grad_tile_mb)

        # Return a closure that computes the chunked language modeling loss using the prepared config.

        def loss_func(hidden_states, head_weight, head_bias, labels=None):
            labels = labels if labels is not None else outer_labels
            if labels is None:
                raise ValueError("labels must be provided either in build_loss_func or in loss_func call.")
            loss_func_kwargs = get_loss_func_params(
                labels,
                loss_type,
                ignore_index,
                chunk_size,
                is_mtp=is_mtp,
                **_kwargs,
            )

            return chunk_loss(
                hidden_states,
                head_weight,
                head_bias,
                loss_forward=calculate_lm_loss,
                loss_kwargs_chunks=loss_func_kwargs,
                chunk_size=loss_func_kwargs[0]["chunk_size"],
            )

    else:
        def loss_func(logits, labels=None, vocab_size=None, **kwargs):
            labels = labels if labels is not None else outer_labels
            if labels is None:
                raise ValueError("labels must be provided either in build_loss_func or in loss_func call.")
            loss_func_kwargs = get_loss_func_params(
                labels,
                loss_type,
                ignore_index,
                chunk_size,
                is_mtp=is_mtp,
                **_kwargs,
            )
            shift_labels = loss_func_kwargs[0]["shift_labels"]
            reduction = loss_func_kwargs[0]["reduction"]
            alpha = loss_func_kwargs[0]["alpha"]

            logits = logits.view(-1, logits.shape[-1]).contiguous().float()
            labels = shift_labels.view(-1)
            return fixed_cross_entropy(
                logits, labels,
                ignore_index=ignore_index,
                alpha=alpha,
                reduction=reduction
            )

    if is_mtp and loss_type == "per_token_loss":
        loss_func.avg_per_step_token_num = _kwargs[AVG_PER_STEP_TOKEN_NUM]
    ps = get_parallel_state()
    if ps.is_cp_enable():
        from fsdp_turbo.distributed.context_parallel.loss import cp_all_reduce_forward_backward

        cp_group = ps.get_cp_group()
        local_loss_func = loss_func

        @wraps(local_loss_func)
        def cp_loss_func(*args, **loss_kwargs):
            # One collective outside ChunkLoss/CCE, never inside grad_and_value.
            return cp_all_reduce_forward_backward(local_loss_func(*args, **loss_kwargs), cp_group)

        return cp_loss_func
    return loss_func
