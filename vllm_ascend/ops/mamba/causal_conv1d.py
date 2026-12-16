# SPDX-License-Identifier: Apache-2.0
"""Batch-vectorized causal_conv1d decode update for Mamba-1 on Ascend.

The generic PyTorch fallback gathers each request's conv state with a device
``.item()`` (one host sync per request per layer), which dominates Mamba decode
latency. This version gathers/scatters the whole batch at once.
"""

import torch
import torch.nn.functional as F

from vllm.v1.attention.backends.utils import PAD_SLOT_ID


def causal_conv1d_update_vectorized(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: bool | str | None = None,
    conv_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    pad_slot_id: int = PAD_SLOT_ID,
    **_ignored,
):
    # Speculative decoding / varlen chunks keep the reference path.
    if query_start_loc is not None or num_accepted_tokens is not None or conv_state_indices is None:
        from vllm_ascend.ops.causal_conv1d import causal_conv1d_update as _reference

        return _reference(
            x,
            conv_state,
            weight,
            bias,
            activation,
            conv_state_indices=conv_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            pad_slot_id=pad_slot_id,
        )

    if isinstance(activation, bool):
        activation = "silu" if activation is True else None

    original_dtype = x.dtype
    num_seqs = x.shape[0]

    if weight.shape[0] != x.shape[-1] and weight.shape[1] == x.shape[-1]:
        weight = weight.transpose(0, 1)
    weight = weight.contiguous()
    dim, width = weight.shape
    state_len = width - 1

    dim_last = conv_state.shape[-2] == dim and conv_state.shape[-1] == state_len
    len_first = conv_state.shape[-1] == dim and conv_state.shape[-2] == state_len
    if not dim_last and not len_first:
        raise RuntimeError(f"unexpected conv_state shape {tuple(conv_state.shape)} for dim={dim}, state_len={state_len}")

    # Graph-safe: padding slots use NULL_BLOCK_ID (0). Clamp any -1 to 0 so we
    # never branch on device data (no host sync during ACL graph capture).
    idx = conv_state_indices.reshape(-1)[:num_seqs].long().clamp_min(0)

    if dim_last:
        states = conv_state.index_select(0, idx)  # [n, dim, state_len]
        combined = torch.cat([states, x.unsqueeze(-1).to(states.dtype)], dim=-1)  # [n, dim, width]
        out = (combined * weight.unsqueeze(0)).sum(-1)  # [n, dim]
        new_state = combined[..., 1:]
    else:
        states = conv_state.index_select(0, idx)  # [n, state_len, dim]
        combined = torch.cat([states, x.unsqueeze(1).to(states.dtype)], dim=1)  # [n, width, dim]
        out = (combined.permute(0, 2, 1) * weight.unsqueeze(0)).sum(-1)  # [n, dim]
        new_state = combined[:, 1:, :]

    if bias is not None:
        out = out + bias
    if activation in ("silu", "swish"):
        out = F.silu(out)
    out = out.to(original_dtype)

    conv_state.index_copy_(0, idx, new_state.to(conv_state.dtype))
    return out
