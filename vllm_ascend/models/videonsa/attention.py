# SPDX-License-Identifier: Apache-2.0
"""VideoNSA mixed attention for Ascend (eager, no paged KV cache yet).

This mirrors the reference `Qwen2_5_VLMixNSA` attention from the VideoNSA
project:

* text tokens use dense causal attention over the full sequence;
* vision tokens use native sparse attention (compression + selection +
  sliding window) with per-head gates from `g_proj_1/g_proj_2`;
* query heads are duplicated and padded to `num_kv_heads * 16` before the NSA
  branch (the 28 -> 64 trick), then averaged back.

The NSA math itself lives in `vllm_ascend.ops.nsa.attention`. This module adds
the model-side routing and gating. It is intentionally eager and self-contained
so it can be validated on CPU before being wired into vLLM's paged-attention
model runner.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_ascend.models.videonsa.rotary import apply_multimodal_rotary_pos_emb
from vllm_ascend.ops.nsa.attention import nsa_forward

# GQA ratio the NSA branch expects after head padding (28 -> 64 with 4 KV heads).
_GQA_RATIO = 16


def detect_vision_tokens(position_ids: torch.Tensor | None) -> torch.Tensor | None:
    """Mark vision tokens from multimodal (mrope) position ids.

    Text tokens share the same temporal/height/width position; vision tokens do
    not. Returns ``None`` when no mrope position ids are available (all text).
    """
    if position_ids is None:
        return None
    if position_ids.dim() == 3 and position_ids.shape[0] == 3:
        temporal, height, width = position_ids[0], position_ids[1], position_ids[2]
        is_text = (temporal == height) & (temporal == width) & (height == width)
        return ~is_text
    return None


def _repeat_kv(x: torch.Tensor, num_rep: int) -> torch.Tensor:
    if num_rep == 1:
        return x
    batch, kv_heads, seq_len, head_dim = x.shape
    x = x[:, :, None, :, :].expand(batch, kv_heads, num_rep, seq_len, head_dim)
    return x.reshape(batch, kv_heads * num_rep, seq_len, head_dim)


def _causal_window_mask(seq_len: int, window: int, device, dtype) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    causal = idx[None, :] <= idx[:, None]
    local = idx[None, :] > (idx[:, None] - window)
    keep = causal & local
    mask = torch.zeros(seq_len, seq_len, device=device, dtype=dtype)
    return mask.masked_fill(~keep, float("-inf"))


def _per_group_pad_q(q: torch.Tensor, num_kv_heads: int, group: int) -> torch.Tensor:
    """Pad each KV group from ``group`` to 16 query slots.

    The official 64-head kernel uses 16 query heads per KV head.  Putting the
    two copies of each original head inside the *same* KV group keeps standard
    GQA semantics: head ``h`` always uses KV head ``h // group``.  The two
    unused slots per group are zero.
    """
    batch, _, seq_len, head_dim = q.shape
    pad_group = _GQA_RATIO
    zero_heads = pad_group - 2 * group
    if zero_heads < 0:
        raise ValueError(f"per-group NSA padding needs {pad_group} >= 2*{group}")
    parts = []
    for g in range(num_kv_heads):
        qg = q[:, g * group : (g + 1) * group]
        zero = torch.zeros(
            batch, zero_heads, seq_len, head_dim, device=q.device, dtype=q.dtype
        )
        parts.extend((qg, qg, zero))
    return torch.cat(parts, dim=1)


def _per_group_pad_gate(gate: torch.Tensor, num_kv_heads: int, group: int) -> torch.Tensor:
    """Pad a ``[B, T, H]`` gate tensor with the same per-group layout as q."""
    batch, seq_len, _ = gate.shape
    pad_group = _GQA_RATIO
    zero_heads = pad_group - 2 * group
    parts = []
    for g in range(num_kv_heads):
        gg = gate[:, :, g * group : (g + 1) * group]
        zero = torch.zeros(
            batch, seq_len, zero_heads, device=gate.device, dtype=gate.dtype
        )
        parts.extend((gg, gg, zero))
    return torch.cat(parts, dim=-1)


def _per_group_unpad_out(
    out: torch.Tensor, num_heads: int, num_kv_heads: int, group: int
) -> torch.Tensor:
    """Average the two copies of every original head in a padded NSA output."""
    batch, seq_len, _, head_dim = out.shape
    grouped = out.view(batch, seq_len, num_kv_heads, _GQA_RATIO, head_dim)
    first = grouped[:, :, :, :group, :]
    second = grouped[:, :, :, group : 2 * group, :]
    return ((first + second) * 0.5).reshape(batch, seq_len, num_heads, head_dim)


def mixed_nsa_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    hidden_states: torch.Tensor,
    is_vision_tokens: torch.Tensor | None,
    g_proj_1: nn.Linear,
    g_proj_2: nn.Linear,
    gate_temperature: float,
    block_counts: int,
    block_size: int,
    window_size: int,
    attention_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
    return_nsa_only: bool = False,
    dense_text: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return attention output ``[B, T, num_heads, head_dim]``.

    With ``return_nsa_only=True`` only the NSA branch is returned.  The vLLM
    integration combines it with vLLM's already-computed dense output:
    vision rows are replaced by the NSA branch, text rows keep dense plus the
    official ``sigmoid(0)=0.5`` residual.
    """
    batch, num_heads, seq_len, head_dim = query_states.shape
    num_kv_heads = key_states.shape[1]
    device = query_states.device

    if is_vision_tokens is None:
        is_vision_tokens = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    else:
        is_vision_tokens = is_vision_tokens.to(device=device)

    vision_mask_q = is_vision_tokens[:, None, :, None]
    text_mask_q = ~vision_mask_q
    nsa_fix = os.environ.get("VIDEONSA_NSA_GATE_FIX") == "1"
    if nsa_fix:
        # Full NSA accuracy fix (same switch as InfiniLM):
        #   1. full-token NSA: keep all prompt q/k/v instead of zeroing text
        #      keys/values (zeroed K/V still gets softmax weight 1 and dilutes
        #      the dense-trained context);
        #   2. fixed selection gate: vision rows (g_cmp, g_slc, g_swa) =
        #      (0, 1, 0); text rows have zero gates because they are routed to
        #      dense below;
        #   3. per-KV-group head padding (done below);
        #   4. routing fix: vision rows use NSA only, text rows use dense only.
        vision_only_q = query_states
        vision_only_k = key_states
        vision_only_v = value_states
        vision_f = is_vision_tokens[:, :, None].to(query_states.dtype)
        vision_f = vision_f.expand(batch, seq_len, num_heads)
        zeros_g = torch.zeros_like(vision_f)
        g_cmp = zeros_g
        g_slc = vision_f.contiguous()
        g_swa = zeros_g

    else:
        vision_only_q = torch.where(vision_mask_q, query_states, torch.zeros_like(query_states))
        vision_only_k = torch.where(vision_mask_q, key_states, torch.zeros_like(key_states))
        vision_only_v = torch.where(vision_mask_q, value_states, torch.zeros_like(value_states))
        # vLLM's ReplicatedLinear/ColumnParallelLinear return (output, bias);
        # reference nn.Linear returns a Tensor. Keep this helper usable with both.
        gate_hidden = g_proj_1(hidden_states)
        if isinstance(gate_hidden, tuple):
            gate_hidden = gate_hidden[0]
        gate_hidden = F.gelu(gate_hidden)
        gate_logits = g_proj_2(gate_hidden)
        if isinstance(gate_logits, tuple):
            gate_logits = gate_logits[0]
        gates = gate_logits.view(batch, seq_len, num_heads, 3) / gate_temperature
        gate_mask = is_vision_tokens[:, :, None, None]
        gates = torch.where(gate_mask, gates, torch.zeros_like(gates))
        g_cmp, g_slc, g_swa = gates.sigmoid().unbind(-1)

    group = num_heads // num_kv_heads
    # The official repo pads 28 query heads globally to 64
    # (cat([q, q, zeros(8)])).  That layout mixes KV groups under standard GQA
    # and differs from the per-KV-group reference.  The accuracy fix uses the
    # per-KV-group layout explicitly; otherwise keep the literal official
    # global pad as the default (and the legacy 28-head path behind the flag).
    if nsa_fix:
        q_padded = _per_group_pad_q(vision_only_q, num_kv_heads, group)
        g_cmp_p = _per_group_pad_gate(g_cmp, num_kv_heads, group)
        g_slc_p = _per_group_pad_gate(g_slc, num_kv_heads, group)
        g_swa_p = _per_group_pad_gate(g_swa, num_kv_heads, group)
        nsa_out, _ = nsa_forward(
            q_padded.transpose(1, 2),
            vision_only_k.transpose(1, 2),
            vision_only_v.transpose(1, 2),
            g_cmp_p,
            g_slc_p,
            g_swa_p,
            block_counts,
            block_size=block_size,
            window_size=window_size,
        )
        nsa_out = _per_group_unpad_out(nsa_out, num_heads, num_kv_heads, group).transpose(1, 2)
    elif os.environ.get("VLLM_ASCEND_VIDEONSA_OFFICIAL_PAD", "1") == "1":
        target_heads = num_kv_heads * _GQA_RATIO
        duplicated_heads = 2 * num_heads
        if target_heads < duplicated_heads:
            raise ValueError(
                f"NSA head padding requires num_kv_heads*{_GQA_RATIO} >= 2*num_heads, "
                f"got {num_kv_heads}*{_GQA_RATIO} < 2*{num_heads}"
            )
        pad_heads = target_heads - duplicated_heads

        def _pad_gate(gate: torch.Tensor) -> torch.Tensor:
            pad = torch.zeros(batch, seq_len, pad_heads, device=device, dtype=gate.dtype)
            return torch.cat([gate, gate, pad], dim=-1)

        g_cmp_p, g_slc_p, g_swa_p = _pad_gate(g_cmp), _pad_gate(g_slc), _pad_gate(g_swa)
        pad_q = torch.zeros(batch, pad_heads, seq_len, head_dim, device=device, dtype=query_states.dtype)
        q_padded = torch.cat([vision_only_q, vision_only_q, pad_q], dim=1)
        nsa_out, _ = nsa_forward(
            q_padded.transpose(1, 2),
            vision_only_k.transpose(1, 2),
            vision_only_v.transpose(1, 2),
            g_cmp_p,
            g_slc_p,
            g_swa_p,
            block_counts,
            block_size=block_size,
            window_size=window_size,
        )
        nsa_out = ((nsa_out[:, :, :num_heads, :] + nsa_out[:, :, num_heads:duplicated_heads, :]) * 0.5).transpose(1, 2)
    else:
        nsa_out, _ = nsa_forward(
            vision_only_q.transpose(1, 2),
            vision_only_k.transpose(1, 2),
            vision_only_v.transpose(1, 2),
            g_cmp,
            g_slc,
            g_swa,
            block_counts,
            block_size=block_size,
            window_size=window_size,
        )
        nsa_out = nsa_out.transpose(1, 2)
    if return_nsa_only:
        return nsa_out

    if dense_text is not None and attention_mask is None and sliding_window is None:
        # Reuse vLLM's already-computed dense attention for text rows.  In
        # accuracy-fix mode text rows are dense-only and vision rows are
        # NSA-only (routing fix), so the official uniform residual is skipped.
        if nsa_fix:
            return torch.where(
                vision_mask_q, nsa_out, dense_text.to(nsa_out.dtype)
            ).transpose(1, 2)
        # For vision rows text_only_q is exactly zero, so the same dense term
        # is a uniform causal mean of V; compute it from prefix sums instead of
        # running a second full prefill attention.
        group = num_heads // num_kv_heads
        vf = value_states.float()
        prefix = vf.cumsum(dim=2)
        denom = torch.arange(1, seq_len + 1, device=device, dtype=torch.float32).view(1, 1, seq_len, 1)
        uniform = (prefix / denom).to(nsa_out.dtype).repeat_interleave(group, dim=1)
        dense_term = torch.where(vision_mask_q, uniform, dense_text.to(nsa_out.dtype))
        return (nsa_out + dense_term).transpose(1, 2)

    text_only_q = torch.where(text_mask_q, query_states, torch.zeros_like(query_states))
    num_rep = num_heads // num_kv_heads
    full_k = _repeat_kv(key_states, num_rep)
    full_v = _repeat_kv(value_states, num_rep)

    # Match the reference eager path: softmax/attention math in float32, then
    # cast back to the model dtype.
    text_dtype = text_only_q.dtype
    q_f, k_f, v_f = text_only_q.float(), full_k.float(), full_v.float()
    if sliding_window is not None:
        attn_mask = _causal_window_mask(seq_len, sliding_window, device, torch.float32)
        text_out = F.scaled_dot_product_attention(q_f, k_f, v_f, attn_mask=attn_mask, is_causal=False, dropout_p=0.0)
    elif attention_mask is not None:
        text_out = F.scaled_dot_product_attention(
            q_f, k_f, v_f, attn_mask=attention_mask.float(), is_causal=False, dropout_p=0.0
        )
    else:
        text_out = F.scaled_dot_product_attention(q_f, k_f, v_f, is_causal=True, dropout_p=0.0)
    text_out = text_out.to(text_dtype)

    if nsa_fix:
        return torch.where(vision_mask_q, nsa_out, text_out).transpose(1, 2)
    return (nsa_out + text_out).transpose(1, 2)


class VideoNSAAttention(nn.Module):
    """Eager VideoNSA attention block (no paged KV cache).

    Mirrors the reference MixNSA module: q/k/v/o projections plus the two gate
    projections. A `rotary_fn` hook can be supplied by the caller to apply
    multimodal RoPE to `(q, k)` before attention; it is skipped otherwise.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int | None = None,
        gate_temperature: float = 0.3,
        block_counts: int = 32,
        block_size: int = 64,
        window_size: int = 256,
        bias: bool = True,
    ) -> None:
        super().__init__()
        head_dim = head_dim or hidden_size // num_heads
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.gate_temperature = gate_temperature
        self.block_counts = block_counts
        self.block_size = block_size
        self.window_size = window_size

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.g_proj_1 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.g_proj_2 = nn.Linear(hidden_size, num_heads * 3, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        mrope_section: list[int] | tuple[int, ...] | None = None,
        is_vision_tokens: torch.Tensor | None = None,
        rotary_fn=None,
        sliding_window: int | None = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        query_states = self.q_proj(hidden_states).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = (
            self.k_proj(hidden_states).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        )
        value_states = (
            self.v_proj(hidden_states).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        )
        if position_embeddings is not None:
            if mrope_section is None:
                raise ValueError("mrope_section is required when position_embeddings is provided")
            cos, sin = position_embeddings
            query_states, key_states = apply_multimodal_rotary_pos_emb(
                query_states, key_states, cos, sin, mrope_section, unsqueeze_dim=1
            )
        elif rotary_fn is not None:
            query_states, key_states = rotary_fn(query_states, key_states)

        vision_tokens = is_vision_tokens if is_vision_tokens is not None else detect_vision_tokens(position_ids)
        attn = mixed_nsa_attention(
            query_states,
            key_states,
            value_states,
            hidden_states,
            vision_tokens,
            self.g_proj_1,
            self.g_proj_2,
            self.gate_temperature,
            self.block_counts,
            self.block_size,
            self.window_size,
            attention_mask=attention_mask,
            sliding_window=sliding_window,
        )
        return self.o_proj(attn.reshape(batch, seq_len, -1))
