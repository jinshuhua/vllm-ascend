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
the model-side routing and gating for the vLLM paged-attention wrapper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_ascend.ops.nsa.attention import nsa_forward

# GQA ratio the NSA branch expects after head padding (28 -> 64 with 4 KV heads).
_GQA_RATIO = 16


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_multimodal_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mrope_section: list[int] | tuple[int, ...],
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 3D (temporal/height/width) RoPE to q and k."""
    mrope_section = list(mrope_section) * 2
    cos = torch.cat(
        [m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))],
        dim=-1,
    ).unsqueeze(unsqueeze_dim)
    sin = torch.cat(
        [m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))],
        dim=-1,
    ).unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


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
    """Real three-branch VideoNSA attention.

    Every query row runs the official three-branch NSA graph on vision-only
    Q/K/V with the model gates: vision rows keep their learned gates, while
    text rows use the zero-input sigmoid(0)=0.5 residual.  Text rows also get
    dense attention over the full K/V in fp32 SDPA, matching the official
    text-only query semantics.  There is no dense fallback for vision rows and
    no selection-only path.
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

    vision_only_q = torch.where(vision_mask_q, query_states, torch.zeros_like(query_states))
    vision_only_k = torch.where(vision_mask_q, key_states, torch.zeros_like(key_states))
    vision_only_v = torch.where(vision_mask_q, value_states, torch.zeros_like(value_states))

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

    if not globals().get("_VNSA_STRICT_MIX_LOGGED", False):
        vision_rows = int(is_vision_tokens.sum().item())
        if vision_rows > 0:
            globals()["_VNSA_STRICT_MIX_LOGGED"] = True
            print(
                "[VNSA] real_nsa vision_rows=%d q_heads=%d kv_heads=%d padded_heads=%d "
                "g_cmp_max=%.6f g_slc_max=%.6f g_swa_max=%.6f"
                % (
                    vision_rows,
                    num_heads,
                    num_kv_heads,
                    target_heads,
                    g_cmp.detach().float().abs().max().item(),
                    g_slc.detach().float().abs().max().item(),
                    g_swa.detach().float().abs().max().item(),
                ),
                flush=True,
            )

    nsa_out, block_indices = nsa_forward(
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
    nsa_out = (
        (nsa_out[:, :, :num_heads, :] + nsa_out[:, :, num_heads:duplicated_heads, :]) * 0.5
    ).transpose(1, 2)

    if return_nsa_only:
        # Return the same (B, T, H, D) layout as the mixed path.
        return nsa_out

    if dense_text is not None and attention_mask is None and sliding_window is None:
        # Reuse vLLM's already-computed dense attention for text rows.  The
        # vision-row dense residual is still the official uniform causal mean
        # of V (text_only_q is zero for vision rows).
        group = num_heads // num_kv_heads
        vf = value_states.float()
        prefix = vf.cumsum(dim=2)
        denom = torch.arange(1, seq_len + 1, device=device, dtype=torch.float32).view(1, 1, seq_len, 1)
        uniform = (prefix / denom).to(nsa_out.dtype).repeat_interleave(group, dim=1)
        dense_term = torch.where(vision_mask_q, uniform, dense_text.to(nsa_out.dtype))
        return (nsa_out + dense_term).transpose(1, 2)

    # Official mixed attention: NSA(vision_only q/k/v) plus dense(text-only q
    # over full K/V). For vision rows the dense term has q=0, which is the
    # uniform causal mean of the full V (not vision-only V).
    vf = value_states.float()
    prefix = vf.cumsum(dim=2)
    denom = torch.arange(1, seq_len + 1, device=device, dtype=torch.float32).view(1, 1, seq_len, 1)
    uniform = (prefix / denom).to(nsa_out.dtype).repeat_interleave(group, dim=1)

    text_only_q = torch.where(text_mask_q, query_states, torch.zeros_like(query_states))
    num_rep = num_heads // num_kv_heads
    full_k = _repeat_kv(key_states, num_rep)
    full_v = _repeat_kv(value_states, num_rep)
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
    dense_term = torch.where(vision_mask_q, uniform, text_out)
    return (nsa_out + dense_term).transpose(1, 2)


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
