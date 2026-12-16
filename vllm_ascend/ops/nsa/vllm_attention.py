# SPDX-License-Identifier: Apache-2.0
"""Helpers to apply VideoNSA to vLLM's packed prefill attention output.

vLLM computes dense paged attention for every token. VideoNSA only changes the
attention output of **vision token rows**; text rows stay dense. During prefill
the full prompt K/V is available in the layer, so the vision rows can be
recomputed with native sparse attention without reading the paged cache.

Decode queries are text (VLM generates text), so decode keeps vLLM's dense
output unchanged.
"""

import os

import torch

from vllm_ascend.models.videonsa.attention import mixed_nsa_attention
from vllm_ascend.videonsa_env import (
    branch_log_enabled,
    debug_enabled,
    strict_enabled,
)
from vllm_ascend.ops.nsa.attention import nsa_forward

try:  # vLLM breakable CUDA graph (Ascend opt-in)
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
except Exception:  # pragma: no cover - older vLLM
    def eager_break_during_capture(fn):
        return fn

_SKIP_LOGGED = False

# Prefill stores each request's full prompt vision mask keyed by the first KV
# block id (stable while prefix caching is disabled).  Decode retrieves it to
# build the official NSA(q=0) residual over the full cached K/V.
_VISION_HISTORY: dict[int, torch.Tensor] = {}
_VISION_HISTORY_MAX = 256


def _hist_key(block_tables, seq_idx):
    try:
        row = block_tables[seq_idx]
        first = row[0].item() if hasattr(row[0], "item") else row[0]
        return int(first)
    except Exception:
        return None


def _remember_vision(block_tables, seq_idx, mask):
    if block_tables is None or mask is None:
        return
    key = _hist_key(block_tables, seq_idx)
    if key is None or key < 0:
        return
    # Keep the mask on its device; the decode residual path moves it to the
    # KV device when needed. Avoid a host D2H sync on every prefill layer.
    _VISION_HISTORY[key] = mask.detach()
    while len(_VISION_HISTORY) > _VISION_HISTORY_MAX:
        _VISION_HISTORY.pop(next(iter(_VISION_HISTORY)))


def _recall_vision(block_tables, seq_idx):
    if block_tables is None:
        return None
    key = _hist_key(block_tables, seq_idx)
    if key is None:
        return None
    return _VISION_HISTORY.get(key)


def detect_vision_from_positions(positions):
    """Return a bool mask of vision tokens from mrope positions, or None."""
    if positions is None:
        return None
    if positions.dim() == 2 and positions.shape[0] == 3:
        temporal, height, width = positions[0], positions[1], positions[2]
        return ~((temporal == height) & (temporal == width) & (height == width))
    if positions.dim() == 3 and positions.shape[0] == 3:
        temporal, height, width = positions[0], positions[1], positions[2]
        return ~((temporal == height) & (temporal == width) & (height == width))
    return None


def video_nsa_replace_vision(
    dense_output,
    query,
    key,
    value,
    hidden_states,
    positions,
    query_start_loc,
    g_proj_1,
    g_proj_2,
    gate_temperature,
    block_counts,
    block_size,
    window_size,
    num_heads,
    num_kv_heads,
    head_dim,
    vision_mask=None,
    seq_lens=None,
    block_tables=None,
    kv_cache=None,
    layer_idx=None,
):
    """Apply the official VideoNSA mixed attention to full-prefill segments.

    The official ``_mixed_attention`` dispatches on the query token types:

    * no vision rows -> pure dense flash attention;
    * mixed -> ``nsa(vision_only_q) + dense(text_only_q)`` for every row
      (official ``_mixed_attention``); vision rows receive the dense term with
      ``text_only_q=0`` (uniform), text rows receive the NSA residual with
      ``vision_only_q=0`` (gates ``sigmoid(0)=0.5``).

    Only segments whose query covers the whole sequence (``q_len ==
    seq_len``) are replaced.  Mixed prefill/decode batches and chunked
    prefills keep vLLM's dense output for the partial segments.
    """
    vision = vision_mask if vision_mask is not None else detect_vision_from_positions(positions)
    if vision is None:
        return dense_output
    vision = vision.reshape(-1)
    if not bool(vision.any()):
        if branch_log_enabled():
            print("[VNSA] vllm branch=dense(no_vision)", flush=True)
        return dense_output

    num_tokens = query.shape[0]
    q = query.view(num_tokens, num_heads, head_dim)
    k = key.view(num_tokens, num_kv_heads, head_dim)
    v = value.view(num_tokens, num_kv_heads, head_dim)

    if isinstance(query_start_loc, torch.Tensor):
        qsl = [int(x) for x in query_start_loc.reshape(-1).tolist()]
    else:
        qsl = [int(x) for x in query_start_loc]

    if seq_lens is not None:
        if isinstance(seq_lens, torch.Tensor):
            full_lens = [int(x) for x in seq_lens.reshape(-1).tolist()]
        else:
            full_lens = [int(x) for x in seq_lens]
    else:
        full_lens = None

    hidden_dim = num_heads * head_dim

    # Batch equal-length, full, mixed (vision + text) prefill segments through
    # one mixed NSA call per layer. This is the short-sequence case where every
    # compressed block is selected; one sequence per batch (e.g. a concurrent
    # decode row) simply stays on the existing per-segment path.
    n_seg = len(qsl) - 1
    groups: dict[int, list[int]] = {}
    for i in range(n_seg):
        start, end = qsl[i], qsl[i + 1]
        length = end - start
        if length <= 0 or length > 512:
            continue
        if full_lens is not None and (i >= len(full_lens) or length != full_lens[i]):
            continue
        rows_i = vision[start:end]
        if not bool(rows_i.any()) or bool(rows_i.all()):
            continue
        groups.setdefault(length, []).append(i)
    # With a real batch on the fast path most/all prefill rows are overwritten;
    # avoid cloning the whole dense buffer in that case (decode rows stay as-is).
    has_group = any(len(v) > 1 for v in groups.values())
    out = dense_output if has_group else dense_output.clone()
    handled: set[int] = set()
    for length, idxs in groups.items():
        if len(idxs) < 2:
            continue
        contiguous = idxs[-1] - idxs[0] + 1 == len(idxs)
        if contiguous:
            a, b = qsl[idxs[0]], qsl[idxs[-1] + 1]
            q_b = q[a:b].view(len(idxs), length, num_heads, head_dim).transpose(1, 2)
            k_b = k[a:b].view(len(idxs), length, num_kv_heads, head_dim).transpose(1, 2)
            v_b = v[a:b].view(len(idxs), length, num_kv_heads, head_dim).transpose(1, 2)
            hs_b = hidden_states[a:b].view(len(idxs), length, hidden_dim)
            rows_b = vision[a:b].view(len(idxs), length)
            dense_b = dense_output[a:b].view(len(idxs), length, hidden_dim).view(
                len(idxs), length, num_heads, head_dim
            ).transpose(1, 2)
        else:
            q_b = torch.stack([q[qsl[i]:qsl[i + 1]] for i in idxs]).transpose(1, 2)
            k_b = torch.stack([k[qsl[i]:qsl[i + 1]] for i in idxs]).transpose(1, 2)
            v_b = torch.stack([v[qsl[i]:qsl[i + 1]] for i in idxs]).transpose(1, 2)
            hs_b = torch.stack([hidden_states[qsl[i]:qsl[i + 1]] for i in idxs])
            rows_b = torch.stack([vision[qsl[i]:qsl[i + 1]] for i in idxs])
            dense_b = torch.stack([dense_output[qsl[i]:qsl[i + 1]] for i in idxs]).view(
                len(idxs), length, num_heads, head_dim
            ).transpose(1, 2)
        batch_out = mixed_nsa_attention(
            q_b, k_b, v_b, hs_b, rows_b,
            g_proj_1, g_proj_2, gate_temperature,
            block_counts, block_size, window_size,
            return_nsa_only=False, dense_text=dense_b,
        )
        for j, i in enumerate(idxs):
            start, end = qsl[i], qsl[i + 1]
            out[start:end] = batch_out[j].reshape(length, hidden_dim).to(out.dtype)
            if layer_idx is None or layer_idx == 0:
                _remember_vision(block_tables, i, rows_b[j])
            handled.add(i)

    for seq_idx in range(n_seg):
        if seq_idx in handled:
            continue
        start, end = qsl[seq_idx], qsl[seq_idx + 1]
        if end <= start:
            continue
        rows = vision[start:end]
        # A chunked prefill (or a decode segment in a mixed batch) only has a
        # partial query; its full K/V is not available here. Leave it dense.
        if full_lens is not None and (
            seq_idx >= len(full_lens) or end - start != full_lens[seq_idx]
        ):
            global _SKIP_LOGGED
            if not _SKIP_LOGGED and debug_enabled():
                full_len = full_lens[seq_idx] if seq_idx < len(full_lens) else -1
                print(
                    f"[VNSA] prefill_mode=dense_chunked q_len={end - start} seq_len={full_len}",
                    flush=True,
                )
                _SKIP_LOGGED = True
            if (
                strict_enabled()
                and bool(rows.any())
            ):
                full_len = full_lens[seq_idx] if seq_idx < len(full_lens) else -1
                raise RuntimeError(
                    "VideoNSA vision prefill needs the full prompt in one "
                    f"chunk (q_len={end - start}, seq_len={full_len}); "
                    "raise --max-num-batched-tokens or disable chunked prefill"
                )
            continue
        if not bool(rows.any()):
            # Official ``_pure_flash_attention``: no vision query rows -> pure
            # dense over the full K/V (decode / text-only segment).
            if branch_log_enabled():
                print("[VNSA] vllm branch=dense(seq_no_vision)", flush=True)
            continue
        if bool(rows.all()):
            # Official ``_pure_nsa_attention``: every query token is vision ->
            # pure NSA, no dense branch at all.
            #
            # Normally unreachable: real prompts always include text tokens ->
            # mixed. All-vision only for a pure-image chunk under chunked prefill.
            if branch_log_enabled():
                print("[VNSA] vllm branch=pure_nsa(all_vision)", flush=True)
            nsa_only = mixed_nsa_attention(
                q[start:end].unsqueeze(0).transpose(1, 2),
                k[start:end].unsqueeze(0).transpose(1, 2),
                v[start:end].unsqueeze(0).transpose(1, 2),
                hidden_states[start:end].unsqueeze(0),
                rows.unsqueeze(0),
                g_proj_1,
                g_proj_2,
                gate_temperature,
                block_counts,
                block_size,
                window_size,
                return_nsa_only=True,
            )[0].reshape(-1, hidden_dim).to(out.dtype)
            out[start:end] = nsa_only
            continue
        # Keep the full prompt vision mask for the decode residual (only once
        # per prompt, on layer 0).
        if layer_idx is None or layer_idx == 0:
            _remember_vision(block_tables, seq_idx, rows)
        # Official VideoNSA mixed attention:
        #   attn = nsa(vision_only_q/k/v) + dense(text_only_q, full_k/v)
        # for every row.  For vision rows text_only_q=0, so the dense term is
        # the official uniform residual (not zero).  return_nsa_only=False
        # applies exactly this combination.
        if branch_log_enabled():
            print("[VNSA] vllm branch=mixed(nsa+dense)", flush=True)
        dense_seg = dense_output[start:end].view(1, end - start, num_heads, head_dim).transpose(1, 2)
        mixed = mixed_nsa_attention(
            q[start:end].unsqueeze(0).transpose(1, 2),
            k[start:end].unsqueeze(0).transpose(1, 2),
            v[start:end].unsqueeze(0).transpose(1, 2),
            hidden_states[start:end].unsqueeze(0),
            rows.unsqueeze(0),
            g_proj_1,
            g_proj_2,
            gate_temperature,
            block_counts,
            block_size,
            window_size,
            return_nsa_only=False,
            dense_text=dense_seg,
        )[0].reshape(-1, hidden_dim).to(out.dtype)  # [T, H*D]
        out[start:end] = mixed
    return out

@eager_break_during_capture
def video_nsa_decode_residual(dense_output, query, seq_lens, block_tables, kv_cache,
                              block_counts, block_size, window_size,
                              num_heads, num_kv_heads, head_dim):
    """Official decode residual: dense + NSA(q=0, gates=0.5, vision-only KV).

    Runs inside vLLM's breakable CUDA graph eager segment (graph + residual).
    Writes into the caller-provided dense_output buffer in place.
    """
    if kv_cache is None or seq_lens is None or block_tables is None:
        return dense_output
    if not isinstance(kv_cache, torch.Tensor) or kv_cache.numel() == 0:
        return dense_output
    if not isinstance(seq_lens, torch.Tensor):
        return dense_output
    k_cache, v_cache = kv_cache[0], kv_cache[1]
    block_size_cache = k_cache.shape[1]
    num_tokens = dense_output.shape[0]
    scale = float(head_dim) ** -0.5
    for i in range(num_tokens):
        mask_prompt = _recall_vision(block_tables, i)
        if mask_prompt is None:
            continue
        seq_len = int(seq_lens[i].item())
        if seq_len <= 0:
            continue
        nblocks = (seq_len + block_size_cache - 1) // block_size_cache
        ids = block_tables[i, :nblocks].to(torch.long)
        k = k_cache.index_select(0, ids).reshape(-1, k_cache.shape[2], k_cache.shape[3])[:seq_len]
        v = v_cache.index_select(0, ids).reshape(-1, v_cache.shape[2], v_cache.shape[3])[:seq_len]
        mask = torch.zeros(seq_len, dtype=torch.bool, device=k.device)
        pm = mask_prompt.to(k.device).reshape(-1)
        take = min(seq_len, pm.numel())
        if take == 0:
            continue
        mask[:take] = pm[:take]
        k_vis = torch.where(mask[:, None, None], k, torch.zeros_like(k))
        v_vis = torch.where(mask[:, None, None], v, torch.zeros_like(v))
        q0 = torch.zeros((1, 1, num_heads, head_dim), dtype=k.dtype, device=k.device)
        q64 = torch.cat([q0, q0,
                         torch.zeros((1, 1, 8, head_dim), dtype=k.dtype, device=k.device)],
                        dim=2)
        g = torch.full((1, 1, num_heads), 0.5, dtype=k.dtype, device=k.device)
        g64 = torch.cat([g, g,
                         torch.zeros((1, 1, 8), dtype=k.dtype, device=k.device)], dim=2)
        nsa_out, _ = nsa_forward(
            q64, k_vis.unsqueeze(0), v_vis.unsqueeze(0),
            g_cmp=g64, g_slc=g64, g_swa=g64,
            block_counts=block_counts, block_size=block_size,
            window_size=window_size, scale=scale, head_first=False,
        )
        res = ((nsa_out[:, :, :num_heads, :] + nsa_out[:, :, num_heads:2 * num_heads, :]) * 0.5)[0, 0]
        dense_output[i] = dense_output[i] + res.reshape(-1).to(dense_output.dtype)
    return dense_output

