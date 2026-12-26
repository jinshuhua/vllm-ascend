# SPDX-License-Identifier: Apache-2.0
"""Helpers to apply VideoNSA to vLLM's packed prefill attention output.

vLLM computes dense paged attention for every token. VideoNSA only changes the
attention output of **vision token rows**; text rows stay dense. During prefill
the full prompt K/V is available in the layer, so the vision rows can be
recomputed with native sparse attention without reading the paged cache.

Decode queries are text (VLM generates text), so decode keeps vLLM's dense
output unchanged.
"""

import torch

from vllm_ascend.models.videonsa.attention import mixed_nsa_attention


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
            return_nsa_only=False,
            dense_text=dense_b,
        )
        for j, i in enumerate(idxs):
            start, end = qsl[i], qsl[i + 1]
            out[start:end] = batch_out[j].reshape(length, hidden_dim).to(out.dtype)
            handled.add(i)

    for seq_idx in range(n_seg):
        if seq_idx in handled:
            continue
        start, end = qsl[seq_idx], qsl[seq_idx + 1]
        if end <= start:
            continue
        rows = vision[start:end]
        # Strict diagnostic: a vision segment must never fall back to dense.
        if full_lens is not None and (
            seq_idx >= len(full_lens) or end - start != full_lens[seq_idx]
        ):
            if bool(rows.any()):
                full_len = full_lens[seq_idx] if seq_idx < len(full_lens) else -1
                raise RuntimeError(
                    "strict VideoNSA vision prefill needs the full prompt in one "
                    f"chunk (q_len={end - start}, seq_len={full_len}); "
                    "raise --max-num-batched-tokens or disable chunked prefill"
                )
            continue
        if not bool(rows.any()):
            # Official ``_pure_flash_attention``: no vision query rows -> pure
            # dense over the full K/V (decode / text-only segment).
            continue
        if bool(rows.all()):
            # Official ``_pure_nsa_attention``: every query token is vision ->
            # pure NSA, no dense branch at all.
            #
            # Normally unreachable: real prompts always include text tokens ->
            # mixed. All-vision only for a pure-image chunk under chunked prefill.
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
        # Official VideoNSA mixed attention:
        #   attn = nsa(vision_only_q/k/v) + dense(text_only_q, full_k/v)
        # for every row.  return_nsa_only=False applies exactly this combination.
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

