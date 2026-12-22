# SPDX-License-Identifier: Apache-2.0
"""VideoNSA native sparse attention (PyTorch reference) for Ascend.

Adapted from the VideoNSA project's ``nsa/ops/naive.py`` (Apache-2.0).
This is the fusion-free fallback of the three NSA branches:

* compression: mean-pool KV into blocks and attend to them;
* selection:   top-k compressed blocks per query, then dense attention on them;
* sliding window: local attention over the last ``window_size`` tokens.

The branch outputs are combined with per-head gates. The code intentionally
mirrors the upstream reference so it can serve as an oracle while a fused
Triton-Ascend kernel is developed.
"""

import math
import os
from typing import Optional, Union

import torch
import torch.nn.functional as F
from einops import rearrange, repeat

_NSA_EXECUTED_LOGGED = False
_MASK_CACHE: dict[tuple, torch.Tensor] = {}


def _cached_mask(key, builder):
    mask = _MASK_CACHE.get(key)
    if mask is None:
        mask = builder()
        if len(_MASK_CACHE) > 128:
            _MASK_CACHE.clear()
        _MASK_CACHE[key] = mask
    return mask


def compress_kv(k: torch.Tensor, v: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean-pool ``[B, T, H, D]`` KV into ``[B, ceil(T/BS), H, D]`` blocks."""
    batch, seq_len = k.shape[0], k.shape[1]
    num_blocks = math.ceil(seq_len / block_size)
    if seq_len % block_size != 0:
        pad = num_blocks * block_size - seq_len
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
    head_dim = k.shape[3]
    # Official fla.ops.utils.pooling.mean_pooling divides the last partial
    # block by its ACTUAL length (not block_size).  Sum in fp32 for parity.
    lengths = torch.full(
        (num_blocks,), float(block_size), device=k.device, dtype=torch.float32
    )
    lengths[-1] = float(seq_len - (num_blocks - 1) * block_size)
    lens = lengths.view(1, num_blocks, 1, 1)
    k_cmp = (
        k.float().view(batch, num_blocks, block_size, k.shape[2], head_dim).sum(dim=2)
        / lens
    ).to(k.dtype)
    v_cmp = (
        v.float().view(batch, num_blocks, block_size, v.shape[2], head_dim).sum(dim=2)
        / lens
    ).to(v.dtype)
    return k_cmp, v_cmp


def _window_attention_fused(q, k, v, g_swa, scale, window_size):
    """Chunked sliding-window attention over vision-only KV (B=1, NQ=64).

    This is the same causal window as the per-position reference loop, but
    vectorized over query chunks so Python overhead is O(T/chunk) rather than
    O(T*layers).
    """
    batch, seq_len, num_heads, head_dim = q.shape
    if window_size <= 0:
        raise ValueError("fused window path expects window_size > 0")
    num_kv_heads = k.shape[2]
    group = num_heads // num_kv_heads
    w = int(window_size)
    if batch > 1:
        # Batched sliding-window attention (used by the equal-length prefill
        # fast path): one SDPA per layer instead of one per sequence.
        mask = _cached_mask(
            ("window", seq_len, w, q.device),
            lambda: (
                (torch.arange(seq_len, device=q.device)[None, :] <= torch.arange(seq_len, device=q.device)[:, None])
                & (torch.arange(seq_len, device=q.device)[None, :] > (torch.arange(seq_len, device=q.device)[:, None] - w))
            ),
        )
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=mask, is_causal=False, dropout_p=0.0, enable_gqa=True,
        ).transpose(1, 2)
        return (o * g_swa.unsqueeze(-1)).to(q.dtype)
    kpad = torch.cat(
        [torch.zeros((w - 1, num_kv_heads, k.shape[3]), device=k.device, dtype=torch.float32),
         k[0].float()], dim=0)
    vpad = torch.cat(
        [torch.zeros((w - 1, num_kv_heads, v.shape[3]), device=v.device, dtype=torch.float32),
         v[0].float()], dim=0)
    kw_all = kpad.unfold(0, w, 1)  # [T, N_kv, D, w]
    vw_all = vpad.unfold(0, w, 1)
    out = torch.empty((seq_len, num_heads, head_dim), device=q.device, dtype=torch.float32)
    chunk = 128
    j = torch.arange(w, device=q.device)
    for start in range(0, seq_len, chunk):
        end = min(start + chunk, seq_len)
        cur = end - start
        kw = kw_all[start:end].permute(0, 1, 3, 2)  # [C, N_kv, w, D]
        vw = vw_all[start:end].permute(0, 1, 3, 2)
        qr = q[0, start:end].float().view(cur, num_kv_heads, group, head_dim)
        scores = torch.matmul(qr, kw.permute(0, 1, 3, 2)) * scale  # [C,N_kv,G,w]
        i = torch.arange(start, end, device=q.device)
        valid = (i[:, None] + j[None, :]) >= (w - 1)  # [C, w]
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o = torch.matmul(probs, vw)  # [C, N_kv, G, D]
        out[start:end] = o.reshape(cur, num_heads, head_dim)
    out = out * g_swa[0].float().unsqueeze(-1)
    return out.to(q.dtype)


def _selection_and_window_fused(q, k, v, g_slc, g_swa, block_indices, scale,
                                block_size, window_size):
    """Use CANN's fused NsaSelectedAttention for the selection branch.

    The official kernel requires D_qk=192 and D_v=128.  The reference path
    computes the same math in float32; the CANN kernel is bf16/fp16, which is
    the same numeric path used by the InfiniLM official Triton/ACLNN path.
    """
    batch, seq_len, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    if batch > 1:
        blocks = (seq_len + block_size - 1) // block_size
        if block_indices.shape[-1] >= blocks:
            # All compressed blocks are selected -> the selection branch is
            # exactly causal attention over the full vision-only K/V. A batched
            # SDPA is much cheaper than the sparse CANN selection kernel here.
            attn = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                is_causal=True, dropout_p=0.0, scale=float(scale), enable_gqa=True,
            )
            o_slc = attn.transpose(1, 2) * g_slc.unsqueeze(-1)
            if window_size > 0:
                if window_size >= seq_len:
                    # Every token is inside the window for the whole sequence:
                    # window attention equals the all-selected causal attention.
                    o_swa = attn.transpose(1, 2) * g_swa.unsqueeze(-1)
                else:
                    # First window_size queries also see exactly their full
                    # causal prefix. Only the shorter tail needs a band mask.
                    w = int(window_size)
                    tail = seq_len - w
                    tail_mask = _cached_mask(
                        ("tail", seq_len, w, q.device),
                        lambda: (
                            (torch.arange(seq_len, device=q.device)[None, :] <= (w + torch.arange(tail, device=q.device))[:, None])
                            & (torch.arange(seq_len, device=q.device)[None, :] > torch.arange(tail, device=q.device)[:, None])
                        ),
                    )
                    tail_attn = F.scaled_dot_product_attention(
                        q[:, w:].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                        attn_mask=tail_mask, is_causal=False, dropout_p=0.0, scale=float(scale),
                        enable_gqa=True,
                    ).transpose(1, 2)
                    win_attn = torch.cat([attn.transpose(1, 2)[:, :w], tail_attn], dim=1)
                    o_swa = win_attn * g_swa.unsqueeze(-1)
                return (o_slc + o_swa).to(q.dtype)
            return o_slc.to(q.dtype)
        if head_dim != 192:
            q3 = F.pad(q, (0, 192 - head_dim))
            k3 = F.pad(k, (0, 192 - head_dim))
        else:
            q3, k3 = q, k
        v3 = v
        blocks = (seq_len + block_size - 1) // block_size
        padded = blocks * block_size
        if padded != seq_len:
            k3 = F.pad(k3, (0, 0, 0, 0, 0, padded - seq_len))
            v3 = F.pad(v3, (0, 0, 0, 0, 0, padded - seq_len))
        topk = block_indices.to(torch.int32).reshape(batch * seq_len, num_kv_heads, -1).contiguous()
        qflat = q3.reshape(batch * seq_len, num_heads, 192)
        kflat = k3.reshape(batch * padded, num_kv_heads, 192)
        vflat = v3.reshape(batch * padded, num_kv_heads, v3.shape[-1])
        seq_ends = [seq_len * (i + 1) for i in range(batch)]
        # K/V are padded to whole selected blocks; with B>1 the TND boundary
        # must use the padded per-sequence length while Q uses its real length.
        kv_ends = [padded * (i + 1) for i in range(batch)]
        mask = torch.ones((1, 1), dtype=torch.uint8, device=q.device)
        attn_out, _, _ = torch.ops.npu.npu_nsa_select_attention(
            qflat, kflat, vflat, topk, float(scale), num_heads, block_size, topk.shape[-1],
            atten_mask=mask, actual_seq_qlen=seq_ends, actual_seq_kvlen=kv_ends,
        )
        attn_out = attn_out.reshape(batch, seq_len, num_heads, -1)
        o_slc = attn_out.to(q.dtype) * g_slc.unsqueeze(-1)
        if window_size > 0:
            o_swa = _window_attention_fused(q, k, v, g_swa, scale, window_size)
            return (o_slc + o_swa).to(q.dtype)
        return o_slc
    if head_dim != 192:
        q3 = torch.nn.functional.pad(q[0], (0, 192 - head_dim))
        k3 = torch.nn.functional.pad(k[0], (0, 192 - head_dim))
    else:
        q3, k3 = q[0], k[0]
    v3 = v[0]
    blocks = (seq_len + block_size - 1) // block_size
    padded = blocks * block_size
    if padded != seq_len:
        k3 = torch.nn.functional.pad(k3, (0, 0, 0, 0, 0, padded - seq_len))
        v3 = torch.nn.functional.pad(v3, (0, 0, 0, 0, 0, padded - seq_len))
    topk = block_indices[0].to(torch.int32).contiguous()
    num_selected = topk.shape[-1]
    mask = torch.ones((1, 1), dtype=torch.uint8, device=q.device)
    attn_out, _, _ = torch.ops.npu.npu_nsa_select_attention(
        q3, k3, v3, topk, float(scale), num_heads, block_size, num_selected,
        atten_mask=mask,
        actual_seq_qlen=[int(seq_len)],
        actual_seq_kvlen=[int(seq_len)],
    )
    if attn_out.dim() == 4:
        attn_out = attn_out[0]
    o_slc = attn_out.unsqueeze(0).to(q.dtype) * g_slc.unsqueeze(-1)
    if window_size > 0:
        o_swa = _window_attention_fused(q, k, v, g_swa, scale, window_size)
        return (o_slc + o_swa).to(q.dtype)
    return o_slc


def selection_and_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_slc: torch.Tensor,
    g_swa: torch.Tensor,
    block_indices: torch.LongTensor,
    block_counts: Optional[Union[torch.LongTensor, int]] = None,
    block_size: int = 64,
    window_size: int = 0,
    scale: Optional[float] = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    head_first: bool = False,
) -> torch.Tensor:
    """Selected-block attention + sliding-window attention, gated per head."""
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if head_first:
        q, k, v, block_indices = map(lambda x: rearrange(x, "b h t d -> b t h d"), (q, k, v, block_indices))
        g_slc, g_swa = map(lambda x: rearrange(x, "b h t -> b t h"), (g_slc, g_swa))
        if isinstance(block_counts, torch.Tensor):
            block_counts = rearrange(block_counts, "b h t -> b t h")

    dtype = q.dtype
    group = q.shape[2] // k.shape[2]
    bs = block_size
    num_selected = block_indices.shape[-1]
    use_fused = (
        q.device.type == "npu"
        and cu_seqlens is None
        and not isinstance(block_counts, torch.Tensor)
        and os.environ.get("VLLM_ASCEND_VIDEONSA_NSA_IMPL", "fused") != "naive"
        and hasattr(torch.ops, "npu")
        and hasattr(torch.ops.npu, "npu_nsa_select_attention")
    )
    if use_fused:
        return _selection_and_window_fused(
            q, k, v, g_slc, g_swa, block_indices, scale, block_size, window_size
        )
    k, v, block_indices = (repeat(x, "b t h d -> b t (h g) d", g=group) for x in (k, v, block_indices))
    if isinstance(block_counts, torch.Tensor):
        block_counts = repeat(block_counts, "b t h -> b t (h g)", g=group)

    offsets = torch.arange(num_selected).repeat_interleave(bs).unsqueeze(1).expand(-1, q.shape[2]).to(q.device)
    q, k, v = map(lambda x: x.float(), (q, k, v))

    o_slc = torch.zeros_like(v)
    o_swa = torch.zeros_like(v) if window_size > 0 else None
    varlen = cu_seqlens is not None
    if not varlen:
        batch, seq_len = q.shape[:2]
        cu_seqlens = torch.cat(
            [block_indices.new_tensor(range(0, batch * seq_len, seq_len)), block_indices.new_tensor([batch * seq_len])]
        )

    for seq_idx in range(len(cu_seqlens) - 1):
        if not varlen:
            q_b, k_b, v_b = q[seq_idx], k[seq_idx], v[seq_idx]
            g_slc_b, g_swa_b, idx_b = g_slc[seq_idx], g_swa[seq_idx], block_indices[seq_idx]
            s_b = block_counts[seq_idx] if isinstance(block_counts, torch.Tensor) else block_counts
        else:
            seq_len_b = cu_seqlens[seq_idx + 1] - cu_seqlens[seq_idx]
            q_b, k_b, v_b, g_slc_b, g_swa_b, idx_b = map(
                lambda x: x[0][cu_seqlens[seq_idx] : cu_seqlens[seq_idx + 1]],
                (q, k, v, g_slc, g_swa, block_indices),
            )
            s_b = (
                block_counts[0][cu_seqlens[seq_idx] : cu_seqlens[seq_idx + 1]]
                if isinstance(block_counts, torch.Tensor)
                else block_counts
            )
            seq_len = seq_len_b

        token_index = idx_b.unsqueeze(-1) * bs + idx_b.new_tensor(range(bs))
        token_index = token_index.view(seq_len, block_indices.shape[2], -1).transpose(1, 2)
        for pos in range(seq_len):
            q_i = q_b[pos] * scale
            g_slc_i = g_slc_b[pos]
            g_swa_i = g_swa_b[pos]
            idx_i = token_index[pos]
            s_i = s_b[pos] if isinstance(block_counts, torch.Tensor) else s_b
            k_slc, v_slc = map(
                lambda x: x.gather(0, idx_i.clamp(0, seq_len - 1).unsqueeze(-1).expand(*idx_i.shape, x.shape[-1])),
                (k_b, v_b),
            )
            attn_slc = torch.einsum("h d, n h d -> n h", q_i, k_slc).masked_fill(
                torch.logical_or(idx_i < 0, idx_i > pos) | (offsets >= s_i if block_counts is not None else False),
                float("-inf"),
            ).softmax(0)
            if not varlen:
                o_slc[seq_idx, pos] = torch.einsum("n h, n h v -> h v", attn_slc, v_slc) * g_slc_i.unsqueeze(-1)
            else:
                o_slc[0][cu_seqlens[seq_idx] + pos] = torch.einsum("n h, n h v -> h v", attn_slc, v_slc) * g_slc_i.unsqueeze(
                    -1
                )
            if window_size > 0:
                k_swa, v_swa = map(lambda x: x[max(0, pos - window_size + 1) : pos + 1], (k_b, v_b))
                attn_swa = torch.einsum("h d, n h d -> n h", q_i, k_swa).softmax(0)
                if not varlen:
                    o_swa[seq_idx, pos] = torch.einsum("n h, n h v -> h v", attn_swa, v_swa) * g_swa_i.unsqueeze(-1)
                else:
                    o_swa[0][cu_seqlens[seq_idx] + pos] = torch.einsum(
                        "n h, n h v -> h v", attn_swa, v_swa
                    ) * g_swa_i.unsqueeze(-1)

    if head_first:
        o_slc = rearrange(o_slc, "b t h d -> b h t d")
        o_swa = rearrange(o_swa, "b t h d -> b h t d") if o_swa is not None else None

    return o_slc.to(dtype) + o_swa.to(dtype) if o_swa is not None else o_slc.to(dtype)


def compression_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cmp: torch.Tensor,
    block_counts: Union[torch.LongTensor, int],
    block_size: int,
    scale: float,
    head_first: bool = False,
) -> tuple[torch.LongTensor, torch.Tensor]:
    """Compression branch output and the top-k block indices it implies."""
    dtype = q.dtype
    batch, seq_len = q.shape[0], q.shape[1]
    num_kv_heads, num_heads = k.shape[2], q.shape[2]
    group = num_heads // num_kv_heads
    head_dim = q.shape[3]
    bs = block_size
    num_blocks = (seq_len + bs - 1) // bs
    if isinstance(block_counts, int):
        num_selected = min(int(block_counts), num_blocks)
    else:
        num_selected = min(int(block_counts.max()), num_blocks)
    use_low_dtype = (
        batch > 1
        and isinstance(block_counts, int)
        and block_counts >= num_blocks
        and q.dtype in (torch.bfloat16, torch.float16)
    )
    if not use_low_dtype:
        q, k, v = map(lambda x: x.float(), (q, k, v))
    k_cmp, v_cmp = compress_kv(k, v, bs)
    num_blocks = k_cmp.shape[1]

    # Official compression mask is bidirectional:
    #   block b is visible iff q_idx <= (b + 1) * BS - 1  <=>  b >= q_idx // BS.
    # `causal_mask` below is "visible", so mask the complement.  The previous
    # version masked the visible positions for q beyond the first block.
    causal_mask = _cached_mask(
        ("compress", seq_len, num_blocks, bs, q.device),
        lambda: (
            (torch.arange(seq_len, device=q.device) // bs)[:, None]
            <= torch.arange(num_blocks, device=q.device)[None, :]
        ),
    )

    if use_low_dtype:
        # Grouped GQA projection avoids materializing K/V repeated to all 64
        # query heads. Only the all-selected short path reaches here.
        qg = (q * scale).view(batch, seq_len, num_kv_heads, group, head_dim)
        attn_scores = torch.einsum("bthgd,bkhd->bhgtk", qg, k_cmp)
        attn_scores = attn_scores.masked_fill(~causal_mask, float("-inf"))
        attn_cmp = attn_scores.softmax(-1)
        o_cmp = torch.einsum("bhgtk,bkhd->bthgd", attn_cmp, v_cmp).reshape(batch, seq_len, num_heads, head_dim)
        o_cmp = o_cmp * g_cmp.unsqueeze(-1)
    else:
        k_cmp, v_cmp = map(lambda x: repeat(x, "b c h d -> b c (h g) d", g=group), (k_cmp, v_cmp))
        attn_scores = torch.einsum("bqhd,bkhd->bhqk", q * scale, k_cmp)
        attn_scores = attn_scores.masked_fill(~causal_mask, float("-inf"))
        attn_cmp = attn_scores.softmax(-1)
        o_cmp = torch.einsum("bhqk, bkhd -> bqhd", attn_cmp, v_cmp) * g_cmp.unsqueeze(-1)
    if isinstance(block_counts, int) and block_counts >= num_blocks:
        # Short-sequence all-selected case: every compressed block is selected,
        # so the top-k scores/masks/argsort cannot change the selected set.
        # Same all-selected specialization as the official short-sequence path;
        # this removes ~10 launches per segment.
        block_indices = torch.arange(
            num_blocks, device=q.device, dtype=torch.long
        ).view(1, 1, 1, num_blocks).expand(
            batch, seq_len, num_kv_heads, num_blocks
        )
        if not use_low_dtype:
            block_indices = block_indices.contiguous()
    else:
        # Official `parallel_nsa_topk` computes the normaliser only over complete
        # blocks before the current one (NC = (q+1)//BS), not over all
        # bidirectional compression-visible blocks.  Mixing future blocks into the
        # softmax denominator shifts the past probabilities and changes top-k.
        q_block = (torch.arange(seq_len) // bs).to(q.device)
        block_ids = torch.arange(num_blocks, device=q.device)
        # Official top-k normaliser uses NC = (q+1)//BS blocks (it can include the
        # current block), while only blocks strictly before the current one are
        # normal past candidates.  These two masks are not the same.
        nc_mask = (block_ids[None, :] < ((torch.arange(seq_len) + 1) // bs)[:, None].to(q.device))
        nc_mask = nc_mask.unsqueeze(0).unsqueeze(0)
        past_mask = (block_ids[None, :] < q_block[:, None]).unsqueeze(0).unsqueeze(0)
        current_mask = (block_ids[None, :] == q_block[:, None]).unsqueeze(0).unsqueeze(0)
        past_scores = attn_scores.masked_fill(~nc_mask, float("-inf"))
        past_lse = torch.logsumexp(past_scores, dim=-1, keepdim=True)
        past_lse = torch.where(torch.isfinite(past_lse), past_lse, torch.zeros_like(past_lse))
        past_p = torch.exp(attn_scores - past_lse).masked_fill(~past_mask, 0.0)
        attn_select = past_p + current_mask.to(past_p.dtype)
        attn_select = attn_select.view(batch, num_kv_heads, group, seq_len, num_blocks).sum(2)
        # Keep future/zero-importance blocks exactly like the official top-k
        # kernel; selection_attention already masks tokens with p > q.  Masking
        # them to -1 here changed the top-k layout relative to the official path.
        # Official top-k uses a stable sort (ties keep the lower block index).
        block_indices = torch.argsort(attn_select, dim=-1, descending=True, stable=True)[..., :num_selected]
        block_indices = block_indices.transpose(1, 2)

    if head_first:
        o_cmp = rearrange(o_cmp, "b t h d -> b h t d")
    return block_indices, o_cmp.to(dtype)


def nsa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cmp: torch.Tensor,
    g_slc: torch.Tensor,
    g_swa: torch.Tensor,
    block_counts: Union[torch.LongTensor, int],
    block_size: int = 64,
    window_size: int = 0,
    scale: Optional[float] = None,
    head_first: bool = False,
) -> tuple[torch.Tensor, torch.LongTensor]:
    """Full NSA forward: compression + selection + sliding window, gated."""
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if head_first:
        q, k, v = map(lambda x: rearrange(x, "b h t d -> b t h d"), (q, k, v))
        g_cmp, g_slc, g_swa = map(lambda x: rearrange(x, "b h t -> b t h"), (g_cmp, g_slc, g_swa))

    block_indices, o_cmp = compression_attention(
        q=q,
        k=k,
        v=v,
        g_cmp=g_cmp,
        block_counts=block_counts,
        block_size=block_size,
        scale=scale,
        head_first=False,
    )
    o = selection_and_window_attention(
        q=q,
        k=k,
        v=v,
        g_slc=g_slc,
        g_swa=g_swa,
        block_indices=block_indices,
        block_counts=block_counts,
        block_size=block_size,
        window_size=window_size,
        scale=scale,
        head_first=False,
    ) + o_cmp

    if head_first:
        o = rearrange(o, "b t h d -> b h t d")
    global _NSA_EXECUTED_LOGGED
    if (not _NSA_EXECUTED_LOGGED and q.device.type == "npu"
            and not torch.compiler.is_compiling()):
        _NSA_EXECUTED_LOGGED = True
        print("[VNSA] nsa_check executed=1 model=videonsa", flush=True)
    return o, block_indices
