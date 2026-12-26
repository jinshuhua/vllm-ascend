# SPDX-License-Identifier: Apache-2.0
"""VideoNSA native sparse attention for Ascend.

Three real branches are always executed for vision rows:

* compression: mean-pool KV into blocks and attend to them;
* selection:   top-k compressed blocks per query, then CANN sparse attention;
* sliding window: local attention over the last ``window_size`` tokens.

Each branch is gated with the model's learned per-head gates.  There is no
dense fallback or selection-only mode.
"""

import math
import os
from typing import Optional, Union

import torch
import torch.nn.functional as F
from einops import rearrange, repeat

_NSA_EXECUTED_LOGGED = False
_MASK_CACHE: dict[tuple, torch.Tensor] = {}


# Use one 32-block NsaSelectedAttention call.  The earlier 16-block chunked
# path and its online-softmax merge produced incorrect selection at long
# contexts; one fixed 32-block call is both correct and cheaper.
_NSA_MAX_BLOCKS_PER_CALL = 32
_NSA_WARMUP_T = 1024
_NSA_WARMED_DEVICES: set[torch.device] = set()


def _nsa_select_attention_single(query, key, value, topk, scale, num_heads,
                                 block_size, num_selected, mask, q_ends, kv_ends):
    """Call our ACLNN binding first; keep torch_npu as a compatibility fallback.

    vllm_ascend_C keeps the ACL tensor descriptors alive across calls, avoiding
    the CANN 9.2.1 torch_npu op-plugin use-after-free that can hang the next
    NsaSelectedAttention invocation.
    """
    try:
        import vllm_ascend.vllm_ascend_C  # noqa: F401
        op = getattr(torch.ops._C_ascend, "npu_nsa_select_attention", None)
    except Exception:
        op = None
    if op is not None:
        return op(
            query.contiguous(), key.contiguous(), value.contiguous(), topk.contiguous(),
            float(scale), num_heads, block_size, num_selected,
            atten_mask=mask.contiguous(),
            actual_seq_qlen=q_ends,
            actual_seq_kvlen=kv_ends,
        )
    return torch.ops.npu.npu_nsa_select_attention(
        query, key, value, topk, float(scale), num_heads, block_size, num_selected,
        atten_mask=mask, actual_seq_qlen=q_ends, actual_seq_kvlen=kv_ends,
    )


def _warmup_nsa_select(query, key, value, scale, num_heads, block_size):
    """Prime the fixed 32-block NsaSelectedAttention tiling once per device."""
    device = query.device
    if device in _NSA_WARMED_DEVICES:
        return
    # TND layouts pass K as [T, num_kv_heads, head_dim]; the old shape[2]
    # picked head_dim (192) as the KV-head count, which made the warmup
    # call fail tiling (gSize is zero) and silently forced every request
    # back to the dense fallback.
    num_kv_heads = key.shape[1]
    warmup_t = _NSA_WARMUP_T
    warmup_q = torch.zeros(
        (warmup_t, num_heads, query.shape[-1]), device=device, dtype=query.dtype)
    warmup_k = torch.zeros(
        (warmup_t, num_kv_heads, key.shape[-1]), device=device, dtype=key.dtype)
    warmup_v = torch.zeros(
        (warmup_t, num_kv_heads, value.shape[-1]), device=device, dtype=value.dtype)
    warmup_topk = torch.arange(
        _NSA_MAX_BLOCKS_PER_CALL, dtype=torch.int32, device=device)
    warmup_topk = warmup_topk.view(1, 1, -1).repeat(warmup_t, num_kv_heads, 1).contiguous()
    warmup_mask = torch.ones((1, 1), dtype=torch.uint8, device=device)
    _nsa_select_attention_single(
        warmup_q, warmup_k, warmup_v, warmup_topk, scale, num_heads, block_size,
        _NSA_MAX_BLOCKS_PER_CALL, warmup_mask, [warmup_t], [warmup_t])
    torch.npu.synchronize()
    _NSA_WARMED_DEVICES.add(device)


def _pad_nsa_topk(topk, target):
    """Pad missing top-k slots with -1 (ignored by the CANN kernel)."""
    missing = target - topk.shape[-1]
    if missing <= 0:
        return topk.contiguous()
    pad = torch.full(
        (*topk.shape[:-1], missing), -1, dtype=topk.dtype, device=topk.device)
    return torch.cat((topk, pad), dim=-1).contiguous()


def _nsa_select_attention(query, key, value, topk, scale, num_heads,
                          block_size, num_selected, mask, q_ends, kv_ends):
    """Run NsaSelectedAttention with fixed 32-block tiles.

    Short selections are padded with -1 to 32 blocks and run in one call.
    Larger selections are split into 32-block calls and merged with their
    online-softmax statistics.
    """
    _warmup_nsa_select(query, key, value, scale, num_heads, block_size)
    q_c = query.contiguous()
    k_c = key.contiguous()
    v_c = value.contiguous()
    mask_c = mask.contiguous()
    if num_selected <= _NSA_MAX_BLOCKS_PER_CALL:
        out, smax, ssum = _nsa_select_attention_single(
            q_c, k_c, v_c, _pad_nsa_topk(topk, _NSA_MAX_BLOCKS_PER_CALL),
            scale, num_heads, block_size, _NSA_MAX_BLOCKS_PER_CALL,
            mask_c, q_ends, kv_ends)
        # A short image-first prompt can select blocks that are all future for
        # early queries.  CANN 9.2.1 then writes NaN/Inf into `out` for those
        # rows even while smax/ssum stay finite (e.g. q=249, 16 selected
        # blocks: 7968 non-finite `out` elements).  The NaN poisons the LM
        # head so greedy decoding degenerates to token id 0 ("!").  Sanitize
        # this path too; the multi-chunk path below already does the
        # equivalent nan_to_num on part_out.
        smax_f = smax[..., :1].float()
        ssum_f = ssum[..., :1].float()
        valid = torch.isfinite(smax_f) & torch.isfinite(ssum_f) & (ssum_f > 0)
        out = torch.where(
            valid, torch.nan_to_num(out.float(), nan=0.0, posinf=0.0, neginf=0.0), 0.0
        ).to(out.dtype)
        smax = torch.where(valid, smax.float(), torch.full_like(smax.float(), float("-inf")))
        ssum = torch.where(valid, ssum.float(), torch.zeros_like(ssum.float()))
        return out, smax, ssum

    merged_out = None
    merged_max = None
    merged_sum = None
    for start in range(0, num_selected, _NSA_MAX_BLOCKS_PER_CALL):
        end = min(start + _NSA_MAX_BLOCKS_PER_CALL, num_selected)
        chunk_topk = _pad_nsa_topk(topk[..., start:end],
                                   _NSA_MAX_BLOCKS_PER_CALL)
        part_out, part_max, part_sum = _nsa_select_attention_single(
            q_c, k_c, v_c, chunk_topk, scale, num_heads,
            block_size, _NSA_MAX_BLOCKS_PER_CALL, mask_c, q_ends, kv_ends)
        # A selected chunk can contain only future blocks for some early
        # queries (e.g. an image-first prompt whose short sequence selects
        # all blocks).  The ACLNN kernel then returns non-finite softmax
        # stats for that chunk.  Treat such a chunk as zero contribution;
        # otherwise 0 * NaN or NaN in the denominator poisons the whole
        # merged row (greedy decoding then degenerates to token id 0, "!").
        part_max = part_max[..., :1].float()
        part_sum = part_sum[..., :1].float()
        part_out_f = torch.nan_to_num(part_out.float(), nan=0.0, posinf=0.0, neginf=0.0)
        valid = torch.isfinite(part_max) & torch.isfinite(part_sum) & (part_sum > 0)
        safe_max = torch.where(
            valid, part_max, torch.full_like(part_max, float("-inf")))
        safe_sum = torch.where(valid, part_sum, torch.zeros_like(part_sum))
        if merged_out is None:
            merged_out = torch.where(valid, part_out_f, 0.0).to(part_out.dtype)
            merged_max = safe_max
            merged_sum = safe_sum
            continue
        new_max = torch.maximum(merged_max, safe_max)
        old_scale = torch.where(
            merged_sum > 0, torch.exp(merged_max - new_max),
            torch.zeros_like(merged_sum))
        new_scale = torch.where(
            safe_sum > 0, torch.exp(safe_max - new_max),
            torch.zeros_like(safe_sum))
        old_weight = merged_sum * old_scale
        new_weight = safe_sum * new_scale
        numerator = merged_out.float() * old_weight + part_out_f * new_weight
        denominator = old_weight + new_weight
        merged_out = torch.where(
            denominator > 0, numerator / denominator.clamp_min(1e-20), 0.0
        ).to(part_out.dtype)
        merged_sum = denominator
        merged_max = torch.where(denominator > 0, new_max, torch.full_like(new_max, float("-inf")))
    return merged_out, merged_max, merged_sum


def videonsa_mode():
    mode = os.environ.get("VLLM_ASCEND_VIDEONSA", "").strip().lower()
    if mode == "dense":
        raise RuntimeError("VideoNSA: dense mode is disabled")
    return "nsa"


def nsa_enabled():
    return videonsa_mode() == "nsa"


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
    # Bound the transient [chunk, kv_heads, group, window] score tensor.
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
    if not globals().get("_VNSA_STRICT_SELECTION_LOGGED", False):
        globals()["_VNSA_STRICT_SELECTION_LOGGED"] = True
        print(
            "[VNSA] strict_selection CANN sparse kernel T=%d H=%d G=%d BS=%d selected=%d"
            % (seq_len, num_heads, num_kv_heads, block_size, block_indices.shape[-1]),
            flush=True,
        )
    if batch > 1:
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
        attn_out, _, _ = _nsa_select_attention(
            qflat, kflat, vflat, topk, scale, num_heads, block_size, topk.shape[-1],
            mask, seq_ends, kv_ends,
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
    attn_out, _, _ = _nsa_select_attention(
        q3, k3, v3, topk, scale, num_heads, block_size, num_selected,
        mask, [int(seq_len)], [int(seq_len)],
    )
    if attn_out.dim() == 4:
        attn_out = attn_out[0]
    attn_out = attn_out.unsqueeze(0)
    o_slc = attn_out.to(q.dtype) * g_slc.unsqueeze(-1)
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

    if (q.device.type != "npu" or not hasattr(torch.ops, "npu")
            or not hasattr(torch.ops.npu, "npu_nsa_select_attention")):
        raise RuntimeError("strict VideoNSA requires the CANN NsaSelectedAttention kernel")
    if cu_seqlens is not None or isinstance(block_counts, torch.Tensor):
        raise RuntimeError("strict VideoNSA does not support varlen/tensor block_counts")
    return _selection_and_window_fused(
        q, k, v, g_slc, g_swa, block_indices, scale, block_size, window_size,
    )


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
        raw_scores = torch.einsum("bqhd,bkhd->bhqk", q * scale, k_cmp)
        attn_scores = raw_scores.masked_fill(~causal_mask, float("-inf"))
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
        # Official parallel_nsa_topk recomputes q.k for past/current blocks.
        # The compression output above masks future blocks only for its own
        # softmax/LSE; reusing that masked score for top-k made every past block
        # -inf, so true-sparse selection degenerated to an arbitrary zero-score
        # set.  Keep raw q.k here and use the compression LSE as normalizer.
        q_block = (torch.arange(seq_len) // bs).to(q.device)
        block_ids = torch.arange(num_blocks, device=q.device)
        past_mask = (block_ids[None, :] < q_block[:, None]).unsqueeze(0).unsqueeze(0)
        current_mask = (block_ids[None, :] == q_block[:, None]).unsqueeze(0).unsqueeze(0)
        full_lse = torch.logsumexp(attn_scores, dim=-1, keepdim=True)
        past_p = torch.exp(raw_scores - full_lse).masked_fill(~past_mask, 0.0)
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
        print("[VNSA] strict_three_branch executed=1 compression+selection+window", flush=True)
    return o, block_indices
