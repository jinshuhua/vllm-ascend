# SPDX-License-Identifier: Apache-2.0
"""PyTorch Mamba-1 selective scan / state update for Ascend.

This is a correctness-first, memory-bounded fallback used when the fused CUDA
`selective_scan_fwd` op (or a Triton-Ascend kernel) is unavailable.

`selective_scan_fwd` is vectorized across sequences and processes the time axis
in chunks, so for a prefill batch of N sequences it runs `max_len` steps per
layer (each vectorized over the batch) instead of iterating over every packed
token. `selective_scan_reference` is the plain per-token implementation kept as
an oracle for tests.

Semantics follow vLLM's `Triton`/CUDA selective scan:
    state_t = state_{t-1} * exp(dt_t * A) + (dt_t * B_t) * x_t
    y_t     = sum(state_t * C_t) + D * x_t
    y_t     = y_t * silu(z_t)                       (if z is provided)
"""

import os

import torch
import torch.nn.functional as F

_MAMBA_FAST = os.getenv("VLLM_ASCEND_MAMBA_FAST", "0") == "1"
if _MAMBA_FAST:
    try:
        from vllm_ascend.ops.mamba.ascend_scan import try_infiniops_scan
    except Exception:  # optional acceleration; keep the torch path working
        try_infiniops_scan = None
else:
    try_infiniops_scan = None

NULL_BLOCK_ID = -1

# Upper bound on the padded [num_seqs, dim, chunk] working tensors per chunk.
_SCAN_CHUNK_TOKENS = max(64, int(os.getenv("VLLM_ASCEND_MAMBA_CHUNK", "1024")))
# Time block used to hoist exp(dt*A) / (dt*B)*x in the equal-length path.
# Larger TB amortises the hoisted tensors but grows [batch, TB, dim, dstate].
_EQUAL_LEN_TB = max(8, int(os.getenv("VLLM_ASCEND_MAMBA_TB", "32")))


def _as_int_list(value):
    if isinstance(value, torch.Tensor):
        return [int(v) for v in value.reshape(-1).tolist()]
    return [int(v) for v in value]


def _as_index(value, count, device):
    if value is None:
        return torch.arange(count, device=device)
    if isinstance(value, torch.Tensor):
        return value.reshape(-1)[:count].long().to(device)
    return torch.as_tensor(value, dtype=torch.long, device=device)[:count]


def _as_bool_mask(value, count, device):
    if isinstance(value, torch.Tensor):
        return value.reshape(-1)[:count].to(device).bool()
    return torch.as_tensor(value, dtype=torch.bool, device=device)[:count]


def _selective_scan_reference(
    u,
    delta,
    A,
    B,
    C,
    D_=None,
    z_=None,
    delta_bias_=None,
    delta_softplus=False,
    query_start_loc=None,
    cache_indices=None,
    has_initial_state=None,
    ssm_states=None,
):
    """Plain per-token recurrence. Slow; kept as a numerical oracle."""
    x = u
    dt = delta
    dim, total = x.shape
    dstate = A.shape[1]

    Bm = B[0] if B.dim() == 3 else B
    Cm = C[0] if C.dim() == 3 else C
    out = z_ if z_ is not None else delta

    qsl = _as_int_list(query_start_loc) if query_start_loc is not None else [0, total]
    A_f = A.float()
    for s in range(len(qsl) - 1):
        start, end = qsl[s], qsl[s + 1]
        if end <= start:
            continue
        idx = _as_index(cache_indices, len(qsl) - 1, x.device)[s] if cache_indices is not None else s
        idx = int(idx.item()) if isinstance(idx, torch.Tensor) else int(idx)
        use_init = False
        if has_initial_state is not None:
            h = _as_bool_mask(has_initial_state, len(qsl) - 1, x.device)[s]
            use_init = bool(h.item())
        if use_init and ssm_states is not None:
            state = ssm_states[idx].float()
        else:
            state = torch.zeros((dim, dstate), device=x.device, dtype=torch.float32)

        for t in range(start, end):
            dt_t = dt[:, t].float()
            if delta_bias_ is not None:
                dt_t = dt_t + delta_bias_.float()
            if delta_softplus:
                dt_t = F.softplus(dt_t)
            state = state * torch.exp(dt_t[:, None] * A_f)
            state = state + (dt_t[:, None] * Bm[:, t].float()[None, :]) * x[:, t].float()[:, None]
            y = (state * Cm[:, t].float()[None, :]).sum(-1)
            if D_ is not None:
                y = y + D_.float() * x[:, t].float()
            if z_ is not None:
                y = y * F.silu(z_[:, t].float())
            out[:, t] = y.to(out.dtype)

        if ssm_states is not None:
            ssm_states[idx] = state.to(ssm_states.dtype)

    return out



_EQUAL_LEN_GROUP = 16


def _selective_scan_equal_length(
    u, delta, A, Bm, Cm, D_, z_, delta_bias_, delta_softplus, qsl,
    cache_indices, has_initial_state, ssm_states, out, num_seqs, seq_len,
):
    """Sequential-but-hoisted scan for equal-length prefill sequences.

    Mamba-1's recurrence is inherently sequential over time: ``|A|`` can reach
    hundreds (``A = -exp(A_log)``) while ``dt`` is tiny, so the log-space cumsum
    form used previously overflows once the per-chunk decay exceeds ~60. Here we
    keep the exact recurrence, but hoist softplus/SiLU into single vectorized
    passes and precompute ``exp(dt*A)`` and ``(dt*B)*x`` per time-block. That
    cuts the per-step work from ~17 kernels to ~6 while remaining stable for any
    decay magnitude (``exp(dt*A)`` is always in ``(0, 1]``).
    """
    dim = u.shape[0]
    dstate = A.shape[1]
    device = u.device
    total = num_seqs * seq_len

    if cache_indices is None:
        cidx = torch.arange(num_seqs, device=device)
    else:
        cidx = _as_index(cache_indices, num_seqs, device)

    u_f = u.contiguous().float()
    dt_f = delta.contiguous().float()
    if delta_bias_ is not None:
        dt_f = dt_f + delta_bias_.float()[:, None]
    if delta_softplus:
        dt_f = F.softplus(dt_f)
    B_f = Bm.contiguous().float()
    C_f = Cm.contiguous().float()
    z_f = z_.contiguous().float() if z_ is not None else None
    if z_f is not None:
        z_f = z_f * torch.sigmoid(z_f)
    A_f = A.float()
    D_f = D_.float() if D_ is not None else None
    out_n = torch.empty((num_seqs, seq_len, dim), device=device, dtype=torch.float32)
    init_mask = _as_bool_mask(has_initial_state, num_seqs, device) if has_initial_state is not None else None

    for g_start in range(0, num_seqs, _EQUAL_LEN_GROUP):
        g_end = min(g_start + _EQUAL_LEN_GROUP, num_seqs)
        g_count = g_end - g_start
        tok0 = g_start * seq_len
        tok1 = g_end * seq_len
        u_g = u_f[:, tok0:tok1].view(dim, g_count, seq_len).permute(1, 2, 0).contiguous()
        dt_g = dt_f[:, tok0:tok1].view(dim, g_count, seq_len).permute(1, 2, 0).contiguous()
        B_g = B_f[:, tok0:tok1].view(dstate, g_count, seq_len).permute(1, 2, 0).contiguous()
        C_g = C_f[:, tok0:tok1].view(dstate, g_count, seq_len).permute(1, 2, 0).contiguous()
        z_g = (
            z_f[:, tok0:tok1].view(dim, g_count, seq_len).permute(1, 2, 0).contiguous()
            if z_f is not None else None
        )

        if ssm_states is not None and init_mask is not None:
            state = ssm_states.index_select(0, cidx[g_start:g_end]).float()
            state = torch.where(init_mask[g_start:g_end, None, None], state, torch.zeros_like(state))
        else:
            # No ``has_initial_state`` mask means "fresh prefill": start at zero,
            # matching both the reference oracle and the general packed path.
            state = torch.zeros((g_count, dim, dstate), device=device, dtype=torch.float32)

        for c0 in range(0, seq_len, _EQUAL_LEN_TB):
            c1 = min(c0 + _EQUAL_LEN_TB, seq_len)
            d = dt_g[:, c0:c1]
            x = u_g[:, c0:c1]
            # exp(dt*A) in (0, 1] and (dt*B)*x are finite for any decay, so the
            # explicit recurrence below never overflows.
            e = torch.exp(d.unsqueeze(-1) * A_f)
            uu = (d.unsqueeze(-1) * B_g[:, c0:c1].unsqueeze(2)) * x.unsqueeze(-1)
            c_blk = C_g[:, c0:c1]
            for t in range(c1 - c0):
                state = state * e[:, t] + uu[:, t]
                y = (state * c_blk[:, t].unsqueeze(1)).sum(-1)
                if D_f is not None:
                    y = y + x[:, t] * D_f
                if z_g is not None:
                    y = y * z_g[:, c0 + t]
                out_n[g_start:g_end, c0 + t] = y

        if ssm_states is not None:
            ssm_states.index_copy_(0, cidx[g_start:g_end], state.to(ssm_states.dtype))

    out.copy_(out_n.permute(2, 0, 1).reshape(dim, total).to(out.dtype))
    return out




def selective_scan_fwd(
    u,
    delta,
    A,
    B,
    C,
    D_=None,
    z_=None,
    delta_bias_=None,
    delta_softplus=False,
    query_start_loc=None,
    cache_indices=None,
    has_initial_state=None,
    ssm_states=None,
    null_block_id=None,
    block_size=1024,
    block_idx_first_scheduled_token=None,
    block_idx_last_scheduled_token=None,
    initial_state_idx=None,
    cu_chunk_seqlen=None,
    last_chunk_indices=None,
    **_ignored,
):
    """Batch-vectorized, chunked selective scan."""
    x = u
    dim, total = x.shape
    if total == 0:
        return z_ if z_ is not None else delta

    dstate = A.shape[1]
    Bm = B[0] if B.dim() == 3 else B
    Cm = C[0] if C.dim() == 3 else C
    out = z_ if z_ is not None else delta

    qsl = _as_int_list(query_start_loc) if query_start_loc is not None else [0, total]
    num_seqs = len(qsl) - 1
    if num_seqs <= 0:
        return out
    lengths = [qsl[s + 1] - qsl[s] for s in range(num_seqs)]
    max_len = max(lengths)
    if max_len <= 0:
        return out
    if (
        try_infiniops_scan is not None
        and _MAMBA_FAST
        and z_ is not None
        and block_idx_first_scheduled_token is None
        and block_idx_last_scheduled_token is None
        and initial_state_idx is None
        and cu_chunk_seqlen is None
        and last_chunk_indices is None
    ):
        fast = try_infiniops_scan(
            u, delta, A, Bm, Cm, D_, z_, delta_bias_, delta_softplus,
            qsl, cache_indices, has_initial_state, ssm_states, out,
            num_seqs, lengths, max_len,
        )
        if fast is not None:
            return fast
    if num_seqs > 0 and max_len > 1 and min(lengths) == max_len:
        return _selective_scan_equal_length(
            u, delta, A, Bm, Cm, D_, z_, delta_bias_, delta_softplus, qsl,
            cache_indices, has_initial_state, ssm_states, out, num_seqs, max_len,
        )

    device = x.device
    A_f = A.float()
    D_f = D_.float() if D_ is not None else None
    u_f = x.float()
    dt_f = delta.float()
    B_f = Bm.float()
    C_f = Cm.float()
    z_f = z_.float() if z_ is not None else None

    if ssm_states is not None:
        cidx = _as_index(cache_indices, num_seqs, device) if cache_indices is not None else torch.arange(
            num_seqs, device=device
        )
        if has_initial_state is not None:
            states = ssm_states.index_select(0, cidx).float()
            h = _as_bool_mask(has_initial_state, num_seqs, device)
            states = torch.where(h[:, None, None], states, torch.zeros_like(states))
        else:
            states = torch.zeros((num_seqs, dim, dstate), device=device, dtype=torch.float32)
    else:
        cidx = None
        states = torch.zeros((num_seqs, dim, dstate), device=device, dtype=torch.float32)

    for chunk_start in range(0, max_len, _SCAN_CHUNK_TOKENS):
        chunk_end = min(chunk_start + _SCAN_CHUNK_TOKENS, max_len)
        chunk_len = chunk_end - chunk_start

        token_idx = torch.zeros((num_seqs, chunk_len), dtype=torch.long, device=device)
        valid = torch.zeros((num_seqs, chunk_len), dtype=torch.bool, device=device)
        for s in range(num_seqs):
            lo = chunk_start
            hi = min(lengths[s], chunk_end)
            if hi > lo:
                token_idx[s, lo - chunk_start : hi - chunk_start] = torch.arange(
                    qsl[s] + lo, qsl[s] + hi, device=device
                )
                valid[s, lo - chunk_start : hi - chunk_start] = True

        flat_idx = token_idx.reshape(-1)

        def _gather_padded(t):
            return t.index_select(1, flat_idx).reshape(t.shape[0], num_seqs, chunk_len).permute(1, 0, 2)

        u_c = _gather_padded(u_f)
        dt_c = _gather_padded(dt_f)
        if delta_bias_ is not None:
            dt_c = dt_c + delta_bias_.float()[None, :, None]
        if delta_softplus:
            dt_c = F.softplus(dt_c)
        B_c = _gather_padded(B_f)
        C_c = _gather_padded(C_f)
        z_c = _gather_padded(z_f) if z_f is not None else None

        y_c = torch.zeros((num_seqs, dim, chunk_len), device=device, dtype=torch.float32)
        for t in range(chunk_len):
            valid_t = valid[:, t]
            dt_t = dt_c[:, :, t]
            b_t = B_c[:, :, t]
            c_t = C_c[:, :, t]
            x_t = u_c[:, :, t]

            new_state = states * torch.exp(dt_t[:, :, None] * A_f[None])
            new_state = new_state + (dt_t[:, :, None] * b_t[:, None, :]) * x_t[:, :, None]

            y = (new_state * c_t[:, None, :]).sum(-1)
            if D_f is not None:
                y = y + D_f[None, :] * x_t
            if z_c is not None:
                y = y * F.silu(z_c[:, :, t])

            mask = valid_t[:, None]
            states = torch.where(mask[:, :, None], new_state, states)
            y_c[:, :, t] = torch.where(mask, y, torch.zeros_like(y))

        for s in range(num_seqs):
            lo = chunk_start
            hi = min(lengths[s], chunk_end)
            if hi > lo:
                out[:, qsl[s] + lo : qsl[s] + hi] = y_c[s, :, lo - chunk_start : hi - chunk_start].to(out.dtype)

    if ssm_states is not None and cidx is not None:
        ssm_states.index_copy_(0, cidx, states.to(ssm_states.dtype))

    return out


def selective_state_update(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    dt_bias=None,
    z=None,
    dt_softplus=False,
    state_batch_indices=None,
    dst_state_batch_indices=None,
    null_block_id=NULL_BLOCK_ID,
    out=None,
    num_accepted_tokens=None,
    cu_seqlens=None,
    is_blackwell=False,
    **_ignored,
):
    """Batch-vectorized single-step state update (decode)."""
    num_seqs, _ = x.shape
    out_ = out if out is not None else torch.empty_like(x)

    src = _as_index(state_batch_indices, num_seqs, x.device)
    dst = src if dst_state_batch_indices is None else _as_index(dst_state_batch_indices, num_seqs, x.device)

    dtn = dt.float()
    if dt_bias is not None:
        dtn = dtn + dt_bias.float()
    if dt_softplus:
        dtn = F.softplus(dtn)

    valid = (src != null_block_id) & (src >= 0)
    safe_src = torch.where(valid, src, torch.zeros_like(src))
    states = state.index_select(0, safe_src).float()

    new_state = states * torch.exp(dtn[:, :, None] * A.float()[None])
    new_state = new_state + (dtn[:, :, None] * B.float()[:, None, :]) * x.float()[:, :, None]

    y = (new_state * C.float()[:, None, :]).sum(-1)
    if D is not None:
        y = y + D.float() * x.float()
    if z is not None:
        y = y * F.silu(z.float())

    out_.copy_(y.to(out_.dtype))
    if valid.any():
        state.index_copy_(0, dst[valid], new_state[valid].to(state.dtype))
    return out_


# Public alias used by tests as the numerical oracle.
selective_scan_reference = _selective_scan_reference
