# SPDX-License-Identifier: Apache-2.0
"""Bridge to the InfiniOps/InfiniLM fused Mamba-1 prefill scan on Ascend.

The AscendC ``mamba_scan_prefill_float`` kernel keeps each channel tile's
recurrent state in UB and walks the time axis inside one kernel launch.  This
is the same kernel InfiniLM uses; vLLM's channels-first packed tensors are
converted to the kernel's [batch, time, channel] layout here.

The kernel is registered as ``torch.ops._C_ascend.mamba_scan_prefill`` when
``vllm_ascend_C`` is built with the optional InfiniOps bridge.  If the package
was built without it, or the input layout is unsupported, ``try_infiniops_scan``
returns None and the caller keeps the PyTorch scan fallback.
"""

import os

import torch
import torch.nn.functional as F

_OP = None
_OP_TRIED = False


def _get_op():
    global _OP, _OP_TRIED
    if _OP_TRIED:
        return _OP
    _OP_TRIED = True
    try:
        import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401

        _OP = torch.ops._C_ascend.mamba_scan_prefill
        print(f"[MAMBA] InfiniOps prefill scan op = {_OP}", flush=True)
    except Exception:  # optional acceleration; keep the torch path working
        _OP = None
    return _OP


def _zero_padded_pack(src, lengths, max_len):
    """Pack channels-first ``src`` into [num_seqs, max_len, out_len]."""
    num_seqs = len(lengths)
    out = torch.zeros((num_seqs, max_len, src.shape[0]), device=src.device, dtype=src.dtype)
    src_tc = src.transpose(0, 1).contiguous()
    pos = 0
    for s, length in enumerate(lengths):
        if length:
            out[s, :length] = src_tc[pos : pos + length]
        pos += length
    return out


def _unpack_padded(out, src, lengths):
    pos = 0
    for s, length in enumerate(lengths):
        if length:
            src[:, pos : pos + length].copy_(out[s, :length].transpose(0, 1))
        pos += length


def try_infiniops_scan(
    u,
    delta,
    A,
    Bm,
    Cm,
    D_,
    z_,
    delta_bias_,
    delta_softplus,
    query_start_loc,
    cache_indices,
    has_initial_state,
    ssm_states,
    out,
    num_seqs,
    lengths,
    max_len,
):
    """Return ``out`` if the fused prefill scan handled this call, else None."""
    if os.environ.get("VLLM_ASCEND_MAMBA_FAST", "0") != "1":
        return None
    if z_ is None or D_ is None or ssm_states is None:
        return None
    if not hasattr(torch, "npu") or u.device.type != "npu":
        return None
    if u.dim() != 2 or delta.dim() != 2 or z_.dim() != 2:
        return None
    if A.dim() != 2 or Bm.dim() != 2 or Cm.dim() != 2 or D_.dim() != 1:
        return None
    if ssm_states.dim() != 3:
        return None
    if min(lengths) <= 0 or max_len <= 0:
        return None
    if cache_indices is not None and cache_indices.dim() != 1:
        return None
    if has_initial_state is not None and has_initial_state.dim() != 1:
        return None
    if u.dtype != torch.float32 or delta.dtype != torch.float32:
        return None
    if A.dtype != torch.float32 or Bm.dtype != torch.float32 or Cm.dtype != torch.float32:
        return None
    if D_.dtype != torch.float32 or z_.dtype != torch.float32:
        return None
    if delta_bias_ is not None and delta_bias_.dtype != torch.float32:
        return None
    if ssm_states.dtype != torch.float32 or out.dtype != torch.float32:
        return None
    op = _get_op()
    if op is None:
        return None

    device = u.device
    dim = u.shape[0]
    dstate = A.shape[1]
    if dstate > 32:
        return None
    if Bm.shape[0] != dstate or Cm.shape[0] != dstate:
        return None
    if cache_indices is None:
        cidx = torch.arange(num_seqs, device=device, dtype=torch.long)
    else:
        cidx = cache_indices.reshape(-1)[:num_seqs].long().to(device)

    equal_length = max_len * num_seqs == u.shape[1] and min(lengths) == max_len
    if equal_length:
        x_pad = u.transpose(0, 1).contiguous().view(num_seqs, max_len, dim)
        dt_pad = delta.transpose(0, 1).contiguous().view(num_seqs, max_len, dim)
        gate_pad = z_.transpose(0, 1).contiguous().view(num_seqs, max_len, dim)
        b_pad = Bm.transpose(0, 1).contiguous().view(num_seqs, max_len, dstate)
        c_pad = Cm.transpose(0, 1).contiguous().view(num_seqs, max_len, dstate)
        sp = dt_pad
        if delta_bias_ is not None:
            sp = sp + delta_bias_.view(1, 1, dim)
        if delta_softplus:
            sp = F.softplus(sp)
        sp = sp.contiguous()
    else:
        x_pad = _zero_padded_pack(u, lengths, max_len)
        dt_pad = _zero_padded_pack(delta, lengths, max_len)
        gate_pad = _zero_padded_pack(z_, lengths, max_len)
        b_pad = _zero_padded_pack(Bm, lengths, max_len)
        c_pad = _zero_padded_pack(Cm, lengths, max_len)
        sp = dt_pad
        if delta_bias_ is not None:
            sp = sp + delta_bias_.view(1, 1, dim)
        if delta_softplus:
            sp = F.softplus(sp)
        # Padded positions must leave the recurrent state unchanged.
        for s, length in enumerate(lengths):
            if length < max_len:
                sp[s, length:] = 0
        sp = sp.contiguous()

    state = torch.zeros(
        (num_seqs, dstate, dim), device=device, dtype=torch.float32
    )
    if has_initial_state is not None:
        rows = ssm_states.index_select(0, cidx).to(torch.float32).transpose(1, 2)
        mask = (
            has_initial_state.reshape(-1)[:num_seqs]
            .to(device=device, dtype=torch.bool)
        )
        if mask.numel() == num_seqs:
            state = torch.where(mask[:, None, None], rows, state)

    out_pad = torch.empty_like(x_pad)
    a_t = A.transpose(0, 1).contiguous()
    d_vec = D_.contiguous()
    op(out_pad, sp, x_pad, b_pad, c_pad, a_t, d_vec, gate_pad, state)

    if equal_length:
        out.copy_(out_pad.view(num_seqs * max_len, dim).transpose(0, 1))
    else:
        _unpack_padded(out_pad, out, lengths)
    ssm_states.index_copy_(
        0, cidx, state.transpose(1, 2).to(ssm_states.dtype)
    )
    return out
