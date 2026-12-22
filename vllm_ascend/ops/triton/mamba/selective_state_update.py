# SPDX-License-Identifier: Apache-2.0
"""Minimal Triton selective_state_update for Mamba-1 decode on Ascend.

A simplified kernel (no speculative decoding / stochastic rounding) that keeps
float32 math, matching the PyTorch reference. One program per (dim block, batch)
with a single head (Mamba-1).
"""

import os

import torch
import triton
import triton.language as tl

from vllm.v1.attention.backends.utils import PAD_SLOT_ID


# Decode grid is (ceil(dim / block_dim), batch).  dim=4096 for mamba-1.4b
# (hidden 2048 x expand 2), so the default 128 launches 512 programs/layer.
# Larger blocks reuse the A/state tile more and cut launch waves; tune on card.
def _round_pow2(value: int) -> int:
    return 1 << max(0, value - 1).bit_length()


# tl.arange requires a power of two.
_SSU_BLOCK_DIM = max(32, _round_pow2(int(os.getenv("VLLM_ASCEND_SSU_BLOCK_DIM", "128"))))


@triton.jit
def _ssu_kernel(
    state_ptr, x_ptr, dt_ptr, dt_bias_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, out_ptr,
    src_ptr, dst_ptr,
    dim, dstate,
    stride_state_b, stride_state_d, stride_state_n,
    stride_x_b, stride_x_d,
    stride_dt_b, stride_dt_d,
    stride_A_d, stride_A_n,
    stride_B_b, stride_C_b,
    stride_z_b, stride_z_d, stride_out_b, stride_out_d,
    HAS_Z: tl.constexpr, BLOCK_DIM: tl.constexpr, BLOCK_DSTATE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = pid_m * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    offs_n = tl.arange(0, BLOCK_DSTATE)
    mask_m = offs_m < dim
    mask_n = offs_n < dstate
    mask_mn = mask_m[:, None] & mask_n[None, :]

    src = tl.load(src_ptr + pid_b).to(tl.int64)
    dst = tl.load(dst_ptr + pid_b).to(tl.int64)

    state_off = offs_m[:, None] * stride_state_d + offs_n[None, :] * stride_state_n
    st = tl.load(state_ptr + src * stride_state_b + state_off, mask=mask_mn, other=0.0).to(tl.float32)

    dt = tl.load(dt_ptr + pid_b * stride_dt_b + offs_m * stride_dt_d, mask=mask_m, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    dt = dt + dt_bias
    dt = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))

    A = tl.load(A_ptr + offs_m[:, None] * stride_A_d + offs_n[None, :] * stride_A_n, mask=mask_mn, other=0.0).to(tl.float32)
    Bv = tl.load(B_ptr + pid_b * stride_B_b + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    Cv = tl.load(C_ptr + pid_b * stride_C_b + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + pid_b * stride_x_b + offs_m * stride_x_d, mask=mask_m, other=0.0).to(tl.float32)

    st = st * tl.exp(dt[:, None] * A) + (dt[:, None] * Bv[None, :]) * xv[:, None]
    y = tl.sum(st * Cv[None, :], axis=1)

    Dv = tl.load(D_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    y = y + xv * Dv
    if HAS_Z:
        zv = tl.load(z_ptr + pid_b * stride_z_b + offs_m * stride_z_d, mask=mask_m, other=0.0).to(tl.float32)
        y = y * (zv * tl.sigmoid(zv))

    tl.store(out_ptr + pid_b * stride_out_b + offs_m * stride_out_d, y, mask=mask_m)
    tl.store(state_ptr + dst * stride_state_b + state_off, st, mask=mask_mn)


def selective_state_update_triton(
    state, x, dt, A, B, C, D, dt_bias, z=None, dt_softplus=False,
    state_batch_indices=None, dst_state_batch_indices=None,
    null_block_id=PAD_SLOT_ID, out=None, num_accepted_tokens=None,
    cu_seqlens=None, is_blackwell=False, **_ignored,
):
    if dt_softplus is not True:
        raise NotImplementedError("Triton SSU only supports dt_softplus=True")
    if state.dim() != 3:
        raise NotImplementedError("expected state (num_states, dim, dstate)")
    if x.dim() != 2:
        raise NotImplementedError("expected x (batch, dim)")
    if num_accepted_tokens is not None or cu_seqlens is not None:
        raise NotImplementedError("speculative decoding not supported")

    num_seqs, dim = x.shape
    _, _, dstate = state.shape
    if state_batch_indices is None:
        src = torch.arange(num_seqs, device=x.device, dtype=torch.int32)
    else:
        src = state_batch_indices.reshape(-1)[:num_seqs].to(torch.int32)
    dst = src if dst_state_batch_indices is None else dst_state_batch_indices.reshape(-1)[:num_seqs].to(torch.int32)

    out_ = out if out is not None else torch.empty_like(x)
    has_z = z is not None
    z_t = z if has_z else x
    block_dstate = triton.next_power_of_2(dstate)
    block_dim = _SSU_BLOCK_DIM
    grid = (triton.cdiv(dim, block_dim), num_seqs)
    _ssu_kernel[grid](
        state, x, dt, dt_bias, A, B, C, D, z_t, out_, src, dst,
        dim, dstate,
        state.stride(0), state.stride(1), state.stride(2),
        x.stride(0), x.stride(1),
        dt.stride(0), dt.stride(1),
        A.stride(0), A.stride(1),
        B.stride(0), C.stride(0),
        z_t.stride(0), z_t.stride(1), out_.stride(0), out_.stride(1),
        HAS_Z=has_z, BLOCK_DIM=block_dim, BLOCK_DSTATE=block_dstate,
    )
    return out_
