# SPDX-License-Identifier: Apache-2.0
"""Triton Mamba-1 prefill selective scan for Ascend.

Each program owns a (dim block, sequence) pair and runs the recurrence over the
sequence **inside the kernel** (state kept in registers), eliminating the
per-token Python/kernel-launch overhead of the PyTorch fallback. float32 math.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _scan_prefill_kernel(
    u_ptr, dt_ptr, dt_bias_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, out_ptr,
    qsl_ptr, cidx_ptr, init_ptr, state_ptr,
    dim, dstate,
    stride_u_d, stride_u_t,
    stride_dt_d, stride_dt_t,
    stride_A_d, stride_A_n,
    stride_B_g, stride_B_n, stride_B_t,
    stride_C_g, stride_C_n, stride_C_t,
    stride_z_d, stride_z_t,
    stride_out_d, stride_out_t,
    stride_state_b, stride_state_d, stride_state_n,
    HAS_Z: tl.constexpr, HAS_INIT: tl.constexpr,
    BLOCK_DIM: tl.constexpr, BLOCK_DSTATE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_m = pid_m * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    offs_n = tl.arange(0, BLOCK_DSTATE)
    mask_m = offs_m < dim
    mask_n = offs_n < dstate
    mask_mn = mask_m[:, None] & mask_n[None, :]

    start = tl.load(qsl_ptr + pid_s).to(tl.int64)
    end = tl.load(qsl_ptr + pid_s + 1).to(tl.int64)
    slot = tl.load(cidx_ptr + pid_s).to(tl.int64)

    state_off = offs_m[:, None] * stride_state_d + offs_n[None, :] * stride_state_n
    use_init = tl.load(init_ptr + pid_s) if HAS_INIT else 0
    if use_init:
        st = tl.load(state_ptr + slot * stride_state_b + state_off, mask=mask_mn, other=0.0).to(tl.float32)
    else:
        st = tl.zeros((BLOCK_DIM, BLOCK_DSTATE), dtype=tl.float32)

    A = tl.load(A_ptr + offs_m[:, None] * stride_A_d + offs_n[None, :] * stride_A_n, mask=mask_mn, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    Dv = tl.load(D_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)

    for t in range(start, end):
        x = tl.load(u_ptr + offs_m * stride_u_d + t * stride_u_t, mask=mask_m, other=0.0).to(tl.float32)
        dt = tl.load(dt_ptr + offs_m * stride_dt_d + t * stride_dt_t, mask=mask_m, other=0.0).to(tl.float32)
        dt = dt + dt_bias
        dt = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))
        Bv = tl.load(B_ptr + offs_n * stride_B_n + t * stride_B_t, mask=mask_n, other=0.0).to(tl.float32)
        Cv = tl.load(C_ptr + offs_n * stride_C_n + t * stride_C_t, mask=mask_n, other=0.0).to(tl.float32)
        st = st * tl.exp(dt[:, None] * A) + (dt[:, None] * Bv[None, :]) * x[:, None]
        y = tl.sum(st * Cv[None, :], axis=1) + x * Dv
        if HAS_Z:
            zv = tl.load(z_ptr + offs_m * stride_z_d + t * stride_z_t, mask=mask_m, other=0.0).to(tl.float32)
            y = y * (zv * tl.sigmoid(zv))
        tl.store(out_ptr + offs_m * stride_out_d + t * stride_out_t, y, mask=mask_m)

    tl.store(state_ptr + slot * stride_state_b + state_off, st, mask=mask_mn)


def selective_scan_prefill_triton(
    u, delta, A, B, C, D_=None, z_=None, delta_bias_=None, delta_softplus=False,
    query_start_loc=None, cache_indices=None, has_initial_state=None, ssm_states=None,
    **_ignored,
):
    if not delta_softplus:
        raise NotImplementedError("Triton prefill scan requires delta_softplus=True")
    if u.dim() != 2 or query_start_loc is None or ssm_states is None:
        raise NotImplementedError(
            "Triton prefill scan requires packed varlen inputs "
            "(u=[dim,total], query_start_loc, ssm_states)"
        )
    if D_ is None or delta_bias_ is None:
        raise NotImplementedError("Triton prefill scan requires D and delta_bias")
    if cache_indices is not None and cache_indices.dim() > 1:
        # APC passes (batch, max_positions) block indices; the kernel only reads
        # one state slot per sequence.
        raise NotImplementedError(
            "Triton prefill scan does not support APC cache_indices"
        )
    dim, total = u.shape
    dstate = A.shape[1]
    out = z_ if z_ is not None else delta
    Bm = B[0] if B.dim() == 3 else B
    Cm = C[0] if C.dim() == 3 else C
    z_t = z_ if z_ is not None else u

    qsl = query_start_loc.to(torch.int32) if isinstance(query_start_loc, torch.Tensor) else torch.tensor(query_start_loc, dtype=torch.int32, device=u.device)
    num_seqs = qsl.numel() - 1
    if cache_indices is None:
        cidx = torch.arange(num_seqs, device=u.device, dtype=torch.int32)
    else:
        cidx = cache_indices.reshape(-1)[:num_seqs].to(torch.int32)
    init = has_initial_state.reshape(-1)[:num_seqs] if has_initial_state is not None else None

    u_c = u.contiguous()
    dt_c = delta.contiguous()
    z_c = z_.contiguous() if z_ is not None else u_c
    out_buf = torch.empty((dim, total), dtype=out.dtype, device=out.device)

    block_dim = 32
    block_dstate = triton.next_power_of_2(dstate)
    grid = (triton.cdiv(dim, block_dim), num_seqs)
    _scan_prefill_kernel[grid](
        u_c, dt_c, delta_bias_, A, Bm, Cm, D_, z_c, out_buf,
        qsl, cidx, init if init is not None else cidx, ssm_states,
        dim, dstate,
        u_c.stride(0), u_c.stride(1),
        dt_c.stride(0), dt_c.stride(1),
        A.stride(0), A.stride(1),
        0, Bm.stride(0), Bm.stride(1),
        0, Cm.stride(0), Cm.stride(1),
        z_c.stride(0), z_c.stride(1),
        out_buf.stride(0), out_buf.stride(1),
        ssm_states.stride(0), ssm_states.stride(1), ssm_states.stride(2),
        HAS_Z=z_ is not None, HAS_INIT=init is not None,
        BLOCK_DIM=block_dim, BLOCK_DSTATE=block_dstate,
    )
    out.copy_(out_buf)
    return out
