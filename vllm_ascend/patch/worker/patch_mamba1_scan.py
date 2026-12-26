# SPDX-License-Identifier: Apache-2.0
# Wire the Ascend PyTorch Mamba-1 selective scan / state update into vLLM when
# the fused CUDA custom op is unavailable. All implementations live in
# vllm_ascend.ops.mamba.selective_scan; nothing in vllm is modified.
#
# Master switch: VLLM_ASCEND_MAMBA = triton (default) | torch | off
#   triton: Triton-Ascend prefill scan / SSU (fallback to torch on errors)
#   torch : PyTorch fallback kernels only
#   off   : do not patch vLLM at all
# Legacy per-op switches VLLM_ASCEND_MAMBA_SSU / _SCAN are still honoured.
#
# Opt-in Ascend fast path: VLLM_ASCEND_MAMBA_FAST=1 (default 0)
#   Enables the InfiniOps fused prefill scan and the contiguous-SD conv update.
#   When set and neither VLLM_ASCEND_MAMBA nor VLLM_ASCEND_MAMBA_SCAN is
#   explicit, the torch scan is selected because the fused kernel lives there.
#   Default behavior for existing models/backends is unchanged.

import os

from vllm_ascend.ops.mamba.causal_conv1d import causal_conv1d_update_vectorized
from vllm_ascend.ops.mamba.selective_scan import (
    selective_scan_fwd,
    selective_state_update,
)

_MODE = (os.environ.get("VLLM_ASCEND_MAMBA", "").strip().lower() or None)
if _MODE not in ("triton", "torch", "off"):
    _MODE = None
_FAST = os.environ.get("VLLM_ASCEND_MAMBA_FAST", "0") == "1"


def _select_state_update():
    mode = _MODE
    if mode == "torch" or (
        mode is None and os.getenv("VLLM_ASCEND_MAMBA_SSU", "triton") == "torch"
    ):
        return selective_state_update
    try:
        from vllm_ascend.ops.triton.mamba.selective_state_update import (
            selective_state_update_triton,
        )

        return selective_state_update_triton
    except Exception:
        return selective_state_update


_SCAN_FALLBACK_LOGGED = False
_SCAN_USED_TRITON = False

# vLLM's selective_scan_fn calls ops.selective_scan_fwd with 20 positional
# arguments (u, delta, A, B, C, D, z, delta_bias, delta_softplus,
# query_start_loc, cache_indices, has_initial_state, ssm_states, null_block_id,
# block_size, ...).  The Triton wrapper only takes the first 13; the trailing
# arguments are APC/chunking hints that this kernel does not implement.
_TRITON_SCAN_ARGS = 13


def _scan_dispatch(*args, **kwargs):
    """Try the Triton prefill scan, fall back to the PyTorch scan on any
    unsupported input (e.g. delta_softplus=False) or compile/runtime error."""
    global _SCAN_FALLBACK_LOGGED, _SCAN_USED_TRITON
    try:
        from vllm_ascend.ops.triton.mamba.selective_scan import (
            selective_scan_prefill_triton,
        )

        out = selective_scan_prefill_triton(*args[:_TRITON_SCAN_ARGS], **kwargs)
        if not _SCAN_USED_TRITON:
            _SCAN_USED_TRITON = True
            print("[MAMBA] prefill scan backend = triton-ascend", flush=True)
        return out
    except Exception as exc:  # noqa: BLE001 - diagnostic fallback
        if not _SCAN_FALLBACK_LOGGED:
            _SCAN_FALLBACK_LOGGED = True
            print(f"[MAMBA] triton scan failed ({type(exc).__name__}: {exc}); "
                  f"falling back to torch scan", flush=True)
        return selective_scan_fwd(*args, **kwargs)


def _select_scan():
    mode = _MODE
    scan_env = os.getenv("VLLM_ASCEND_MAMBA_SCAN")
    if mode == "torch" or (
        mode is None and (scan_env or "triton") == "torch"
    ):
        return selective_scan_fwd
    # Opt-in fast path: the fused InfiniOps scan is reached through the torch
    # scan implementation, so select it unless the user explicitly chose a
    # legacy scan backend.
    if _FAST and mode is None and scan_env is None:
        return selective_scan_fwd
    return _scan_dispatch


def apply_patch():
    if _MODE == "off":
        print("[MAMBA] VLLM_ASCEND_MAMBA=off; skipping vllm-ascend mamba adapters",
              flush=True)
        return
    if _FAST:
        print("[MAMBA] fast path enabled (InfiniOps prefill scan + partial conv fast path)",
              flush=True)
    import vllm._custom_ops as _custom_ops
    from vllm.model_executor.layers.mamba import mamba_mixer
    from vllm.model_executor.layers.mamba.ops import ssu_dispatch

    state_update = _select_state_update()
    _custom_ops.selective_scan_fwd = _select_scan()
    mamba_mixer.selective_state_update = state_update
    mamba_mixer.causal_conv1d_update = causal_conv1d_update_vectorized
    ssu_dispatch.selective_state_update = state_update


apply_patch()
