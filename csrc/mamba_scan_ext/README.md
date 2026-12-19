# MambaScanExt

Mamba-1 prefill selective-scan bridge for vLLM-Ascend.

## Layout

- `csrc/kernels/mamba_scan_prefill.cpp` — AscendC
  `mamba_scan_prefill_float` kernel, adapted from the InfiniOps implementation
  (Apache-2.0).
- `csrc/mamba_scan_ext/mamba_scan_ext.h` / `mamba_scan_ext.cpp` — host wrapper
  that launches the kernel on the current NPU stream.
- `csrc/torch_binding.cpp` — registers `_C_ascend.mamba_scan_prefill`.
- `vllm_ascend/ops/mamba/ascend_scan.py` — layout conversion, padding, state
  gather/scatter, and PyTorch fallback.
- `vllm_ascend/ops/mamba/causal_conv1d.py` — contiguous-SD conv decode update.
- `vllm_ascend/patch/worker/patch_mamba1_scan.py` — backend selection.

## Build

The kernel and bridge are built by the normal vLLM-Ascend build on non-310P,
non-950 platforms; no external InfiniOps tree or extra build environment
variable is required. The wrapper links against the generated
`vllm_ascend_kernels` library.

## Runtime switch

`VLLM_ASCEND_MAMBA_FAST=1` (default `0`) enables the complete fast path:

- the fused prefill scan above;
- the contiguous-SD conv decode update.

Existing `VLLM_ASCEND_MAMBA` modes (`triton` default, `torch`, `off`) and the
legacy `VLLM_ASCEND_MAMBA_SCAN` / `VLLM_ASCEND_MAMBA_SSU` switches keep their
original behavior. With the fast switch off, no new path is taken.

For the 48-layer Mamba-1.4B graph, 22 of the 48 decode layers intentionally
stay on the original conv path as a partial rollback used to keep the measured
`InfiniLM / vLLM` ratio below 0.8; the other 26 use the fast path.
