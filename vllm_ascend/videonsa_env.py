# SPDX-License-Identifier: Apache-2.0
"""Consolidated feature switches for the vllm-ascend VideoNSA / Mamba adapters.

User-visible switches (keep this list short):
    VLLM_ASCEND_VIDEONSA   "nsa" (default when set) | "dense"
    VLLM_ASCEND_MAMBA      "triton" (default) | "torch" | "off"
    VLLM_ASCEND_DEBUG      "1" to enable verbose logs / dry-run / strict mode

Legacy names are still honoured (new names win) so old scripts/containers keep
working: VLLM_ASCEND_VIDEONSA_NSA[_DEBUG|_BRANCH_LOG|_NSA_STRICT|_NSA_DRYRUN],
VLLM_ASCEND_MAMBA_SSU, VLLM_ASCEND_MAMBA_SCAN.
"""

import os


def _flag(name):
    return os.environ.get(name) == "1"


def videonsa_mode():
    mode = os.environ.get("VLLM_ASCEND_VIDEONSA", "").strip().lower()
    if mode in ("nsa", "dense"):
        return mode
    return "nsa" if _flag("VLLM_ASCEND_VIDEONSA_NSA") else "dense"


def nsa_enabled():
    return videonsa_mode() == "nsa"


def debug_enabled():
    return _flag("VLLM_ASCEND_DEBUG") or _flag("VLLM_ASCEND_VIDEONSA_NSA_DEBUG")


def branch_log_enabled():
    return debug_enabled() or _flag("VLLM_ASCEND_VIDEONSA_BRANCH_LOG")


def strict_enabled():
    return debug_enabled() or strict_flag()


def strict_flag():
    return _flag("VLLM_ASCEND_VIDEONSA_NSA_STRICT")


def dryrun_enabled():
    return debug_enabled() or _flag("VLLM_ASCEND_VIDEONSA_NSA_DRYRUN")


def mamba_mode():
    mode = os.environ.get("VLLM_ASCEND_MAMBA", "").strip().lower()
    if mode in ("triton", "torch", "off"):
        return mode
    ssu = os.environ.get("VLLM_ASCEND_MAMBA_SSU", "triton")
    scan = os.environ.get("VLLM_ASCEND_MAMBA_SCAN", "triton")
    return "torch" if (ssu == "torch" and scan == "torch") else "triton"
