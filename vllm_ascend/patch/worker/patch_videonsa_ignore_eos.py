# SPDX-License-Identifier: Apache-2.0
"""Mask chat-turn delimiter tokens when VideoNSA is forced past EOS.

For long-output accuracy tests the request uses ignore_eos=True.  If the model
is allowed to sample its chat turn delimiters, a VideoNSA/Qwen2.5-VL checkpoint
starts a new synthetic user turn (question / prompt / template markers) after
its answer.  Masking the delimiter tokens keeps generation in assistant mode,
matching the clean continued reasoning achieved by the dense reference under
the same token mask.  The switch is explicit and only affects VideoNSA:

    VLLM_ASCEND_VIDEONSA=nsa VIDEONSA_IGNORE_EOS_MASK=1
"""

import os

from vllm.v1.worker.gpu_input_batch import InputBatch

# Qwen2.5-VL / VideoNSA chat delimiters.
_DEFAULT_BANNED_TOKENS = (151643, 151644, 151645)  # eot, im_start, im_end

_ENABLED = (
    os.getenv("VLLM_ASCEND_VIDEONSA", "").strip().lower() == "nsa"
    and os.getenv("VIDEONSA_IGNORE_EOS_MASK", "0") == "1"
)


def _banned_tokens():
    raw = os.getenv("VIDEONSA_IGNORE_EOS_BANNED_TOKENS", "").strip()
    if not raw:
        return _DEFAULT_BANNED_TOKENS
    tokens = []
    for item in raw.split(","):
        item = item.strip()
        if item:
            tokens.append(int(item))
    return tuple(tokens) if tokens else _DEFAULT_BANNED_TOKENS


def _install():
    if not _ENABLED:
        return
    original = InputBatch.add_request

    def add_request(self, request):
        sampling_params = getattr(request, "sampling_params", None)
        if (
            sampling_params is not None
            and getattr(sampling_params, "ignore_eos", False)
        ):
            existing = getattr(sampling_params, "bad_words_token_ids", None)
            existing = [list(row) for row in existing] if existing else []
            seen = {tuple(row) for row in existing}
            for token_id in _banned_tokens():
                row = [int(token_id)]
                if tuple(row) not in seen:
                    existing.append(row)
                    seen.add(tuple(row))
            sampling_params._bad_words_token_ids = existing
        return original(self, request)

    InputBatch.add_request = add_request


_install()
