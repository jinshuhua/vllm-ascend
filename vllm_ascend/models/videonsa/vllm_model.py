# SPDX-License-Identifier: Apache-2.0
"""vLLM model entry for Enxin/VideoNSA.

For text tokens VideoNSA uses dense attention (NSA only applies to vision
tokens), so the vLLM serving path reuses Qwen2.5-VL's paged attention. The
VideoNSA-specific NSA gate projections are dropped at weight-load time by
`patch_vllm_mappers`.

The eager NSA attention for vision tokens lives in
`vllm_ascend.models.videonsa.attention` (validated offline on NPU); wiring it
into vLLM's paged KV cache is tracked separately.
"""

import os

import torch

from vllm_ascend.videonsa_env import debug_enabled, nsa_enabled

from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration



class VideoNSAForConditionalGeneration(Qwen2_5_VLForConditionalGeneration):
    """Registered architecture for Enxin/VideoNSA checkpoints."""

    packed_modules_mapping = Qwen2_5_VLForConditionalGeneration.packed_modules_mapping

    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if not nsa_enabled():
            return
        from vllm.model_executor.models.utils import WeightsMapper

        from vllm_ascend.models.videonsa.vllm_attention import install_video_nsa_attention

        # Keep the NSA gate projections during weight loading (the global patch
        # drops them for the dense path).
        self.hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_prefix={
                "model.language_model.": "language_model.model.",
                "model.visual.": "visual.",
                "lm_head.": "language_model.lm_head.",
                "model.": "language_model.model.",
            }
        )
        self._vnsa_holder = {}
        install_video_nsa_attention(self, vllm_config.model_config.model, holder=self._vnsa_holder)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        holder = getattr(self, "_vnsa_holder", None)
        if holder is not None and nsa_enabled():
            from vllm_ascend.ops.nsa.vllm_attention import detect_vision_from_positions

            mask = detect_vision_from_positions(positions)
            holder["mask"] = mask
            # Do not call mask.any() here: it is a device-to-host sync in the
            # decode step and breaks NPU graph capture (107027).
            holder["any"] = mask is not None
            if (debug_enabled()
                    and not getattr(self, "_vnsa_fwd_logged", False)):
                if not torch.compiler.is_compiling():
                    print(f"[VNSA] forward positions={None if positions is None else tuple(positions.shape)} "
                          f"mask={mask is not None}", flush=True)
                self._vnsa_fwd_logged = True
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
