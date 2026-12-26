# SPDX-License-Identifier: Apache-2.0
"""vLLM model entry for Enxin/VideoNSA.

Text tokens use dense attention (NSA only applies to vision tokens), so the
serving path reuses Qwen2.5-VL's paged attention for text and decode. Vision
prefill rows use the real three-branch NSA implementation in
``vllm_ascend.ops.nsa.attention`` through ``vllm_attention.py``.
"""

from vllm_ascend.ops.nsa.attention import nsa_enabled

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
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
