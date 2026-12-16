# SPDX-License-Identifier: Apache-2.0
# Keep the Mamba-1 / VideoNSA weight adaptation confined to vllm-ascend by
# *extending* (not replacing) vLLM's weight-name mappers at runtime.
#
# 1) state-spaces/mamba-1.4b uses `backbone.embedding.*`; vLLM expects
#    `backbone.embeddings.*`.
# 2) VideoNSA carries NSA gate projections (`self_attn.g_proj_1/2`) that dense
#    Qwen2.5-VL does not have; drop only those keys.
#
# Other models that share these classes keep their upstream mappings because the
# original mapper is preserved and our rules are merged on top of it.

from vllm.model_executor.models import mamba, qwen2_5_vl
from vllm.model_executor.models.utils import WeightsMapper


def _register_extra(cls, extra: WeightsMapper) -> None:
    existing = getattr(cls, "hf_to_vllm_mapper", None)
    if isinstance(existing, WeightsMapper):
        # `existing | extra` keeps every upstream rule and lets ours win on
        # exact duplicate keys.
        cls.hf_to_vllm_mapper = existing | extra
    else:
        cls.hf_to_vllm_mapper = extra


def apply_patch() -> None:
    _register_extra(
        mamba.MambaForCausalLM,
        WeightsMapper(
            orig_to_new_substr={
                ".A_log": ".A",
                "backbone.embedding.": "backbone.embeddings.",
            }
        ),
    )

    _register_extra(
        qwen2_5_vl.Qwen2_5_VLForConditionalGeneration,
        WeightsMapper(
            orig_to_new_substr={
                ".self_attn.g_proj_1": None,
                ".self_attn.g_proj_2": None,
            }
        ),
    )


apply_patch()
