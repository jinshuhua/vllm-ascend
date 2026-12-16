# SPDX-License-Identifier: Apache-2.0
"""Wire VideoNSA attention into a Qwen2.5-VL model (eager, no paged cache).

This is the model-level plumbing step: it walks a transformers
``Qwen2_5_VLForConditionalGeneration`` and swaps every decoder layer's
self-attention for a :class:`VideoNSAAttention`, keeping the original
embeddings, MLP blocks, norms, vision tower, rotary embeddings and LM head.

The adapter matches the upstream attention signature so the unmodified
Qwen2.5-VL decoder layer can call it:

    forward(...) -> (attn_output, attn_weights, past_key_values)

It is intentionally eager (``past_key_values`` is passed through untouched) to
validate routing/gating/numerics before integrating with vLLM's paged KV cache.
"""

import torch
import torch.nn as nn

from vllm_ascend.models.videonsa.attention import VideoNSAAttention
from vllm_ascend.models.videonsa.weight_loader import (
    DEFAULT_BLOCK_COUNTS,
    DEFAULT_BLOCK_SIZE,
    DEFAULT_GATE_TEMPERATURE,
    DEFAULT_WINDOW_SIZE,
    load_video_nsa_attention,
)


class VideoNSAAdapter(nn.Module):
    """Adapt :class:`VideoNSAAttention` to the HF attention call signature."""

    def __init__(self, inner: VideoNSAAttention, mrope_section, layer_idx: int, vision_holder=None) -> None:
        super().__init__()
        self.inner = inner
        self.mrope_section = list(mrope_section)
        self.layer_idx = layer_idx
        self.vision_holder = vision_holder

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ):
        vision = self.vision_holder.get("vision") if self.vision_holder is not None else None
        attn_output = self.inner(
            hidden_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            mrope_section=self.mrope_section,
            is_vision_tokens=vision,
        )
        return attn_output, None


def _text_mrope_section(text_config) -> list[int]:
    rope_scaling = getattr(text_config, "rope_scaling", None)
    if isinstance(rope_scaling, dict) and rope_scaling.get("mrope_section"):
        return list(rope_scaling["mrope_section"])
    raise ValueError("text_config.rope_scaling['mrope_section'] is required for VideoNSA")


def patch_qwen2_5_vl_with_video_nsa(
    model: nn.Module,
    mrope_section: list[int] | None = None,
    model_dir: str | None = None,
    block_counts: int = DEFAULT_BLOCK_COUNTS,
    block_size: int = DEFAULT_BLOCK_SIZE,
    window_size: int = DEFAULT_WINDOW_SIZE,
    gate_temperature: float = DEFAULT_GATE_TEMPERATURE,
) -> nn.Module:
    """Replace every language-model self-attention with VideoNSA attention.

    When ``model_dir`` is given, the complete NSA attention (including the gate
    projections) is loaded from the VideoNSA checkpoint. Otherwise the q/k/v/o
    projections are copied from the existing Qwen2.5-VL layer and the gate
    projections are left at their random initial values (useful for smoke
    tests, where text-only inputs never use the NSA branch).
    """
    text_config = model.config.text_config
    mrope_section = mrope_section or _text_mrope_section(text_config)
    head_dim = getattr(text_config, "head_dim", None) or text_config.hidden_size // text_config.num_attention_heads
    model_dtype = next(model.parameters()).dtype
    model_device = next(model.parameters()).device

    layers = model.model.language_model.layers
    vision_holder: dict = {}
    for layer_idx, layer in enumerate(layers):
        if model_dir is not None:
            inner = load_video_nsa_attention(
                model_dir,
                layer_idx,
                text_config,
                block_counts=block_counts,
                block_size=block_size,
                window_size=window_size,
                gate_temperature=gate_temperature,
            )
        else:
            old = layer.self_attn
            inner = VideoNSAAttention(
                hidden_size=text_config.hidden_size,
                num_heads=text_config.num_attention_heads,
                num_kv_heads=text_config.num_key_value_heads,
                head_dim=head_dim,
                gate_temperature=gate_temperature,
                block_counts=block_counts,
                block_size=block_size,
                window_size=window_size,
            )
            inner.q_proj.weight.data.copy_(old.q_proj.weight.data)
            inner.q_proj.bias.data.copy_(old.q_proj.bias.data)
            inner.k_proj.weight.data.copy_(old.k_proj.weight.data)
            inner.k_proj.bias.data.copy_(old.k_proj.bias.data)
            inner.v_proj.weight.data.copy_(old.v_proj.weight.data)
            inner.v_proj.bias.data.copy_(old.v_proj.bias.data)
            inner.o_proj.weight.data.copy_(old.o_proj.weight.data)
        inner = inner.to(device=model_device, dtype=model_dtype)
        layer.self_attn = VideoNSAAdapter(inner, mrope_section, layer_idx, vision_holder)

    # The stock Qwen2.5-VL text model does not forward `mm_token_type_ids` to the
    # decoder layers, so capture it here and expose the vision mask to the
    # adapters. (3D mrope position ids are only passed for packed inputs.)
    original_forward = model.forward

    def _forward_with_vision_mask(*args, **kwargs):
        mm_token_type_ids = kwargs.get("mm_token_type_ids")
        if mm_token_type_ids is None:
            vision_holder["vision"] = None
        else:
            vision_holder["vision"] = mm_token_type_ids.reshape(mm_token_type_ids.shape[0], -1) != 0
        return original_forward(*args, **kwargs)

    model.forward = _forward_with_vision_mask
    return model


def build_video_nsa_model(model: nn.Module, **kwargs) -> nn.Module:
    """Convenience wrapper around :func:`patch_qwen2_5_vl_with_video_nsa`."""
    return patch_qwen2_5_vl_with_video_nsa(model, **kwargs)
