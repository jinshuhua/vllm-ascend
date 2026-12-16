# SPDX-License-Identifier: Apache-2.0
"""Load VideoNSA attention weights from an Enxin/VideoNSA checkpoint.

Only the per-layer `self_attn` tensors are read (memory-mapped via safetensors),
which keeps CPU validation cheap without loading the full 17GB checkpoint.
"""

import json
import os

from safetensors import safe_open

from vllm_ascend.models.videonsa.attention import VideoNSAAttention

DEFAULT_BLOCK_COUNTS = 32
DEFAULT_BLOCK_SIZE = 64
DEFAULT_WINDOW_SIZE = 256
DEFAULT_GATE_TEMPERATURE = 0.3


def load_layer_attention_weights(model_dir: str, layer_idx: int) -> dict[str, object]:
    """Return ``{suffix: tensor}`` for one layer's self-attention weights."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path, encoding="utf-8") as handle:
        weight_map = json.load(handle)["weight_map"]

    prefix = f"model.layers.{layer_idx}.self_attn."
    if not any(name.startswith(prefix) for name in weight_map):
        prefix = f"model.language_model.layers.{layer_idx}.self_attn."
    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        if name.startswith(prefix):
            by_shard.setdefault(shard, []).append(name)

    weights: dict[str, object] = {}
    for shard, names in by_shard.items():
        with safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu") as reader:
            for name in names:
                weights[name[len(prefix) :]] = reader.get_tensor(name)
    return weights


def load_video_nsa_attention(
    model_dir: str,
    layer_idx: int,
    text_config,
    block_counts: int = DEFAULT_BLOCK_COUNTS,
    block_size: int = DEFAULT_BLOCK_SIZE,
    window_size: int = DEFAULT_WINDOW_SIZE,
    gate_temperature: float = DEFAULT_GATE_TEMPERATURE,
) -> VideoNSAAttention:
    """Build a :class:`VideoNSAAttention` populated with checkpoint weights."""
    head_dim = getattr(text_config, "head_dim", None) or text_config.hidden_size // text_config.num_attention_heads
    attention = VideoNSAAttention(
        hidden_size=text_config.hidden_size,
        num_heads=text_config.num_attention_heads,
        num_kv_heads=text_config.num_key_value_heads,
        head_dim=head_dim,
        gate_temperature=gate_temperature,
        block_counts=block_counts,
        block_size=block_size,
        window_size=window_size,
    )
    state = load_layer_attention_weights(model_dir, layer_idx)
    missing, unexpected = attention.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"VideoNSA attention weight mismatch: missing={missing}, unexpected={unexpected}")
    return attention
