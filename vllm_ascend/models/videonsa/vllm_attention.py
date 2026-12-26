# SPDX-License-Identifier: Apache-2.0
"""Wire VideoNSA vision-token NSA into vLLM's paged attention model.

During prefill the full prompt K/V is present in the layer, so vision-token
rows are recomputed with real NSA; text rows and decode keep vLLM's dense
paged attention.  A vision prefill request never falls back to dense.
"""

import types

import torch

from vllm.forward_context import get_forward_context
from vllm_ascend.ops.nsa.vllm_attention import video_nsa_replace_vision

DEFAULT_GATE_TEMPERATURE = 0.3
DEFAULT_BLOCK_COUNTS = 32
DEFAULT_BLOCK_SIZE = 64
DEFAULT_WINDOW_SIZE = 256


def _maybe_replace_vision(self, positions, hidden_states, query, key, value, dense_output):
    holder = getattr(self, "_vnsa_holder", None)
    if holder is None or not holder.get("any", False):
        return dense_output
    vision_mask = holder.get("mask")
    context = get_forward_context()
    metadata = context.attn_metadata
    # vLLM profile_run/warmup runs without real attention metadata.  This is
    # not a request path: return the already-computed dense output only when
    # metadata is missing; a real request with non-dict metadata still raises.
    if not metadata:
        return dense_output
    if not isinstance(metadata, dict):
        raise RuntimeError(
            "VideoNSA: attention metadata is not a dict "
            f"(type={type(metadata).__name__}); refusing dense fallback"
        )
    layer_metadata = metadata.get(self.attn.layer_name)
    if layer_metadata is None:
        raise RuntimeError(
            "VideoNSA: missing attention metadata for layer "
            f"{self.attn.layer_name}; refusing dense fallback"
        )
    query_start_loc = getattr(layer_metadata, "query_start_loc", None)
    if query_start_loc is None:
        raise RuntimeError(
            "VideoNSA: missing query_start_loc; refusing dense fallback"
        )
    seq_lens = getattr(layer_metadata, "seq_lens", None)

    num_qsl = (
        int(query_start_loc.shape[0])
        if hasattr(query_start_loc, "shape")
        else len(query_start_loc)
    )
    if num_qsl - 1 == query.shape[0]:
        # Decode is text-only: official decode keeps dense attention.
        return dense_output

    num_actual = getattr(layer_metadata, "num_actual_tokens", None)
    if num_actual is not None and int(num_actual) != query.shape[0]:
        raise RuntimeError(
            "VideoNSA: partial/chunked prefill is forbidden for vision; "
            f"num_actual_tokens={num_actual} query_tokens={query.shape[0]}"
        )
    return video_nsa_replace_vision(
        dense_output,
        query,
        key,
        value,
        hidden_states,
        positions,
        query_start_loc,
        self.g_proj_1,
        self.g_proj_2,
        self._video_nsa_gate_temperature,
        self._video_nsa_block_counts,
        self._video_nsa_block_size,
        self._video_nsa_window_size,
        self.num_heads,
        self.num_kv_heads,
        self.head_dim,
        vision_mask=vision_mask,
        seq_lens=seq_lens,
    )

def _video_nsa_forward(self, positions, hidden_states):
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    if getattr(self, "qk_norm", False):
        total_tokens = q.shape[0]
        q = self.q_norm(q.view(total_tokens, self.num_heads, self.head_dim)).view(total_tokens, self.q_size)
        k = self.k_norm(k.view(total_tokens, self.num_kv_heads, self.head_dim)).view(total_tokens, self.kv_size)
    q, k = self.rotary_emb(positions, q, k)
    dense_output = self.attn(q, k, v)
    if getattr(self, "_video_nsa_enabled", False):
        dense_output = _maybe_replace_vision(self, positions, hidden_states, q, k, v, dense_output)
    output, _ = self.o_proj(dense_output)
    return output


def install_video_nsa_attention(model, model_dir, gate_temperature=DEFAULT_GATE_TEMPERATURE,
                                block_counts=DEFAULT_BLOCK_COUNTS, block_size=DEFAULT_BLOCK_SIZE,
                                window_size=DEFAULT_WINDOW_SIZE, holder=None):
    from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear
    from vllm_ascend.ops.nsa.attention import _warmup_nsa_select

    _wq = torch.zeros((1, 64, 192), device="npu", dtype=torch.bfloat16)
    _wk = torch.zeros((1, 4, 192), device="npu", dtype=torch.bfloat16)
    _wv = torch.zeros((1, 4, 128), device="npu", dtype=torch.bfloat16)
    _warmup_nsa_select(_wq, _wk, _wv, 192 ** -0.5, 64, block_size)

    if holder is None:
        holder = {}
    text_config = model.config.text_config
    hidden_size = text_config.hidden_size
    total_heads = text_config.num_attention_heads

    language_model = getattr(model, "language_model", None)
    if language_model is None:
        language_model = model.model.language_model
    layers = getattr(getattr(language_model, "model", language_model), "layers", None)
    if layers is None:
        layers = language_model.layers

    for layer_idx, layer in enumerate(layers):
        attn = layer.self_attn
        if not hasattr(attn, "g_proj_1"):
            attn.g_proj_1 = ReplicatedLinear(hidden_size, hidden_size, bias=True,
                                             prefix=f"language_model.model.layers.{layer_idx}.self_attn.g_proj_1")
            attn.g_proj_2 = ColumnParallelLinear(hidden_size, total_heads * 3, bias=True, gather_output=False,
                                                 prefix=f"language_model.model.layers.{layer_idx}.self_attn.g_proj_2")
        attn._video_nsa_enabled = True
        attn._vnsa_holder = holder
        attn._video_nsa_gate_temperature = gate_temperature
        attn._video_nsa_block_counts = block_counts
        attn._video_nsa_block_size = block_size
        attn._video_nsa_window_size = window_size
        attn.forward = types.MethodType(_video_nsa_forward, attn)
    return model
