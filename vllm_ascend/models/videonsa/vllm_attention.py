# SPDX-License-Identifier: Apache-2.0
"""Wire VideoNSA vision-token NSA into vLLM's paged attention model.

Enabled with `VLLM_ASCEND_VIDEONSA_NSA=1`. During prefill the full prompt K/V is
present in the layer, so vision-token rows are recomputed with NSA; text rows
and decode keep vLLM's dense paged attention. Any failure falls back to dense.

Still needs on-card validation for TP gate sharding and metadata fields.
"""

import os
import types

import torch
import torch.nn as nn

from vllm.forward_context import get_forward_context
from vllm_ascend.models.videonsa.weight_loader import load_layer_attention_weights
from vllm_ascend.videonsa_env import (
    debug_enabled,
    dryrun_enabled,
    strict_enabled,
)
from vllm_ascend.ops.nsa.vllm_attention import video_nsa_replace_vision

DEFAULT_GATE_TEMPERATURE = 0.3
DEFAULT_BLOCK_COUNTS = 32
DEFAULT_BLOCK_SIZE = 64
DEFAULT_WINDOW_SIZE = 256


def _vnsa_print(msg: str) -> None:
    """Print only outside torch.compile; print() breaks dynamo tracing."""
    if not torch.compiler.is_compiling():
        print(msg, flush=True)


def _maybe_replace_vision(self, positions, hidden_states, query, key, value, dense_output):
    try:
        holder = getattr(self, "_vnsa_holder", None)
        if holder is None or not holder.get("any", False):
            if (debug_enabled()
                    and not getattr(self, "_vnsa_skip_logged", False)):
                _vnsa_print(f"[VNSA] skip layer={getattr(self.attn, 'layer_name', '?')} "
                            f"holder={holder is not None} any={None if holder is None else holder.get('any')} "
                            f"tokens={query.shape[0]}")
                self._vnsa_skip_logged = True
            return dense_output
        vision_mask = holder.get("mask")
        context = get_forward_context()
        metadata = context.attn_metadata
        if (debug_enabled()
                and not getattr(self, "_vnsa_meta_logged", False)):
            keys = list(metadata)[:4] if isinstance(metadata, dict) else type(metadata).__name__
            _vnsa_print(f"[VNSA] meta type={type(metadata).__name__} keys={keys} "
                        f"layer={self.attn.layer_name}")
            self._vnsa_meta_logged = True
        if not isinstance(metadata, dict):
            return dense_output
        layer_metadata = metadata.get(self.attn.layer_name)
        if layer_metadata is None:
            return dense_output
        query_start_loc = getattr(layer_metadata, "query_start_loc", None)
        if query_start_loc is None:
            return dense_output
        seq_lens = getattr(layer_metadata, "seq_lens", None)
        block_tables = getattr(layer_metadata, "block_tables", None)
        # Decode (or any one-token-per-sequence batch) is text-only and must
        # stay dense.  Check the host shape only: converting qsl with
        # .tolist() would sync the device stream and break CUDA-graph capture.
        try:
            num_qsl = (
                int(query_start_loc.shape[0])
                if hasattr(query_start_loc, "shape")
                else len(query_start_loc)
            )
            if num_qsl - 1 == query.shape[0]:
                # Official decode: dense + NSA(q=0, gates=0.5, vision-only KV).
                # Runs as a breakable-graph eager segment.
                # Official decode keeps dense attention (residual is opt-in
                # upstream and is intentionally not wired here).
                return dense_output
        except Exception:
            pass
        num_actual = getattr(layer_metadata, "num_actual_tokens", None)
        if num_actual is not None and int(num_actual) != query.shape[0]:
            return dense_output
        if dryrun_enabled():
            return dense_output
        # Per-segment handling in `video_nsa_replace_vision`: full-prefill
        # segments get the official mixed attention; decode segments in a
        # mixed batch and chunked prefills stay dense.
        if debug_enabled() and not getattr(
            self, "_vnsa_logged", False
        ):
            _vnsa_print(
                f"[VNSA] {self.attn.layer_name} tokens={query.shape[0]} "
                f"vision={'mask' if vision_mask is not None else 'none'}"
            )
            self._vnsa_logged = True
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
            block_tables=block_tables,
            kv_cache=getattr(self.attn, "kv_cache", None),
            layer_idx=getattr(self, "_video_nsa_layer_idx", None),
        )
    except Exception:
        if strict_enabled():
            raise
        return dense_output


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
        attn._video_nsa_layer_idx = layer_idx
        attn._vnsa_holder = holder
        attn._video_nsa_gate_temperature = gate_temperature
        attn._video_nsa_block_counts = block_counts
        attn._video_nsa_block_size = block_size
        attn._video_nsa_window_size = window_size
        attn.forward = types.MethodType(_video_nsa_forward, attn)
    return model
