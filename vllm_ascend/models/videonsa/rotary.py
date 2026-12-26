# SPDX-License-Identifier: Apache-2.0
"""Multimodal 3D RoPE for VideoNSA / Qwen2.5-VL on Ascend.

Ported from the reference `apply_multimodal_rotary_pos_emb`, so the eager
VideoNSA attention block can be validated without depending on transformers
internals at runtime.
"""

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_multimodal_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mrope_section: list[int] | tuple[int, ...],
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 3D (temporal/height/width) RoPE to q and k.

    ``cos``/``sin`` have shape ``[3, batch, seq_len, head_dim]`` (one entry per
    mrope axis). ``mrope_section`` splits the head dim into the three axes.
    """
    mrope_section = list(mrope_section) * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
