"""RoPE embeddings from free coordinates, built with the timm RoPE modules. Kontrak: A5 (DINOv3), A5b (EVA02).

DINOv3: the library function `RotaryEmbeddingDinoV3._get_pos_embed_from_coords` takes (M, 2) coordinates in the
library's normalised (row, col) domain; this module only reshapes. EVA02: `RotaryEmbeddingCat` builds its embedding from
an integer grid scaled to the pretraining grid (ref_feat_shape); `cat_embed_from_coords` maps normalised coordinates to
that grid unit and reproduces `build_fourier_pos_embed` + `build_rotary_pos_embed` (layout: per axis bands, then
repeat_interleave(2), [sin, cos] concatenated). Both are differential-tested against `get_embed()` (D-1, D-5).
"""
from __future__ import annotations

import torch


def dinov3_embed(rope, u: torch.Tensor) -> torch.Tensor:
    """Kontrak A5. u (B, M, 2) normalised (row, col) -> emb (B, 1, M, 2 * head_dim) = [sin, cos]."""
    if getattr(rope, "aug_active", False):
        raise ValueError("DINOv3 coordinate augmentation must be off (kontrak A5, T-LIB-2)")
    B, M, _ = u.shape
    sin, cos = rope._get_pos_embed_from_coords(u.reshape(-1, 2))
    return torch.cat([sin, cos], dim=-1).reshape(B, M, -1).unsqueeze(1)


def cat_embed_from_coords(rope, u: torch.Tensor, grid: int) -> torch.Tensor:
    """Kontrak A5b. EVA02 RotaryEmbeddingCat (in_pixels=False, bands mode or cached grid).

    u (B, M, 2) normalised (row, col) in [-1, 1] at patch centres -> emb (B, 1, M, 2 * head_dim).
    The library grid uses t_i = i * ref / grid for patch index i; a patch centre has u = 2 (i + 0.5) / grid - 1, so
    t = ((u + 1) / 2 * grid - 0.5) * ref / grid.
    """
    if rope.in_pixels:
        raise ValueError("only the non-pixel RotaryEmbeddingCat (EVA02) is supported")
    from timm.layers.pos_embed_sincos import freq_bands
    bands = rope.bands if rope.bands is not None else freq_bands(rope.dim // 4, temperature=rope.temperature, step=1)
    bands = bands.to(device=u.device, dtype=torch.float32)
    ref = rope.ref_feat_shape if rope.ref_feat_shape is not None else (grid, grid)
    scale = torch.tensor([ref[0] / grid, ref[1] / grid], device=u.device, dtype=torch.float32)
    t = ((u.float() + 1.0) / 2.0 * grid - 0.5 + rope.grid_offset) * scale            # (B, M, 2) in pretraining grid units
    pos = t.unsqueeze(-1) * bands                                                    # (B, M, 2, dim // 4)
    B, M = u.shape[:2]
    sin = pos.sin().reshape(B, M, -1).repeat_interleave(2, -1)
    cos = pos.cos().reshape(B, M, -1).repeat_interleave(2, -1)
    return torch.cat([sin, cos], dim=-1).unsqueeze(1)
