"""Kontrak: A5, A5b, D-1, D-5, I-4."""
import pytest
import torch

from j3x.frame import frame_coords, identity_landmarks, patch_centres, rope_coords
from j3x.fosa import create_backbone
from j3x.rope_frame import cat_embed_from_coords, dinov3_embed

S0 = 1.38


def identity_u(size, grid, batch=2, shift_px=0.0):
    f, o = identity_landmarks(size, S0, batch)
    f = f + torch.tensor([shift_px, 0.0], dtype=f.dtype)
    o = o + torch.tensor([shift_px, 0.0], dtype=o.dtype)
    q, _ = frame_coords(patch_centres(grid, size // grid), f, o)
    return rope_coords(q, S0)


def test_d1_dinov3_frame_embedding_equals_library_grid_embedding():
    v = create_backbone("dinov3", pretrained=False, size=448)
    emb = dinov3_embed(v.rope, identity_u(448, 28))
    lib = v.rope.get_embed(shape=(28, 28))
    assert emb.shape == (2, 1, 784, lib.shape[-1])
    assert torch.allclose(emb[0, 0], lib, atol=1e-6) and torch.allclose(emb[1, 0], lib, atol=1e-6)
    shifted = dinov3_embed(v.rope, identity_u(448, 28, shift_px=16.0))     # negative control: one patch
    assert not torch.allclose(shifted[0, 0], lib, atol=1e-3)


def test_d5_eva02_adapter_equals_library_grid_embedding():
    v = create_backbone("eva02", pretrained=False, size=448)
    emb = cat_embed_from_coords(v.rope, identity_u(448, 32), 32)
    lib = v.rope.get_embed()
    assert emb.shape == (2, 1, 1024, lib.shape[-1])
    assert torch.allclose(emb[0, 0], lib, atol=1e-5)
    shifted = cat_embed_from_coords(v.rope, identity_u(448, 32, shift_px=14.0), 32)
    assert not torch.allclose(shifted[0, 0], lib, atol=1e-3)


@pytest.mark.parametrize("bb,grid", [("dinov3", 28), ("eva02", 32)])
def test_i4_rope_logits_depend_only_on_coordinate_differences(bb, grid):
    from timm.layers import apply_rot_embed_cat
    v = create_backbone(bb, pretrained=False, size=448)
    half = bb == "dinov3"
    torch.manual_seed(0)
    u = torch.rand(1, 6, 2) * 1.6 - 0.8
    emb = lambda z: dinov3_embed(v.rope, z) if bb == "dinov3" else cat_embed_from_coords(v.rope, z, grid)  # noqa: E731
    dh = emb(u).shape[-1] // 2
    q, k = torch.randn(1, 1, 6, dh), torch.randn(1, 1, 6, dh)
    logit = lambda e: apply_rot_embed_cat(q, e, half=half) @ apply_rot_embed_cat(k, e, half=half).transpose(-1, -2)  # noqa: E731
    a = logit(emb(u))
    b = logit(emb(u + torch.tensor([0.21, -0.13])))
    assert torch.allclose(a, b, atol=1e-4)
    u2 = u.clone()
    u2[0, 0] += torch.tensor([0.3, 0.0])                                     # negative control: one token only
    assert not torch.allclose(a, logit(emb(u2)), atol=1e-3)
