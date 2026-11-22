"""Kontrak: E1, E2, E3, A6, A7, A8, I-1, I-5, I-6, I-7, I-9, I-10, I-11."""
import pytest
import torch

from j3x.frame import identity_landmarks
from j3x.fosa import CONFIGS, FoSA
from j3x.rope_frame import dinov3_embed

S0 = 1.38


def make(config, bb="dinov3", size=224, seed=0):
    """Random weights. DINOv3 layer-scale starts at 1e-5, which would make attention (and so RoPE) invisible in the
    output; the tests set it to 1 so that every RoPE property is actually exercised (found 2026-11-14)."""
    torch.manual_seed(seed)
    m = FoSA(config, bb, n_out=3, s0=S0, pretrained=False, size=size).eval()
    with torch.no_grad():
        for n, p in m.vit.named_parameters():
            if n.endswith(("gamma_1", "gamma_2")):
                p.fill_(1.0)
    return m


def test_i1_with_the_real_pretrained_dinov3():
    from j3x.fosa import PRETRAINED
    import os
    if not os.path.exists(os.path.join(PRETRAINED, "dinov3_vitb16", "model.safetensors")):
        pytest.skip("gate W0 not done on this machine")
    m1 = FoSA("M1", "dinov3", s0=S0, pretrained=True, size=224).eval()
    f, o = identity_landmarks(224, S0, 1)
    torch.manual_seed(3)
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        a = m1.forward_features(x, f, o)[0]
        ref = m1.vit.forward_features(x)[:, m1.vit.num_prefix_tokens:]
        c = m1.forward_features(x, f, f + (o - f) * 1.5)[0]
    assert torch.allclose(a, ref, atol=1e-4)
    assert (c - ref).abs().max() > 1e-2


def rand_lm(B, size, seed=1):
    g = torch.Generator().manual_seed(seed)
    f = torch.rand(B, 2, generator=g, dtype=torch.float64) * size * 0.3 + size * 0.35
    o = f + torch.tensor([size * 0.33, size * 0.02], dtype=torch.float64)
    o[1::2, 0] = f[1::2, 0] - size * 0.33                                   # every second sample a left eye
    return f, o


@pytest.mark.parametrize("bb", ["dinov3", "eva02"])
def test_i1_identity_frame_equals_the_library_forward(bb):
    m1, m0 = make("M1", bb), make("M0", bb)
    m0.load_state_dict(m1.state_dict())
    f, o = identity_landmarks(m1.size, S0, 2)
    x = torch.randn(2, 3, m1.size, m1.size)
    with torch.no_grad():
        a = m1.forward_features(x, f, o)[0]
        b = m0.forward_features(x, f, o)[0]
        ref = m1.vit.forward_features(x)[:, m1.vit.num_prefix_tokens:]
    assert torch.allclose(b, ref, atol=0) and torch.allclose(a, ref, atol=1e-5)
    with torch.no_grad():                                                   # negative control: frame rescaled
        c = m1.forward_features(x, f, f + (o - f) * 1.5)[0]
    assert not torch.allclose(c, ref, atol=1e-4)


def test_i4_patch_patch_logits_are_translation_invariant_and_landmark_logits_are_not():
    """Kontrak I-4 (v0.2). Translating the frame shifts every patch u by one constant: patch<->patch RoPE logits stay
    exactly the same, while patch<->landmark-token logits change, because the landmark tokens sit at FIXED frame
    positions (the absolute anchor M2 adds). Prefix tokens carry no RoPE in the library, so prefix<->patch attention is
    not translation invariant either (found 2026-11-14; disclosed in the contract)."""
    from timm.layers import apply_rot_embed_cat
    m = make("M12")
    f, o = rand_lm(1, 224)
    d = torch.tensor([16.0, -32.0], dtype=torch.float64)
    N = m.grid ** 2

    def emb(fv, od):
        from j3x.frame import eye_sign, landmark_rope_coords, rope_coords
        sg = eye_sign(fv, od)
        u = rope_coords(m.frame_q(fv, od), m.s0, sg)
        return m.frame_embed(torch.cat([u, landmark_rope_coords(m.s0, sg)], 1))

    dh = emb(f, o).shape[-1] // 2
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, N + 2, dh), torch.randn(1, 1, N + 2, dh)
    L = lambda e: apply_rot_embed_cat(q, e, half=True) @ apply_rot_embed_cat(k, e, half=True).transpose(-1, -2)  # noqa: E731
    a, b = L(emb(f, o)), L(emb(f + d, o + d))
    assert torch.allclose(a[..., :N, :N], b[..., :N, :N], atol=1e-4)
    assert (a[..., :N, N:] - b[..., :N, N:]).abs().max() > 1e-2


def test_i5_batch_independence():
    m = make("FoSA")
    f, o = rand_lm(3, m.size)
    x = torch.randn(3, 3, m.size, m.size)
    with torch.no_grad():
        a = m(x, f, o)
        f2 = f.clone()
        f2[2] += 25.0
        b = m(x, f2, o)
    assert torch.allclose(a[:2], b[:2], atol=1e-5)
    assert not torch.allclose(a[2], b[2], atol=1e-5)
    with torch.no_grad():                                   # each sample in the batch == the same sample alone (MUT-8)
        for i in range(3):
            solo = m(x[i:i + 1], f[i:i + 1], o[i:i + 1])
            assert torch.allclose(a[i:i + 1], solo, atol=1e-4), i


def test_i6_frame_models_read_landmarks_and_m0_ignores_them():
    f, o = rand_lm(2, 224)
    x = torch.randn(2, 3, 224, 224)
    for cfg, should_change in [("M1", True), ("FoSA", True), ("M0", False)]:
        m = make(cfg)
        with torch.no_grad():
            a, b = m(x, f, o), m(x, f.flip(0), o.flip(0))
        assert (not torch.allclose(a, b, atol=1e-6)) == should_change, cfg


def test_i7_embedding_length_and_prefix_tokens_unchanged():
    m = make("FoSA")
    seen = {}

    class Spy(torch.nn.Module):
        def forward(self, t, rope=None):
            seen["t"], seen["rope"] = t, rope
            return t

    m.vit.blocks = torch.nn.ModuleList([Spy()])
    f, o = rand_lm(2, m.size)
    with torch.no_grad():
        T, q, lm_out = m.forward_features(torch.randn(2, 3, m.size, m.size), f, o)
    N, npt = m.grid ** 2, m.vit.num_prefix_tokens
    assert npt == 5 and seen["t"].shape[1] == npt + N + 2
    assert seen["rope"].shape[:3] == (2, 1, N + 2)
    # landmark tokens sit after the patches and carry the RoPE of u_fov, u_disc (MUT-7)
    assert torch.equal(seen["t"][:, npt + N:], m.lm_tokens.expand(2, -1, -1))
    from j3x.frame import eye_sign, landmark_rope_coords
    ref = dinov3_embed(m.vit.rope, landmark_rope_coords(m.s0, eye_sign(f, o)))
    assert ref[0, 0, 1, :].ne(ref[1, 0, 1, :]).any()                       # right and left eye: disc token on opposite sides
    assert torch.allclose(seen["rope"][:, :, N:], ref, atol=1e-6)
    assert T.shape == (2, N, m.vit.embed_dim) and lm_out.shape == (2, 2, m.vit.embed_dim)
    assert m.vit.blocks[0].__class__.__name__ == "Spy"


def test_i7_eva02_prefix_count():
    m = make("FoSA", "eva02")
    assert m.vit.num_prefix_tokens == 1 and m.grid == 16


def test_i9_landmark_tokens_get_gradients_and_landmarks_do_not():
    m = make("FoSA").train()
    f, o = rand_lm(2, m.size)
    f.requires_grad_(True)
    o.requires_grad_(True)
    m(torch.randn(2, 3, m.size, m.size), f, o).sum().backward()
    assert m.lm_tokens.grad is not None and m.lm_tokens.grad.abs().sum() > 0
    assert f.grad is None and o.grad is None


@pytest.mark.parametrize("head", ["g", "z", "r"])
def test_i10_pooling_ignores_landmark_token_outputs(head):
    from j3x.heads import Head
    torch.manual_seed(0)
    h = Head(head, 8, 3)
    T, q = torch.randn(2, 16, 8), torch.randn(2, 16, 2) * 0.5
    lm1, lm2 = torch.randn(2, 2, 8), torch.randn(2, 2, 8)
    assert torch.equal(h(T, q, lm1), h(T, q, lm2))
    hl = Head("l", 8, 3)
    assert not torch.equal(hl(T, q, lm1), hl(T, q, lm2))


def test_i10_model_head_reads_patch_tokens_only():
    m = make("M12-r")
    f, o = rand_lm(2, m.size)
    x = torch.randn(2, 3, m.size, m.size)
    with torch.no_grad():
        T, q, lm = m.forward_features(x, f, o)
        assert T.shape[1] == m.grid ** 2
        assert torch.equal(m.head(T, q, lm), m.head(T, q, torch.zeros_like(lm)))


def test_i11_determinism():
    f, o = rand_lm(2, 224)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.equal(make("FoSA", seed=5)(x, f, o), make("FoSA", seed=5)(x, f, o))


def test_contract_configurations_only():
    assert set(CONFIGS) == {"M0", "M0-z", "M1", "M12", "M12-z", "M12-r", "M12-l", "FoSA", "FoSA-tmpl", "FoSA-perm",
                            "M1-tmpl", "M1-perm",                                  # contract v0.6 (A2)
                            "FoSA-D"}                                            # contract v0.7 (A5)
    base = dict(CONFIGS["FoSA"])
    assert dict(CONFIGS["FoSA-D"], distill=None) == dict(base, distill=None)     # FoSA-D = FoSA + teacher read-out only
    with pytest.raises(ValueError):
        FoSA("M0-tokens", pretrained=False)


def test_v06_m1_mechanism_arms_differ_from_m1_only_in_the_landmark_source():
    """A2: M1-tmpl and M1-perm are M1 (frame RoPE, no tokens, global head) with the template / permuted landmarks."""
    base = {k: v for k, v in CONFIGS["M1"].items()}
    for name, src in (("M1-tmpl", "template"), ("M1-perm", "perm")):
        c = dict(CONFIGS[name])
        assert c.pop("landmarks") == src and c == base
        m = FoSA(name, pretrained=False, size=64, s0=1.38)
        assert m.frame and not m.tokens and m.landmark_source == src


def test_a3_invalid_landmarks_never_pass_silently():
    m = make("FoSA")
    f = torch.full((1, 2), 100.0, dtype=torch.float64)
    with pytest.raises(ValueError):
        m(torch.randn(1, 3, m.size, m.size), f, f.clone())


@pytest.mark.parametrize("bb", ["dinov3", "eva02"])
def test_i12_left_eye_identity_frame_equals_the_library_forward(bb):
    """Kontrak I-12 (v0.5): the RoPE keeps the IMAGE handedness. A left eye (disc straight left of a centred fovea) must
    reproduce the library grid exactly, like a right eye; a mirrored RoPE on unmirrored pixels breaks pretrained attention
    (audit 2026-11-14). Kills MUT-19."""
    m1 = make("M1", bb)
    f, o = identity_landmarks(m1.size, S0, 2, left=True)
    x = torch.randn(2, 3, m1.size, m1.size)
    with torch.no_grad():
        a = m1.forward_features(x, f, o)[0]
        ref = m1.vit.forward_features(x)[:, m1.vit.num_prefix_tokens:]
    assert torch.allclose(a, ref, atol=1e-5)
    with torch.no_grad():                                   # the head still reads the canonical (mirrored) q
        _, q, _ = m1.forward_features(x, f, o)
    assert q[0, :, 0].max() > 0 and torch.allclose(q[0, 0, 0], -q[0, m1.grid - 1, 0], atol=1e-4) and q[0, 0, 0] > 0
