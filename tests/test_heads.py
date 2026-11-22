"""Kontrak: A9, D-3, D-4."""
import os
import sys

import numpy as np
import torch

from conftest import CODE
from j3x.frame import frame_coords, patch_centres
from j3x.heads import Head, radial_weights, weighted_means, zone_weights_torch


def a22f_model():
    sys.path.insert(0, os.path.join(CODE, "third_party", "a22f"))
    try:
        import a22f_model as m
    finally:
        sys.path.pop(0)
    assert os.path.normcase(os.path.dirname(m.__file__)) == os.path.normcase(os.path.join(CODE, "third_party", "a22f"))
    return m


def test_d3_zone_weights_equal_the_a22f_definition():
    m = a22f_model()
    rng = np.random.default_rng(0)
    for left in (False, True):
        f = rng.uniform(400, 620, 2)
        o = f + np.array([-380.0 if left else 380.0, 20.0])
        ref = m.zone_weights(f, o)                                            # (144, 14), 1024 frame, 12 x 12 cells
        # same cells at a 384 input: landmarks and centres scaled (the frame is scale invariant)
        k = 384 / 1024
        q, _ = frame_coords(patch_centres(12, 32), torch.tensor([f * k]), torch.tensor([o * k]))
        w = zone_weights_torch(q)[0].numpy()
        assert np.allclose(w, ref, atol=1e-5)


def test_d3_zone_means_are_normalised_weighted_means():
    torch.manual_seed(0)
    T, w = torch.randn(2, 10, 4), torch.rand(2, 10, 3)
    ref = torch.einsum("btz,btc->bzc", w, T) / (w.sum(1)[:, :, None] + 1e-6)   # a22f SwinZone.pooled
    assert torch.allclose(weighted_means(T, w), ref, atol=1e-6)
    assert not torch.allclose(weighted_means(T, w), torch.einsum("btz,btc->bzc", w, T), atol=1e-3)


def test_d4_radial_weights_and_pooling_equal_a_naive_loop():
    torch.manual_seed(1)
    q = torch.randn(2, 9, 2)
    K, d, s = 5, 0.125, 0.125
    w = radial_weights(q, K, d, s)
    T = torch.randn(2, 9, 3)
    R = weighted_means(T, w)
    for b in range(2):
        for k in range(K):
            num, den = np.zeros(3), 0.0
            for n in range(9):
                rho = float(np.hypot(q[b, n, 0], q[b, n, 1]))
                bnk = np.exp(-((rho - k * d) ** 2) / (2 * s * s))
                assert abs(bnk - float(w[b, n, k])) < 1e-6
                num += bnk * T[b, n].numpy()
                den += bnk
            assert np.allclose(R[b, k].numpy(), num / (den + 1e-6), atol=1e-5)


def test_a9_head_widths_and_single_linear_readout():
    for head, parts in [("g", 1), ("z", 15), ("r", 13), ("l", 3)]:
        h = Head(head, 8, 3)
        assert h.fc.in_features == parts * 8 and isinstance(h.fc, torch.nn.Linear)
        assert sum(1 for mod in h.modules() if isinstance(mod, torch.nn.Linear)) == 1
