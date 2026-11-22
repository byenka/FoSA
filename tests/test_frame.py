"""Kontrak: A2, A3, A4, I-2, I-3, D-2."""
import math

import numpy as np
import pytest
import torch

from j3x.frame import frame_coords, identity_landmarks, landmark_rope_coords, patch_centres, rope_coords


def rand_lm(n, seed, left=None):
    rng = np.random.default_rng(seed)
    f = rng.uniform(200, 800, (n, 2))
    ang = rng.uniform(-0.6, 0.6, n) + (np.pi if left else 0.0) if left is not None else rng.uniform(-np.pi, np.pi, n)
    d = rng.uniform(150, 450, n)
    o = f + np.stack([d * np.cos(ang), -d * np.sin(ang)], 1)
    return torch.tensor(f), torch.tensor(o)


def test_a2_centres_are_row_major_like_the_flattened_feature_map():
    c = patch_centres(3, 10)
    assert torch.allclose(c[:4], torch.tensor([[5.0, 5.0], [15.0, 5.0], [25.0, 5.0], [5.0, 15.0]], dtype=c.dtype))


@pytest.mark.parametrize("left", [False, True])
def test_i2_fovea_maps_to_origin_and_disc_to_unit_x(left):
    f, o = rand_lm(200, 1, left)
    q, valid = frame_coords(torch.stack([f, o], 1), f, o)
    assert bool(valid.all())
    assert torch.allclose(q[:, 0], torch.zeros_like(q[:, 0]), atol=1e-9)
    assert torch.allclose(q[:, 1], torch.tensor([1.0, 0.0], dtype=q.dtype).expand_as(q[:, 1]), atol=1e-9)


def test_i2_negative_control_swapped_landmarks_fail():
    f, o = rand_lm(20, 2)
    q, _ = frame_coords(torch.stack([f, o], 1), o, f)            # fovea and disc swapped
    assert not torch.allclose(q[:, 0], torch.zeros_like(q[:, 0]), atol=1e-3)


def test_d2_matches_the_j3_numpy_frame_on_random_landmarks_both_eyes():
    from zovnet.frame import Landmarks, frame_from_landmarks
    rng = np.random.default_rng(3)
    pts = torch.tensor(rng.uniform(0, 1024, (50, 2)))
    for seed, left in [(4, False), (5, True), (6, None)]:
        f, o = rand_lm(1000 if left is None else 300, seed, left)
        q, _ = frame_coords(pts, f, o)
        for b in range(0, f.shape[0], 7):
            fr = frame_from_landmarks(Landmarks(tuple(o[b].tolist()), 10.0, tuple(f[b].tolist())))
            ref = fr.apply(pts.numpy())
            assert np.allclose(q[b].numpy(), ref, atol=1e-6), (seed, b)
            assert fr.mirrored == bool(o[b, 0] < f[b, 0])


def _similarity(pts, theta, scale, t, size=1024):
    c = torch.tensor([size / 2.0, size / 2.0], dtype=pts.dtype)
    R = torch.tensor([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=pts.dtype)
    return (pts - c) @ R.T * scale + c + torch.tensor(t, dtype=pts.dtype)


def test_i3_similarity_and_mirror_invariance():
    f, o = rand_lm(1, 7, False)
    pts = torch.tensor(np.random.default_rng(8).uniform(0, 1024, (40, 2)))
    q0, _ = frame_coords(pts, f, o)
    for theta, s, t in [(0.3, 1.2, (10.0, -40.0)), (-1.2, 0.7, (0.0, 25.0)), (1.5, 1.0, (-60.0, 5.0))]:
        P, F, O = (_similarity(z, theta, s, t) for z in (pts, f, o))
        q1, _ = frame_coords(P, F, O)
        assert torch.allclose(q0, q1, atol=1e-6)
        q_bad, _ = frame_coords(P, f, o)                          # negative control: landmarks not transformed
        assert not torch.allclose(q0, q_bad, atol=1e-3)
    mir = lambda z: torch.stack([1023.0 - z[..., 0], z[..., 1]], -1)  # noqa: E731
    q2, _ = frame_coords(mir(pts), mir(f), mir(o))
    assert torch.allclose(q0, q2, atol=1e-6)


def test_a4_identity_landmarks_reproduce_the_library_grid():
    S, s0, G = 448, 1.38, 28
    f, o = identity_landmarks(S, s0)
    q, _ = frame_coords(patch_centres(G, S // G), f, o)
    u = rope_coords(q, s0)[0]
    g = (torch.arange(G, dtype=torch.float64) + 0.5) / G * 2 - 1
    ref = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    assert torch.allclose(u, ref, atol=1e-12)


def test_a4_landmark_token_coordinates():
    u = landmark_rope_coords(1.38)
    assert torch.allclose(u, torch.tensor([[0.0, 0.0], [0.0, 1 / 1.38]], dtype=u.dtype))
    ub = landmark_rope_coords(1.38, torch.tensor([1.0, -1.0], dtype=torch.float64))      # v0.5: left eye, disc at -1/s0
    assert torch.allclose(ub[:, 1, 1], torch.tensor([1 / 1.38, -1 / 1.38], dtype=ub.dtype)) and torch.all(ub[:, 0] == 0)


def test_a3_degenerate_landmarks_are_flagged_invalid():
    f = torch.tensor([[500.0, 500.0]], dtype=torch.float64)
    _, valid = frame_coords(patch_centres(2, 10), f, f.clone())
    assert not bool(valid.any())
