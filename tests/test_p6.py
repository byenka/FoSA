"""Premise J3X-P6: ring heads (differential and equivalence controls), a planted rare-lesion world in which a max-like ring
pooling must beat the mean (positive control) and a null world (negative control), the decision rule calibration, and the
reader guards."""
import os
import shutil
import sys

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from conftest import CODE, SRC
from j3x import heads as H
from j3x import p6 as P6

import test_a4 as T4
import test_a5 as T5

assert os.path.normcase(os.path.dirname(P6.__file__)) == os.path.normcase(os.path.join(SRC, "j3x"))
SCR = os.environ.get("J3X_SCRIPTS", os.path.join(CODE, "scripts"))
sys.path.insert(0, SCR)
import premise6 as PR  # noqa: E402

assert os.path.normcase(os.path.dirname(os.path.abspath(PR.__file__))) == os.path.normcase(SCR)


def test_ring_weights_equal_heads_radial_weights():
    q = torch.randn(3, 50, 2)
    assert torch.allclose(P6.ring_weights(torch.linalg.norm(q, dim=-1)), H.radial_weights(q), atol=1e-6)


def test_sampler_weights_are_the_a1_sqrt_inverse_frequency():
    """Differential against the A1 recipe written out (train.py): w_i = 1 / sqrt(count of class y_i)."""
    y = np.array([0] * 9 + [1] * 4 + [2] * 1)
    w = P6.sampler_weights(y)
    assert np.allclose(w, [1 / 3] * 9 + [1 / 2] * 4 + [1.0])
    assert np.allclose(P6.sampler_weights(np.array([1, 2, 2, 2])), [1.0] + [1 / np.sqrt(3)] * 3)


def test_mean_arm_is_head_r():
    torch.manual_seed(0)
    h = H.Head("r", 16, 3)
    m = P6.RingHead("mean", 16)
    m.fc.load_state_dict(h.fc.state_dict())
    T, q = torch.randn(4, 30, 16), torch.randn(4, 30, 2)
    assert torch.allclose(m(T, torch.linalg.norm(q, dim=-1)), h(T, q), atol=1e-5)


def test_amil_with_flat_attention_is_the_mean_and_lse_spans_mean_to_max():
    torch.manual_seed(1)
    T, rho = torch.randn(2, 40, 8), torch.rand(2, 40) * 1.4
    lb = P6.ring_logweights(rho)
    b = lb.exp()
    assert torch.allclose(b, P6.ring_weights(rho))
    mean = P6.RingHead("mean", 8).rings(T, lb)
    a = P6.RingHead("amil", 8)
    for p in (a.V, a.U, a.w):
        torch.nn.init.zeros_(p.weight)
        torch.nn.init.zeros_(p.bias)
    assert torch.allclose(a.rings(T, lb), mean, atol=1e-5)
    lse = P6.RingHead("lse", 8)
    with torch.no_grad():
        lse.log_beta.fill_(np.log(1e-2))                             # LSE = mean + beta var / 2 + O(beta^2); float32 / beta
    assert torch.allclose(lse.rings(T, lb), mean, atol=2e-2)
    beta = 200.0
    with torch.no_grad():
        lse.log_beta.fill_(np.log(beta))
    big = lse.rings(T, lb).double()
    # exact bounds of a weighted log-sum-exp: m <= LSE <= m + log(N) / beta, m = max_n (T_nd + log w_nk / beta).
    # (At large beta the ring weight is only a log(w) / beta penalty: the ring locality weakens; AMIL keeps log b unscaled.)
    logw = lb.double() - torch.logsumexp(lb.double(), dim=1, keepdim=True)
    m = torch.stack([(T.double() + logw[..., k][..., None] / beta).max(1).values for k in range(lb.shape[-1])], 1)
    assert (big >= m - 1e-4).all() and (big <= m + np.log(T.shape[1]) / beta + 1e-4).all()
    assert (big >= mean.double() - 1e-4).all()


def world(n, rng, planted=True, N=60, D=12):
    """Tokens are noise; a 'lesion' token (+2.5 on feature 0) sits in the INNER ring (rho < 0.25) for class 2 and in an
    OUTER ring for class 1. Only one token of ~60 carries it, so a mean over a ring dilutes it."""
    T = rng.normal(0, 1, (n, N, D)).astype(np.float32)
    rho = rng.uniform(0, 1.4, (n, N)).astype(np.float32)
    y = rng.integers(1, 3, n)
    for i in range(n):
        if planted:
            j = int(np.argmin(rho[i])) if y[i] == 2 else int(np.argmax(rho[i]))
            T[i, j, 0] += 2.5
    return torch.from_numpy(T).half(), torch.from_numpy(rho), y


def auc_loc(head, T, rho, y):
    p = P6.predict_head(head, T, rho, device="cpu")
    return roc_auc_score((y == 2).astype(int), p[:, 2] / (p[:, 1] + p[:, 2]))


N_POOL = 5644          # pool items of the real run: same number of optimiser steps with the real RECIPE


def test_planted_rare_lesion_is_found_by_max_like_pooling_not_by_the_mean_and_null_gives_nothing():
    """Positive control with the EXACT recipe and step count of the real run (P6.RECIPE, 5644 training items)."""
    rng = np.random.default_rng(0)
    Ttr, rtr, ytr = world(N_POOL, rng)
    Tte, rte, yte = world(600, rng)
    a = {k: auc_loc(P6.train_head(k, Ttr, rtr, ytr, seed=1, device="cpu", log=lambda m: None)[0], Tte, rte, yte) for k in P6.ARMS}
    # observed before the lock (synthetic only): mean 0.872, amil 0.958, lse 0.958
    assert a["amil"] > a["mean"] + 0.05 and a["lse"] > a["mean"] + 0.05 and a["amil"] > 0.9, a
    Tn, rn, yn = world(N_POOL, rng, planted=False)
    Tn2, rn2, yn2 = world(600, rng, planted=False)
    for k in P6.ARMS:
        assert abs(auc_loc(P6.train_head(k, Tn, rn, yn, seed=1, device="cpu", log=lambda m: None)[0], Tn2, rn2, yn2) - 0.5) < 0.08


def test_decide_and_calibration():
    d = lambda diff, lo: dict(diff=diff, lo=lo, hi=diff + 0.1)  # noqa: E731
    assert PR.decide(d(0.03, 0.001), d(-0.02, -0.05))["PASS"]
    assert not PR.decide(d(0.019, 0.001), d(0, 0))["PASS"]
    assert not PR.decide(d(0.05, -0.001), d(0, 0))["PASS"]
    assert not PR.decide(d(0.05, 0.01), d(-0.021, -0.05))["PASS"]
    rng = np.random.default_rng(0)
    rate = lambda gain, reps: np.mean([PR.decide(T5._arm(1273, 0.75, rng, gain, 200), T5._arm(867, 0.46, rng, 0.0, 200))["PASS"]  # noqa: E731
                                       for _ in range(reps)])
    assert rate(0.0, 60) <= 0.05
    assert rate(0.45, 40) >= 0.8


def test_reader_guards_and_reads_once(tmp_path):
    root = str(tmp_path)
    T4.world(root, rf_loc=0.5, m0_loc=0.4)
    for arm in ("mean", "amil", "lse"):
        for s in (2026, 2027, 2028):
            d = os.path.join(root, "outputs_p6", "pred", arm, f"seed{s}")
            os.makedirs(d)
            shutil.copy(os.path.join(root, "outputs_a4", "pred", "FoSA_dinov3", "lr3e-05", f"seed{s}", "pred.csv"), d)
    with pytest.raises(SystemExit, match="LOCKED_P6"):
        PR.read(root, n_boot=50)
    open(os.path.join(root, "prereg", "LOCKED_P6"), "w").write("synthetic")
    out = PR.read(root, n_boot=50)
    assert abs(out["fgadr_loc"]["amil_minus_mean"]["diff"]) < 1e-12 and not out["decision"]["PASS"]   # identical arms
    with pytest.raises(SystemExit, match="once"):
        PR.read(root, n_boot=50)
