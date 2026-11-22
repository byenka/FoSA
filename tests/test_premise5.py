"""Premise P5 (scripts/premise5.py): AUC differential against sklearn, rule calibration on synthetic nulls and planted
effects, read-once and lock guards."""
import os
import sys

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from conftest import CODE

sys.path.insert(0, os.path.join(CODE, "scripts"))
import premise5 as P  # noqa: E402

assert os.path.normcase(os.path.dirname(os.path.abspath(P.__file__))) == os.path.normcase(os.path.join(CODE, "scripts"))


def world(rng, n_pos=450, n_neg=150, planted=False):
    """Positives carry a signal that grows with size. Null: R0 has a CONSTANT d' advantage at every size (a ceiling in AUC
    must not read as a size effect). Planted: FoSA loses its signal on small lesions only."""
    size = np.concatenate([rng.lognormal(4, 1, n_pos), np.zeros(n_neg)])
    y = np.concatenate([np.ones(n_pos, int), np.zeros(n_neg, int)])
    rank = np.argsort(np.argsort(size[:n_pos])) / n_pos
    mu = 0.8 + 1.6 * rank
    mu_rf = np.where(rank < 1 / 3, 0.15, mu) if planted else mu
    rf = np.concatenate([mu_rf, np.zeros(n_neg)]) + rng.normal(0, 1, n_pos + n_neg)
    r0 = np.concatenate([mu + 0.5, np.zeros(n_neg)]) + rng.normal(0, 1, n_pos + n_neg)
    return y, rf, r0, size, np.arange(n_pos + n_neg)


def test_auc_equals_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(y, 1), 1)
    assert abs(P.auc(y, s) - roc_auc_score(y, s)) < 1e-12


def test_strata_are_terciles_and_negatives_are_shared():
    y = np.array([1] * 9 + [0] * 3)
    t, _ = P.strata(y, np.array(list(range(1, 10)) + [0, 0, 0]))
    assert list(t) == [0, 0, 0, 1, 1, 1, 2, 2, 2, -1, -1, -1]


def test_rule_calibration():
    rng = np.random.default_rng(1)
    null = np.mean([P.analyse(*world(rng), n_boot=150)["PASS"] for _ in range(60)])
    plant = np.mean([P.analyse(*world(rng, planted=True), n_boot=150)["PASS"] for _ in range(60)])
    assert null <= 0.10, null
    assert plant >= 0.80, plant


def test_small_raw_gap_blocks_a_pass():
    """Negative control of the second condition: a real but tiny size effect must not pass the 0.05 raw-gap minimum."""
    rng = np.random.default_rng(2)
    y, rf, r0, size, g = world(rng, n_pos=3000, n_neg=1000)
    pos = y == 1
    small = pos & (size <= np.quantile(size[pos], 1 / 3))
    r0 = rf.copy()
    r0[small] += 0.08                                     # R0 slightly better on small lesions only
    out = P.analyse(y, rf, r0, size, g, n_boot=150)
    assert out["raw_gap_small"] < 0.05 and not out["PASS"]


def test_guards(tmp_path):
    with pytest.raises(SystemExit, match="LOCKED_P5"):
        P.run(str(tmp_path))
    os.makedirs(tmp_path / "prereg")
    open(tmp_path / "prereg" / "LOCKED_P5", "w").write("x")
    os.makedirs(tmp_path / "results" / "j3x_p5")
    open(tmp_path / "results" / "j3x_p5" / "summary.json", "w").write("{}")
    with pytest.raises(SystemExit, match="once"):
        P.run(str(tmp_path))
