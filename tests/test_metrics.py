"""Kontrak: A10, §9 (differential tests against naive versions)."""
import numpy as np

from j3x.metrics import dme_metrics, dme_scores, grouped_bootstrap, logit_auc, sens_spec, task_targets


def naive_auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])


def naive_qwk(y, pred, k=3):
    O = np.zeros((k, k))
    for a, b in zip(y, pred):
        O[a, b] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def test_scores_follow_the_a22f_definitions():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    s = dme_scores(p)
    assert np.allclose(s["s_pres"], [0.3, 0.9]) and np.allclose(s["s_loc"], [1 / 3, 2 / 3]) and np.allclose(s["s_ref"], [0.1, 0.6])


def test_targets_loc_uses_dme_positive_rows_only():
    m, y = task_targets(np.array([0, 1, 2, 2, 0]))["loc"]
    assert m.tolist() == [False, True, True, True, False] and y[m].tolist() == [0, 1, 1]


def test_metrics_equal_naive_versions():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    p = rng.dirichlet([1, 1, 1], 300) * 0.5 + np.eye(3)[y] * 0.5
    m = dme_metrics(y, p)
    s = dme_scores(p)
    assert abs(m["auc_pres"] - naive_auc((y >= 1).astype(int), s["s_pres"])) < 1e-12
    sel = y >= 1
    assert abs(m["auc_loc"] - naive_auc((y[sel] == 2).astype(int), s["s_loc"][sel])) < 1e-12
    assert abs(m["qwk"] - naive_qwk(y, p.argmax(1))) < 1e-12
    assert abs(m["acc"] - np.mean(p.argmax(1) == y)) < 1e-12


def test_logit_auc_and_sens_spec():
    assert abs(logit_auc(0.5)) < 1e-12 and logit_auc(0.9) > 0
    se, sp = sens_spec([1, 1, 0, 0], [0.9, 0.2, 0.1, 0.8], 0.5)
    assert se == 0.5 and sp == 0.5


def test_grouped_bootstrap_resamples_whole_groups():
    groups = np.repeat(np.arange(10), 3)
    vals = np.repeat(np.arange(10.0), 3)
    reps = grouped_bootstrap(lambda idx: float(np.std([np.ptp(vals[idx][groups[idx] == g]) for g in np.unique(groups[idx])])),
                             groups, 50, seed=1)
    assert np.allclose(reps, 0.0)                       # members of a group always travel together
