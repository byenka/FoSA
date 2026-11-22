"""Scores and metrics of kontrak A10 and §9 (laptop reading). Kontrak: A10, §9.

Decision rules (GO/STOP, effect sizes, null calibration, number of bootstrap replicates) are NOT here: they belong to
the locked addendum. This module only computes the contracted quantities, with library implementations (scikit-learn)
where they exist; tests compare them with naive versions.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

EPS = 1e-12


def dme_scores(p: np.ndarray) -> dict:
    """A10 (A22F definitions). p (n, 3) -> s_pres = p1 + p2, s_loc = p2 / (p1 + p2), s_ref = p2."""
    p = np.asarray(p, np.float64)
    return dict(s_pres=p[:, 1] + p[:, 2], s_loc=p[:, 2] / np.maximum(p[:, 1] + p[:, 2], EPS), s_ref=p[:, 2])


def task_targets(y: np.ndarray) -> dict:
    """y in {0, 1, 2}: T-pres (y >= 1 vs 0, all rows), T-loc (y == 2 vs 1, rows with y >= 1), T-ref (y == 2 vs rest)."""
    y = np.asarray(y)
    return dict(pres=(np.ones(len(y), bool), (y >= 1).astype(int)), loc=(y >= 1, (y == 2).astype(int)),
                ref=(np.ones(len(y), bool), (y == 2).astype(int)))


def auc(y, s) -> float:
    return float(roc_auc_score(y, s))


def logit_auc(a: float) -> float:
    a = min(max(a, 1e-9), 1 - 1e-9)
    return float(np.log(a / (1 - a)))


def dme_metrics(y, p) -> dict:
    """Contract §9 reporting row for the 3-class DME head."""
    y, p = np.asarray(y, int), np.asarray(p, np.float64)
    s, t = dme_scores(p), task_targets(y)
    out = {}
    for name, key in (("pres", "s_pres"), ("loc", "s_loc"), ("ref", "s_ref")):
        m, yy = t[name]
        out[f"auc_{name}"] = auc(yy[m], s[key][m]) if len(set(yy[m])) == 2 else float("nan")
    pred = p.argmax(1)
    out.update(acc=float((pred == y).mean()), macro_f1=float(f1_score(y, pred, average="macro")),
               qwk=float(cohen_kappa_score(y, pred, weights="quadratic")), bal_acc=float(balanced_accuracy_score(y, pred)),
               brier=float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, 1))))
    return out


def sens_spec(y, s, threshold: float) -> tuple[float, float]:
    y, s = np.asarray(y, int), np.asarray(s, np.float64)
    pos = s >= threshold
    return float(pos[y == 1].mean()), float((~pos[y == 0]).mean())


def grouped_bootstrap(stat_fn, groups, n_boot: int, seed: int = 0):
    """Resample whole groups with replacement; stat_fn(index array) -> float. Returns the replicate array."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        try:
            reps.append(stat_fn(idx))
        except ValueError:                     # a replicate with one class only
            reps.append(np.nan)
    return np.asarray(reps, np.float64)
