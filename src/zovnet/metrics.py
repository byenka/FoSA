"""Metrics (usulan3 section 6) and the paired cluster bootstrap."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def grade_from_logits(logits) -> np.ndarray:
    return (sigmoid(logits) > 0.5).sum(-1)


def ece(prob, target, n_bins: int = 10) -> float:
    prob, target = np.asarray(prob, float), np.asarray(target, float)
    edges = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob > lo) & (prob <= hi) if lo > 0 else (prob >= lo) & (prob <= hi)
        if m.any():
            err += m.mean() * abs(prob[m].mean() - target[m].mean())
    return float(err)


def ordinal_metrics(y, logits, s=None, n_classes: int = 5) -> dict:
    y = np.asarray(y).astype(int)
    logits = np.asarray(logits, dtype=np.float64)
    y_hat = grade_from_logits(logits)
    out = dict(
        n=int(len(y)),
        qwk=float(cohen_kappa_score(y, y_hat, weights="quadratic", labels=list(range(n_classes)))),
        ba=float(balanced_accuracy_score(y, y_hat)),
        mae=float(np.abs(y - y_hat).mean()),
        off_by_one=float((np.abs(y - y_hat) <= 1).mean()),
    )
    p_ref = sigmoid(logits[:, 1])                  # P(y >= 2): referable DR
    ref = (y >= 2).astype(int)
    if 0 < ref.sum() < len(ref):
        out["auc_referable"] = float(roc_auc_score(ref, p_ref))
        out["ece_referable"] = ece(p_ref, ref)
    if s is not None:
        s = np.asarray(s, dtype=np.float64)
        for k in range(n_classes - 1):
            m = (y == k) | (y == k + 1)
            if (y[m] == k).any() and (y[m] == k + 1).any():
                out[f"auc_{k}{k + 1}"] = float(roc_auc_score((y[m] == k + 1).astype(int), s[m]))
                out[f"n_{k}{k + 1}"] = int(m.sum())
        if len(np.unique(y)) > 1:
            out["kendall_tau"] = float(kendalltau(s, y).statistic)
    return out


def paired_cluster_bootstrap(metric_fn, y, pred_a, pred_b, groups=None, n_boot: int = 2000, seed: int = 0):
    """Difference metric(a) - metric(b) with a 95% percentile CI, resampling clusters (patients)."""
    rng = np.random.default_rng(seed)
    y, pred_a, pred_b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    point = metric_fn(y, pred_a) - metric_fn(y, pred_b)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        diffs[b] = metric_fn(y[idx], pred_a[idx]) - metric_fn(y[idx], pred_b[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def qwk_from_logits(y, logits) -> float:
    return float(cohen_kappa_score(y, grade_from_logits(logits), weights="quadratic", labels=list(range(5))))
