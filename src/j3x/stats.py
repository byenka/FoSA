"""Statistics of the J3X reading (addendum J3X-A1 §6). Kontrak §9.

`boot_diff` and `boot_spec` are the J3 functions (results/a22_design/a22_core.py, used by A22 and A22F), unchanged in
logic: paired percentile bootstrap over GROUPS (a photograph's copies and duplicate photographs travel together); replicates
with a single class are skipped. Added here: the two-sided bootstrap p of a difference (for Holm), Holm's step-down
adjustment, a joint bootstrap for the decentering contrast and for the RFMiD family-minus-control contrast.
`auc` is the Mann-Whitney AUC with average ranks over ties (J3 a18_premise.auc), vectorised with scipy's rankdata.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auc(y, s) -> float:
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, np.float64)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("AUC needs both classes")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_within(y, s, strata) -> float:
    """AUC over same-stratum pairs only (amendment J3X-A1.1): the pair-weighted mean of the per-stratum AUCs, i.e. the
    Mann-Whitney statistic restricted to positive/negative pairs from the same stratum. Strata with one class are skipped.
    Under labels permuted within strata its expectation is 0.5 whatever the scores know about the stratum."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, np.float64)
    st = np.asarray(strata)
    num = den = 0.0
    for k in np.unique(st):
        m = st == k
        n1, n0 = int(y[m].sum()), int((~y[m]).sum())
        if n1 == 0 or n0 == 0:
            continue
        num += auc(y[m], s[m]) * n1 * n0
        den += n1 * n0
    if den == 0:
        raise ValueError("no stratum with both classes")
    return float(num / den)


def logit(p) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def _group_index(groups):
    ug, inv = np.unique(np.asarray(groups), return_inverse=True)
    return ug, [np.flatnonzero(inv == k) for k in range(len(ug))]


def boot_p(ds, d0) -> float:
    """Two-sided bootstrap p for H0: difference = 0 (share of replicates on the other side of 0, doubled)."""
    ds = np.asarray(ds)
    if len(ds) == 0:
        return float("nan")
    return float(min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean())))


def boot_diff(y, sa, sb, groups, n_boot=2000, seed=0):
    """AUC(a) - AUC(b) on the same rows; percentile 95 % CI of a paired bootstrap over GROUPS (J3 a22_core.boot_diff)."""
    y, sa, sb = np.asarray(y), np.asarray(sa, np.float64), np.asarray(sb, np.float64)
    ug, idx = _group_index(groups)
    rng = np.random.default_rng(seed)
    d0 = auc(y, sa) - auc(y, sb)
    ds = []
    for _ in range(n_boot):
        rows = np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))])
        yy = y[rows]
        if yy.min() == yy.max():
            continue
        ds.append(auc(yy, sa[rows]) - auc(yy, sb[rows]))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return dict(diff=float(d0), lo=float(lo), hi=float(hi), n_boot=len(ds), p=boot_p(ds, d0))


def boot_spec(loc, pres, n_boot=2000, seed=0):
    """[logit AUC(a) - logit AUC(b)] on T-loc minus the same gain on T-pres; ONE bootstrap over the union of the groups
    (J3 a22_core.boot_spec). loc, pres: (y, score_a, score_b, groups)."""
    yl, al, bl, gl = map(np.asarray, loc)
    yp, ap_, bp, gp = map(np.asarray, pres)
    ug = np.unique(np.concatenate([gl, gp]))
    kl, kp = np.searchsorted(ug, gl), np.searchsorted(ug, gp)
    il = [np.flatnonzero(kl == k) for k in range(len(ug))]
    ip = [np.flatnonzero(kp == k) for k in range(len(ug))]

    def gain(y, sa, sb):
        return logit(auc(y, sa)) - logit(auc(y, sb))

    d0 = gain(yl, al, bl) - gain(yp, ap_, bp)
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(ug), len(ug))
        rl, rp = np.concatenate([il[k] for k in draw]), np.concatenate([ip[k] for k in draw])
        if yl[rl].min() == yl[rl].max() or yp[rp].min() == yp[rp].max():
            continue
        ds.append(gain(yl[rl], al[rl], bl[rl]) - gain(yp[rp], ap_[rp], bp[rp]))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return dict(diff=float(d0), lo=float(lo), hi=float(hi), n_boot=len(ds),
                gain_loc=float(gain(yl, al, bl)), gain_pres=float(gain(yp, ap_, bp)),
                raw_loc=float(auc(yl, al) - auc(yl, bl)), raw_pres=float(auc(yp, ap_) - auc(yp, bp)))


def boot_contrast(blocks, fn, n_boot=2000, seed=0):
    """Generic joint bootstrap over the union of groups. blocks: {name: (y, {arm: score}, groups)}; fn(aucs) -> float with
    aucs[name][arm]. Used for decentering ([shift - orig](a) - [shift - orig](b)) and the RFMiD family contrasts."""
    ug = np.unique(np.concatenate([np.asarray(b[2]) for b in blocks.values()]))
    idx = {}
    for name, (y, sc, g) in blocks.items():
        k = np.searchsorted(ug, np.asarray(g))
        idx[name] = [np.flatnonzero(k == j) for j in range(len(ug))]

    def aucs(rows=None):
        out = {}
        for name, (y, sc, g) in blocks.items():
            r = np.arange(len(y)) if rows is None else rows[name]
            yy = np.asarray(y)[r]
            if yy.min() == yy.max():
                return None
            out[name] = {a: auc(yy, np.asarray(s)[r]) for a, s in sc.items()}
        return out

    d0 = fn(aucs())
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(ug), len(ug))
        a = aucs({n: np.concatenate([idx[n][k] for k in draw]) for n in blocks})
        if a is not None:
            ds.append(fn(a))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return dict(diff=float(d0), lo=float(lo), hi=float(hi), n_boot=len(ds), p=boot_p(ds, d0))


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p values, {name: p} -> {name: p_adj}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out
