import json
import os
import sys

import numpy as np
from scipy.stats import norm, rankdata

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
MIN_RAW_GAP = 0.05


def auc(y, s):
    y = np.asarray(y, bool)
    r = rankdata(s)
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def dprime(a):
    return float(np.sqrt(2.0) * norm.ppf(min(max(a, 1e-4), 1 - 1e-4)))


def strata(y, size):

    y, size = np.asarray(y, bool), np.asarray(size, float)
    q1, q2 = np.quantile(size[y], [1 / 3, 2 / 3])
    t = np.where(size <= q1, 0, np.where(size <= q2, 1, 2))
    return np.where(y, t, -1), (float(q1), float(q2))


def point(y, t, rf, r0):
    out = {}
    for k in (0, 1, 2):
        m = (t == k) | (t == -1)
        if (t[m] == k).sum() == 0 or (t[m] == -1).sum() == 0:
            return None
        a_rf, a_r0 = auc(y[m], rf[m]), auc(y[m], r0[m])
        out[k] = dict(n_pos=int((t == k).sum()), auc_rf=a_rf, auc_r0=a_r0, gap_d=dprime(a_r0) - dprime(a_rf))
    return out


def analyse(y, rf, r0, size, groups, n_boot=2000, seed=0):
    y, rf, r0, groups = np.asarray(y, int), np.asarray(rf, float), np.asarray(r0, float), np.asarray(groups)
    t, cuts = strata(y, size)
    p = point(y, t, rf, r0)
    d = p[0]["gap_d"] - p[2]["gap_d"]
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ug))]
    rng, bs = np.random.default_rng(seed), []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
        b = point(y[idx], t[idx], rf[idx], r0[idx])
        if b is not None:
            bs.append(b[0]["gap_d"] - b[2]["gap_d"])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    raw = p[0]["auc_r0"] - p[0]["auc_rf"]
    return dict(cuts=dict(q1=cuts[0], q2=cuts[1]), small=p[0], mid=p[1], large=p[2],
                D=dict(diff=float(d), lo=float(lo), hi=float(hi), n_boot=len(bs)), raw_gap_small=float(raw),
                PASS=bool(lo > 0 and raw >= MIN_RAW_GAP), rule="D lo > 0 and raw AUC gap (small) >= 0.05")


def run(root=None):
    from j3x import a4 as A
    assert os.path.normcase(os.path.dirname(A.__file__)) == os.path.normcase(os.path.join(ROOT, "src", "j3x"))
    root = root or ROOT
    if not os.path.exists(os.path.join(root, "prereg", "LOCKED_P5")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_P5 missing")
    summ = os.path.join(root, "results", "j3x_p5", "summary.json")
    if os.path.exists(summ):
        raise SystemExit("ABORT: results/j3x_p5/summary.json exists (P5 is read once)")
    items = A.read_items(root)
    P, _ = A.load_preds(root)
    T, R0, ex = A.fgadr_targets(root), A.r0_scores(root), A.exclusions(root)
    G = A.fg_groups(root, A.fgadr_population(items, T, ex))
    ids, y, s, g = A.fgadr_table(items, P, T, "loc", excl=ex, groups=G)
    size = np.array([float(T[items[i]["image_id"]]["ex_near_area"]) for i in ids])
    r0 = np.array([R0[i] for i in ids])
    out = dict(addendum="J3X-P5", n=len(ids), positives=int(y.sum()), **analyse(y, s["FoSA_dinov3"], r0, size, g))
    t, _ = strata(y, size)
    out["descriptive_auc"] = {m: {k: auc(y[(t == j) | (t == -1)], s[m][(t == j) | (t == -1)]) for j, k in enumerate(("small", "mid", "large"))} for m in s}
    os.makedirs(os.path.dirname(summ), exist_ok=True)
    json.dump(out, open(summ, "w", encoding="utf-8"), indent=1)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
