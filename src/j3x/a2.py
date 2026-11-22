"""Addendum J3X-A2: does the retinal-frame RoPE stabilise DINOv3 fine-tuning? (laptop reader, read once)

Primary question: under the locked A1 recipe (lr 3e-5), is the training-collapse rate of M0 (library grid RoPE) higher than
that of M1 (retinal-frame RoPE)? M0 and M1 differ ONLY in the RoPE coordinates (same backbone, head, data, recipe).
Endpoint per cell: collapse = last / first epoch training loss > 0.7 (the A1.2 definition, fixed before A2), from the
training-loss history of the cell's DONE record only. No evaluation label and no prediction is read.
Decision (configs/run_plan_a2.yaml `rule`): GO_stab = one-sided Fisher exact p < 0.05 AND rate(M0) - rate(M1) >= 0.10.
Descriptive: Newcombe 95 % CI of the rate difference; the final/first loss ratio distributions (Mann-Whitney one-sided,
Hodges-Lehmann shift); the mechanism arms M1-tmpl (frame conventions, no per-photo variation) and M1-perm (realistic
coordinate variation, wrong anatomy) against M0 and M1 (Holm-adjusted Fisher p, no decision); the lr-1e-4 stress arms.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os

import numpy as np
import yaml
from scipy.stats import fisher_exact, mannwhitneyu, norm

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PLAN = os.path.join("configs", "run_plan_a2.yaml")


def load_plan(root=None):
    return yaml.safe_load(open(os.path.join(root or ROOT, PLAN), encoding="utf-8"))


def seeds_of(g):
    a, b = g["seeds"]
    return list(range(int(a), int(b) + 1))


def cells(plan):
    """[(group, model, lr, seed, fold)] in seed-major order (balanced if a run stops early)."""
    out = []
    for group, g in plan["groups"].items():
        for s in seeds_of(g):
            for m in g["models"]:
                out.append((group, m, float(g["lr"]), s, s % 5))
    return sorted(out, key=lambda c: (c[3], c[0], c[1]))


def cell_dir(root, plan, model, lr, seed, fold):
    return os.path.join(root, plan["out_root"], f"s{seed}", "cv", "dme", f"{model}_{plan['backbone']}", f"lr{lr:g}", f"fold{fold}")


# ------------------------------------------------------------------ statistics
def loss_ratio(history) -> float:
    h = [float(x["train_loss"]) for x in history]
    if not h or not all(math.isfinite(v) for v in h):
        return float("inf")
    return h[-1] / h[0]


def is_collapse(history, epochs: int, ratio: float) -> bool:
    return len(history) < epochs or loss_ratio(history) > ratio


def fisher_greater(x0, n0, x1, n1) -> float:
    """One-sided Fisher exact p for H1: rate of group 0 > rate of group 1."""
    return float(fisher_exact([[x0, n0 - x0], [x1, n1 - x1]], alternative="greater")[1])


def wilson(x, n, z=1.959963984540054):
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(x0, n0, x1, n1):
    """Newcombe (1998) hybrid score interval (method 10) for p0 - p1."""
    p0, p1 = x0 / n0, x1 / n1
    l0, u0 = wilson(x0, n0)
    l1, u1 = wilson(x1, n1)
    d = p0 - p1
    return d, d - math.sqrt((p0 - l0) ** 2 + (u1 - p1) ** 2), d + math.sqrt((u0 - p0) ** 2 + (p1 - l1) ** 2)


def decide(x0, n0, x1, n1, alpha=0.05, min_diff=0.10):
    p = fisher_greater(x0, n0, x1, n1)
    d, lo, hi = newcombe(x0, n0, x1, n1)
    return dict(rate_M0=x0 / n0, rate_M1=x1 / n1, diff=d, newcombe_lo=lo, newcombe_hi=hi, p_fisher=p,
                GO=bool(p < alpha and d >= min_diff), rule=f"Fisher one-sided p < {alpha} and diff >= {min_diff}")


def hodges_lehmann(x, y):
    return float(np.median(np.subtract.outer(np.asarray(x, float), np.asarray(y, float))))


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


# ------------------------------------------------------------------ reading
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def collect(root=None, plan=None):
    root = root or ROOT
    plan = plan or load_plan(root)
    rec = yaml.safe_load(open(os.path.join(root, "configs", "j3x.yaml"), encoding="utf-8"))["recipe"]
    epochs, thr = int(rec["epochs"]), float(plan["rule"]["collapse_ratio"])
    rows, missing = [], []
    for group, m, lr, s, k in cells(plan):
        d = cell_dir(root, plan, m, lr, s, k)
        p = os.path.join(d, "DONE")
        if not os.path.exists(p):
            missing.append(os.path.relpath(d, root).replace("\\", "/"))
            continue
        done = json.load(open(p, encoding="utf-8"))
        if int(done.get("seed", -1)) != s or done.get("model") != m or int(done.get("fold", -1)) != k:
            raise ValueError(f"A2: DONE record does not match its cell: {d}")
        h = done["history"]
        rows.append(dict(group=group, model=m, lr=lr, seed=s, fold=k, ratio=loss_ratio(h), collapse=is_collapse(h, epochs, thr),
                         final_loss=float(h[-1]["train_loss"]) if h else float("nan"), done_sha256=sha(p)))
    return rows, missing


def arm(rows, group, model):
    return [r for r in rows if r["group"] == group and r["model"] == model]


def analyse(rows, plan):
    rule = plan["rule"]
    m0, m1 = arm(rows, "primary", "M0"), arm(rows, "primary", "M1")
    x0, x1 = sum(r["collapse"] for r in m0), sum(r["collapse"] for r in m1)
    out = dict(primary=decide(x0, len(m0), x1, len(m1), rule["alpha"], rule["min_diff"]))
    out["primary"].update(n_M0=len(m0), n_M1=len(m1), collapses_M0=x0, collapses_M1=x1)
    r0, r1 = [r["ratio"] for r in m0], [r["ratio"] for r in m1]
    out["ratio_distribution"] = dict(
        median_M0=float(np.median(r0)), median_M1=float(np.median(r1)),
        iqr_M0=[float(v) for v in np.percentile(r0, [25, 75])], iqr_M1=[float(v) for v in np.percentile(r1, [25, 75])],
        p_mannwhitney_M0_gt_M1=float(mannwhitneyu(r0, r1, alternative="greater").pvalue), hodges_lehmann_M0_minus_M1=hodges_lehmann(r0, r1))
    # paired view (same seed = same fold, data order and head initialisation): descriptive
    by = {(r["model"], r["seed"]): r["collapse"] for r in m0 + m1}
    seeds = sorted({r["seed"] for r in m0} & {r["seed"] for r in m1})
    b = sum(by[("M0", s)] and not by[("M1", s)] for s in seeds)
    c = sum(by[("M1", s)] and not by[("M0", s)] for s in seeds)
    out["paired_descriptive"] = dict(pairs=len(seeds), M0_only=b, M1_only=c, both=sum(by[("M0", s)] and by[("M1", s)] for s in seeds))
    mech = {}
    for m in plan["groups"]["mechanism"]["models"]:
        a = arm(rows, "mechanism", m)
        xa = sum(r["collapse"] for r in a)
        mech[m] = dict(n=len(a), collapses=xa, rate=xa / len(a) if a else float("nan"),
                       median_ratio=float(np.median([r["ratio"] for r in a])) if a else float("nan"),
                       p_vs_M0_lower=fisher_greater(x0, len(m0), xa, len(a)) if a else float("nan"),
                       p_vs_M1_higher=fisher_greater(xa, len(a), x1, len(m1)) if a else float("nan"))
    ph = holm({f"{m}:{k}": v[k] for m, v in mech.items() for k in ("p_vs_M0_lower", "p_vs_M1_higher")})
    for key, v in ph.items():
        m, k = key.split(":")
        mech[m][k + "_holm"] = v
    out["mechanism_descriptive"] = mech
    st = {}
    for m in plan["groups"]["stress"]["models"]:
        a = arm(rows, "stress", m)
        st[m] = dict(n=len(a), collapses=sum(r["collapse"] for r in a), median_ratio=float(np.median([r["ratio"] for r in a])) if a else float("nan"))
    out["stress_lr_descriptive"] = dict(lr=float(plan["groups"]["stress"]["lr"]), arms=st)
    return out


def run(root=None, write=True, require_lock=True):
    root = root or ROOT
    plan = load_plan(root)
    if require_lock and not os.path.exists(os.path.join(root, "prereg", "LOCKED_A2")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_A2 missing (addendum J3X-A2 not locked)")
    summ = os.path.join(root, "results", "j3x_a2", "summary.json")
    if os.path.exists(summ):
        raise SystemExit("ABORT: results/j3x_a2/summary.json exists (A2 is read once)")
    rows, missing = collect(root, plan)
    if missing:
        raise SystemExit(f"ABORT: {len(missing)} A2 cells missing, e.g. {missing[:3]}")
    out = dict(addendum="J3X-A2", **analyse(rows, plan), cells=rows)
    if write:
        os.makedirs(os.path.dirname(summ), exist_ok=True)
        json.dump(out, open(summ, "w", encoding="utf-8"), indent=1)
    return out
