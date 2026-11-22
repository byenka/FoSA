"""Addendum J3X-A6: confirmatory test on SUSTech-SYSU (fresh: no J3X model, rule or design decision has seen it).
prereg/ADDENDUM_J3X-A6.md. Read once by scripts/read_a6.py -> results/j3x_a6/summary.json (refuses without LOCKED_A6, twice).

Labels: expert-geometry DME grades (scripts/sustech_targets.py; fovea and OD from the dataset's expert annotations, not
VascX). Population: landmark-valid images (expert d_OF/DD in [1.8, 3.6]) not excluded by AUD-6. Bootstrap groups: images
united by flagged su~su pairs of AUD-6 (union-find); SUSTech has no patient ids.

Primary target T-ref: y = grade 2 (hard exudate within 1 DD of the fovea) vs grades 0-1, score s_ref = p2 (as Messidor-2 in
A1 and OEFI in A4). Families (each decided by its own pre-specified rule):
  F1  FoSA - M0                                            CI lower bound > 0
  F2  FoSA - each of S1, S2, S3, S4-z, C1, S6               Holm over the 6 (p_holm < 0.05 and diff > 0)
  F3  hybrid - FoSA and hybrid - R0                        both CI lower bounds > 0  (the A3 rule)
  F4  hybrid - each of S1, S2, S3, S4-z, C1, S6               Holm over the 6
S5 FLAIR pretrained on SUSTech-SYSU (FLAIR README, dataset 30): reported, flagged contaminated, outside every Holm family.
hybrid = 0.5 rank(FoSA) + 0.5 rank(R0), ranks over the population before any target restriction (A3 fusion, unchanged).
Secondary / descriptive: the same contrasts on T-loc (grade 2 vs 1, s_loc) and T-pres; margin sensitivity (unambiguous);
the box-centre grade variant; all AUCs.
"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

from . import a4 as A
from . import stats as S

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
N_BOOT = 2000
RF, M0 = "FoSA_dinov3", "M0_dinov3"
SOTA6 = ["S1", "S2", "S3", "S4-z", "C1", "S6"]
CONTAMINATED = {"S5": "FLAIR pretraining includes SUSTech-SYSU (FLAIR README, pretraining dataset 30)"}
MODELS = [RF, M0] + SOTA6 + ["S5"]


def read_items(root):
    with open(os.path.join(root, "data", "external", "j3x_items_a6.csv"), newline="", encoding="utf-8") as f:
        return {r["item_id"]: r for r in csv.DictReader(f) if int(r["rep"]) < 0 and r["set"] == "sustech"}


def pred_paths(root, model):
    return sorted(glob.glob(os.path.join(root, "outputs_a6", "pred", model, "lr*", "seed*", "pred.csv")))


def load_preds(root):
    out, used = {}, []
    for m in MODELS:
        ps = pred_paths(root, m)
        if len(ps) != 3:
            raise SystemExit(f"ABORT: {m}: {len(ps)} of 3 applied final predictions")
        used += ps
        out[m] = A.mean_pred(ps)
    return out, used


def targets(root):
    with open(os.path.join(root, "data", "external", "SusTech", "sustech_targets.csv"), newline="", encoding="utf-8") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def exclusions(root):
    p = os.path.join(root, "data", "audit", "j3x_exclude_a6.csv")
    if not os.path.exists(p):
        raise SystemExit("ABORT: data/audit/j3x_exclude_a6.csv missing (AUD-6 must pass first)")
    with open(p, newline="", encoding="utf-8") as f:
        return {r["image_id"] for r in csv.DictReader(f)}


def groups(root, ids):
    """Union-find over the flagged su~su pairs of AUD-6."""
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    p = os.path.join(root, "data", "audit", "j3x_dups_a6.csv")
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                a, b = r["query_id"], r["train_id"]
                if r["query_split"] == "su" and r["train_split"] == "su" and r["decision"] in ("DUPLICATE", "REVIEW") and a in parent and b in parent:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}


def r0_scores(root):
    with open(os.path.join(root, "outputs_r0", "r0_scores_a6.csv"), newline="", encoding="utf-8") as f:
        return {r["item_id"]: float(r["r0"]) for r in csv.DictReader(f)}


def population(items, T, excl):
    return sorted(i for i, r in items.items() if T.get(r["image_id"], {}).get("lm_valid") == "1" and r["image_id"] not in excl)


def table(items, P, T, pop, target, subset=None, grade_col="grade"):
    """-> ids, y, scores {model: array}, keep-mask over pop (for the hybrid ranks)."""
    g = np.array([int(T[items[i]["image_id"]][grade_col]) for i in pop])
    keep = np.ones(len(pop), bool)
    if subset == "unambiguous":
        keep &= np.array([T[items[i]["image_id"]]["unambiguous"] == "1" for i in pop])
    if target == "loc":
        keep &= g >= 1
        y, kind = (g == 2).astype(int), "loc"
    elif target == "pres":
        y, kind = (g >= 1).astype(int), "pres"
    else:
        y, kind = (g == 2).astype(int), "ref"
    ids = [i for i, k in zip(pop, keep) if k]
    s = {m: np.array([A.scores(P[m][i])[kind] for i in ids]) for m in P}
    return ids, y[keep], s, keep, kind


def hybrid(items, P, R0, pop, kind, keep):
    """A3 fusion: ranks over the whole population, then the target restriction."""
    rf = [A.scores(P[RF][i])[kind] for i in pop]
    return A.fusion_scores(rf, [R0[i] for i in pop])[keep]


def families(y, s, h, r0, g, n_boot):
    def holm_family(ref):
        out = {t: S.boot_diff(y, ref, s[t], g, n_boot=n_boot) for t in SOTA6}
        adj = S.holm({t: v["p"] for t, v in out.items()})
        for t in out:
            out[t]["p_holm"] = adj[t]
            out[t]["claim"] = bool(adj[t] < 0.05 and out[t]["diff"] > 0)
        return out
    F1 = S.boot_diff(y, s[RF], s[M0], g, n_boot=n_boot)
    F1["claim"] = bool(F1["lo"] > 0)
    F3 = dict(hybrid_minus_rf=S.boot_diff(y, h, s[RF], g, n_boot=n_boot), hybrid_minus_r0=S.boot_diff(y, h, r0, g, n_boot=n_boot))
    F3["claim"] = bool(F3["hybrid_minus_rf"]["lo"] > 0 and F3["hybrid_minus_r0"]["lo"] > 0)
    s5 = dict(rf_minus_s5=S.boot_diff(y, s[RF], s["S5"], g, n_boot=n_boot), hybrid_minus_s5=S.boot_diff(y, h, s["S5"], g, n_boot=n_boot),
              contamination=CONTAMINATED["S5"])
    return dict(F1_rf_minus_m0=F1, F2_rf_minus_sota=holm_family(s[RF]), F3_hybrid=F3, F4_hybrid_minus_sota=holm_family(h),
                S5_descriptive=s5, rf_minus_r0=S.boot_diff(y, s[RF], r0, g, n_boot=n_boot))


def analyse(items, P, T, R0, pop, G, target, n_boot, subset=None, grade_col="grade"):
    ids, y, s, keep, kind = table(items, P, T, pop, target, subset, grade_col)
    h = hybrid(items, P, R0, pop, kind, keep)
    r0 = np.array([R0[i] for i in ids])
    g = np.array([G[i] for i in ids])
    auc = {m: S.auc(y, s[m]) for m in s}
    auc.update(R0=S.auc(y, r0), hybrid=S.auc(y, h))
    return dict(n=len(ids), positives=int(y.sum()), bootstrap_groups=int(len(set(g))), auc=auc, **families(y, s, h, r0, g, n_boot))


def read_a6(root=None, n_boot=N_BOOT, write=True):
    root = root or ROOT
    if not os.path.exists(os.path.join(root, "prereg", "LOCKED_A6")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_A6 missing")
    summ = os.path.join(root, "results", "j3x_a6", "summary.json")
    if os.path.exists(summ):
        raise SystemExit("ABORT: results/j3x_a6/summary.json exists (A6 is read once)")
    items = read_items(root)
    P, used = load_preds(root)
    T, R0, ex = targets(root), r0_scores(root), exclusions(root)
    pop = population(items, T, ex)
    G = groups(root, pop)
    out = dict(addendum="J3X-A6", n_boot=n_boot, excluded_aud6=sorted(ex), population=len(pop),
               primary_T_ref=analyse(items, P, T, R0, pop, G, "ref", n_boot),
               secondary_T_loc=analyse(items, P, T, R0, pop, G, "loc", n_boot),
               descriptive_T_pres=analyse(items, P, T, R0, pop, G, "pres", n_boot),
               sensitivity_T_ref_unambiguous=analyse(items, P, T, R0, pop, G, "ref", n_boot, subset="unambiguous"),
               sensitivity_T_ref_box_centre=analyse(items, P, T, R0, pop, G, "ref", n_boot, grade_col="grade_center"))
    pr = out["primary_T_ref"]
    out["decision"] = dict(F1=pr["F1_rf_minus_m0"]["claim"], F2={t: v["claim"] for t, v in pr["F2_rf_minus_sota"].items()},
                           F3=pr["F3_hybrid"]["claim"], F4={t: v["claim"] for t, v in pr["F4_hybrid_minus_sota"].items()},
                           rule="F1/F3: CI lower bound > 0; F2/F4: Holm over 6 SOTA, p_holm < 0.05 and diff > 0; target T-ref")
    out["pred_sha256"] = {os.path.relpath(p, root).replace("\\", "/"): A.sha(p) for p in used}
    if write:
        os.makedirs(os.path.dirname(summ), exist_ok=True)
        json.dump(out, open(summ, "w", encoding="utf-8"), indent=1, default=float)
    return out
