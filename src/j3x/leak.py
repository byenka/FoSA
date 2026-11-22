"""Addendum J3X-L1: sensitivity of the A1 reading to duplicates WITHIN the pool that sit in different CV folds.
Implementation 1 of 2 (the second, independent one is audit/audit_leak.py). It reuses the locked A1 reader functions
(j3x.reader.tables / contrast / specificity / decide_main / null_dev) with an ITEM FILTER, and recomputes every analysis
twice: without exclusion (must reproduce results/j3x/summary.json exactly: a differential check of this code path) and
with every item of every leak-affected photograph excluded. The A1 verdict is not changed (addendum L1 §4).
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np
from scipy.stats import mannwhitneyu

from . import reader as R
from . import stats as S

N_BOOT = 2000


def affected(root):
    """L1 §2 (final): E1 = photographs in a CROSS_FOLD pair flagged by AUD-5 (DUPLICATE / REVIEW, incl. byte-identical);
    E2 (loose bound) = E1 plus every photograph in ANY CROSS_FOLD pair that reached the AUD-5 vessel check, whatever its
    decision. -> (E1, E2, {photo: reasons})."""
    e1, e2, why = set(), set(), {}
    p = os.path.join(root, "data", "audit", "j3x_dups_pool.csv")
    q = os.path.join(root, "data", "audit", "j3x_dups_pool_candidates.csv")
    if not (os.path.exists(p) and os.path.exists(q)):
        raise SystemExit("ABORT: AUD-5 tables missing (scripts/audit_dups_pool.py must pass first)")
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["class"] == "CROSS_FOLD" and r["decision"] in ("DUPLICATE", "REVIEW"):
                for k in (r["a"], r["b"]):
                    e1.add(k)
                    why.setdefault(k, set()).add("flagged" + ("_exact" if r.get("exact") == "1" else ""))
    with open(q, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["class"] == "CROSS_FOLD":
                for k in (r["a"], r["b"]):
                    e2.add(k)
                    why.setdefault(k, set()).add("candidate")
    return e1, e1 | e2, {k: sorted(v) for k, v in why.items()}


def _analyses(arms, labels, items, pool_items, lrs, n_boot, r0):
    T = {t: R.tables(p, labels, items, pool_items) for t, p in arms.items()}
    rf, m0 = "FoSA_dinov3", "M0_dinov3"
    loc = R.contrast(T[rf], T[m0], n_boot=n_boot)
    spec = R.specificity(T[rf], T[m0], n_boot=n_boot)
    attr = R.contrast(T[rf], T["FoSA-perm_dinov3"], n_boot=n_boot)
    out = dict(n_photos=len({items[i]["image_id"] for i in pool_items}), n_items=len(pool_items),
               auc={t: {c: {g: S.auc(*T[t][c][g][:2]) for g in ("loc", "pres", "ref")} for c in ("orig", "shift")} for t in T},
               primary=dict(loc_rf_vs_m0=loc, spec_rf_vs_m0=spec, loc_rf_vs_perm=attr, decision=R.decide_main(loc, spec, attr)))
    sota = {s: R.contrast(T[rf], T[s], n_boot=n_boot) for s in R.SOTA}
    adj = S.holm({s: v["p"] for s, v in sota.items()})
    for s in R.SOTA:
        sota[s]["p_holm"] = adj[s]
    out["sota"] = sota
    y, s_rf, g, ids = T[rf]["shift"]["loc"]
    out["r0"] = dict(auc_shift=S.auc(y, [r0[i] for i in ids]), rf_minus_r0=S.boot_diff(y, s_rf, [r0[i] for i in ids], g, n_boot=n_boot))
    return out


def run(root=None, n_boot=N_BOOT, write=True):
    root = root or R.ROOT
    if not os.path.exists(os.path.join(root, "prereg", "LOCKED_L1")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_L1 missing")
    out_p = os.path.join(root, "results", "j3x_leak", "summary.json")
    if os.path.exists(out_p):
        raise SystemExit("ABORT: results/j3x_leak/summary.json exists (read once)")
    e1, e2, why = affected(root)
    items = R.read_items()
    labels = R.read_csv_map(os.path.join(R.ROOT, "data", "dme", "dme_labels_pool.csv"), "image_id", "dme")
    lrs = R.lr_selected()
    arms = {R.tag(m): R.cv_preds(R.tag(m), lrs[R.tag(m)]) for m in R.CONFIGS}
    arms.update({R.tag(m, "eva02"): R.cv_preds(R.tag(m, "eva02"), lrs[R.tag(m, "eva02")]) for m in ("M0", "FoSA")})
    arms.update({s: R.cv_preds(s, lrs[s]) for s in R.SOTA})
    r0 = R.read_csv_map(os.path.join(R.ROOT, "outputs_r0", "r0_scores.csv"), "item_id", "r0", float)
    pool = [i for i, m in items.items() if m["role"].startswith("fold")]
    pool_photos = {items[i]["image_id"] for i in pool}
    keep = {"E1": [i for i in pool if items[i]["image_id"] not in e1], "E2": [i for i in pool if items[i]["image_id"] not in e2]}
    excl = e1
    kept = keep["E1"]
    res = dict(addendum="J3X-L1", n_boot=n_boot, affected_E1=sorted(pool_photos & e1), affected_E2=sorted(pool_photos & e2),
               affected_by={k: why[k] for k in sorted(pool_photos & e2)},
               original=_analyses(arms, labels, items, pool, lrs, n_boot, r0),
               excluded=_analyses(arms, labels, items, keep["E1"], lrs, n_boot, r0),
               excluded_loose=_analyses(arms, labels, items, keep["E2"], lrs, n_boot, r0))
    # S-L3: premise (folds 0-1), null gate (A1.1 rule), inner lr selection
    prem = {}
    for name, ids in (("original", None), ("excluded", set(keep["E1"])), ("excluded_loose", set(keep["E2"]))):
        d = {}
        for m in ("M0", "FoSA"):
            P = R.pooled([R.cell("cv", "dme", R.tag(m), lrs[R.tag(m)], f"fold{k}") for k in (0, 1)])
            use = sorted(P) if ids is None else sorted(i for i in P if i in ids)
            d[m] = R.tables(P, labels, items, use)
        prem[name] = S.auc(*d["FoSA"]["shift"]["loc"][:2]) - S.auc(*d["M0"]["shift"]["loc"][:2])
    res["premise_delta"] = prem
    nulls = {"original": {"M0": [], "FoSA": []}, "excluded": {"M0": [], "FoSA": []}}
    for r in range(8):
        for m in ("M0", "FoSA"):
            p = R.cell("null", "dme", R.tag(m), lrs[R.tag(m)], f"rep{r}")
            lab = R.read_csv_map(os.path.join(os.path.dirname(p), "labels_perm.csv"), "image_id", "dme")
            P = R.load_pred(p)
            for name, ids in (("original", None), ("excluded", set(kept))):
                use = sorted(P) if ids is None else sorted(i for i in P if i in ids)
                nulls[name][m].append(R.null_dev(R.tables(P, lab, items, use), items))
    res["null_median_dev"] = {n: {m: float(np.median(v)) for m, v in d.items()} for n, d in nulls.items()}
    inner = {}
    plan = __import__("yaml").safe_load(open(os.path.join(R.ROOT, "configs", "run_plan.yaml"), encoding="utf-8"))
    grid = __import__("yaml").safe_load(open(os.path.join(R.ROOT, "configs", "j3x.yaml"), encoding="utf-8"))["recipe"]["lr_grid"]
    for fam, (model, bb) in plan["lr_families"].items():
        t = f"{model}_{bb}" if model == "M0" else model
        aucs = {}
        for lr in grid:
            p = os.path.join(R.OUT, "inner", "dme", t, f"lr{lr:g}", "fold0_inner1", "pred.csv")
            P = R.load_pred(p)
            for name, ids in (("original", None), ("excluded", set(kept))):
                o = [i for i in sorted(P) if items[i]["rep"] < 0 and (ids is None or i in ids)]
                y = [int(labels[items[i]["image_id"]] >= 1) for i in o]
                s = [P[i][3][1] + P[i][3][2] for i in o]
                aucs.setdefault(name, {})[lr] = S.auc(y, s)
        inner[fam] = {n: dict(aucs=v, selected=min(lr for lr, a in v.items() if abs(a - max(v.values())) < 1e-12)) for n, v in aucs.items()}
    res["inner_lr"] = inner
    # S-L4: memorisation probe (orig items of the CV folds)
    mem = {}
    for t in ("FoSA_dinov3", "M0_dinov3"):
        P = arms[t]
        o = [i for i in pool if items[i]["rep"] < 0]
        pt = {i: float(P[i][3][labels[items[i]["image_id"]]]) for i in o}
        a = [pt[i] for i in o if items[i]["image_id"] in excl]
        b = [pt[i] for i in o if items[i]["image_id"] not in excl]
        mem[t] = dict(n_affected=len(a), median_p_true_affected=float(np.median(a)) if a else float("nan"),
                      median_p_true_other=float(np.median(b)),
                      p_mannwhitney_affected_more_confident=float(mannwhitneyu(a, b, alternative="greater").pvalue) if a else float("nan"))
    res["memorisation"] = mem
    E, El, Ox = res["excluded"]["primary"], res["excluded_loose"]["primary"], res["original"]["primary"]
    res["robust"] = dict(primary=bool(E["decision"]["GO"]), primary_loose=bool(El["decision"]["GO"]),
                         sota={s: bool(res["excluded"]["sota"][s]["p_holm"] < 0.05) for s in R.SOTA},
                         sota_loose={s: bool(res["excluded_loose"]["sota"][s]["p_holm"] < 0.05) for s in R.SOTA},
                         rule="L1 §4: P1 >= 0.02 & lo > 0, C1b lo > 0, A lo > 0 after exclusion (E1 and the loose bound E2)")
    res["delta_points"] = dict(P1=E["loc_rf_vs_m0"]["diff"] - Ox["loc_rf_vs_m0"]["diff"], C1b=E["spec_rf_vs_m0"]["diff"] - Ox["spec_rf_vs_m0"]["diff"],
                               A=E["loc_rf_vs_perm"]["diff"] - Ox["loc_rf_vs_perm"]["diff"])
    if write:
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        json.dump(res, open(out_p, "w", encoding="utf-8"), indent=1, default=float)
    return res
