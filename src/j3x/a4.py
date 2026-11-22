"""Addenda J3X-A4 (external validation + comparator update) and J3X-A3 (late fusion FoSA + R0): laptop readers, each
read ONCE into its own summary. Both read only the A4 predictions (final models applied to FGADR / OEFI, never retrained),
the R0 scores of the A4 sets and the label tables kept on the laptop.

Scores of a DME probability vector p (as the A1 reader): s_pres = p1 + p2, s_loc = p2 / (p1 + p2), s_ref = p2.
FGADR (mask-derived grade, scripts/fgadr_targets.py; photographs with valid landmarks only; bootstrap unit = image):
  T-loc = grade 2 vs 1 among grade >= 1 (s_loc) | T-pres = grade >= 1 vs 0 (s_pres) | T-ref = grade 2 vs 0-1 (s_ref)
OEFI (clinical binary DME, retina specialists; bootstrap unit = patient = first key of the file name): y = DME (s_ref).
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os

import numpy as np
import yaml
from scipy.stats import rankdata

from . import stats as S

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
N_BOOT = 2000
MODELS = ("FoSA_dinov3", "M0_dinov3", "S1", "S2", "S3", "S4-z", "C1", "S5", "S6")
COMPARATORS = ("S1", "S2", "S3", "S4-z", "C1", "S5", "S6")
CONTAMINATED = {"S5": "FLAIR pretraining includes IDRiD, Messidor-2, RFMiD and OIA-DDR (not FGADR, not OEFI)"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scores(p):
    return dict(pres=p[1] + p[2], loc=p[2] / max(p[1] + p[2], 1e-12), ref=p[2])


# ------------------------------------------------------------------ inputs
def read_items(root):
    with open(os.path.join(root, "data", "external", "j3x_items_a4.csv"), newline="", encoding="utf-8") as f:
        return {r["item_id"]: r for r in csv.DictReader(f) if int(r["rep"]) < 0}


def pred_paths(root, model):
    return sorted(glob.glob(os.path.join(root, "outputs_a4", "pred", model, "lr*", "seed*", "pred.csv")))


def mean_pred(paths):
    runs = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            d = {}
            for r in csv.DictReader(f):
                v = np.array([float(r["p0"]), float(r["p1"]), float(r["p2"])])
                d[r["item_id"]] = v / v.sum()
            runs.append(d)
    keys = set(runs[0])
    if any(set(d) != keys for d in runs):
        raise ValueError("seeds predict different items")
    return {k: np.mean([d[k] for d in runs], 0) for k in keys}


def load_preds(root):
    out, used = {}, []
    for m in MODELS:
        ps = pred_paths(root, m)
        if len(ps) != 3:
            raise SystemExit(f"ABORT: {m}: {len(ps)} of 3 applied final predictions")
        used += ps
        out[m] = mean_pred(ps)
    return out, used


def fgadr_targets(root):
    with open(os.path.join(root, "data", "external", "FGADR", "fgadr_targets.csv"), newline="", encoding="utf-8") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def oefi_labels(root):
    with open(os.path.join(root, "data", "external", "OEFI", "EYE FUNDUS.csv"), newline="", encoding="utf-8-sig") as f:
        out = {}
        for r in csv.DictReader(f):
            stem = os.path.splitext(str(r["Name"]).strip())[0]
            if stem and str(r["DME"]).strip() in ("0", "1"):
                out["OE_" + stem] = int(r["DME"])
        return out


def gradable(root, image_id, short):
    """VascX quality (EyeQ classes good / usable / reject): gradable = the reject output is not the largest."""
    p = os.path.join(root, "data", "provider", short, image_id, "provider.json")
    if not os.path.exists(p):
        return False
    q = json.load(open(p, encoding="utf-8")).get("quality") or {}
    v = [q.get("q1"), q.get("q2"), q.get("q3")]
    return None not in v and int(np.argmax(v)) != 2


def exclusions(root):
    """AUD-4: photographs flagged with a DME original are excluded from every A4 / A3 analysis."""
    p = os.path.join(root, "data", "audit", "j3x_exclude_a4.csv")
    if not os.path.exists(p):
        raise SystemExit("ABORT: data/audit/j3x_exclude_a4.csv missing (AUD-4 must pass first)")
    with open(p, newline="", encoding="utf-8") as f:
        return {r["image_id"] for r in csv.DictReader(f)}


def oe_groups(root, ids):
    """Bootstrap groups of OEFI: the patient (first key of the name) united (union-find) with every flagged oe~oe pair of
    AUD-4, so that a duplicate filed under two patient ids still falls into ONE group."""
    pat = {i: "P" + i.split("_")[1] for i in ids}
    parent = {k: k for k in set(pat.values())}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    p = os.path.join(root, "data", "audit", "j3x_dups_a4.csv")
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                a, b = r["query_id"], r["train_id"]
                if r["query_split"] == "oe" and r["train_split"] == "oe" and r["decision"] in ("DUPLICATE", "REVIEW") and a in pat and b in pat:
                    ra, rb = find(pat[a]), find(pat[b])
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    return {i: find(pat[i]) for i in ids}


def fg_groups(root, ids):
    """Bootstrap groups of FGADR: union-find over the flagged fg~fg pairs of AUD-4 (FGADR has no patient ids)."""
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    p = os.path.join(root, "data", "audit", "j3x_dups_a4.csv")
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                a, b = r["query_id"], r["train_id"]
                if r["query_split"] == "fg" and r["train_split"] == "fg" and r["decision"] in ("DUPLICATE", "REVIEW") and a in parent and b in parent:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}


def r0_scores(root):
    with open(os.path.join(root, "outputs_r0", "r0_scores_a4.csv"), newline="", encoding="utf-8") as f:
        return {r["item_id"]: float(r["r0"]) for r in csv.DictReader(f)}


# ------------------------------------------------------------------ tables
def fgadr_population(items, T, excl):
    return sorted(i for i, r in items.items() if r["set"] == "fgadr" and T.get(r["image_id"], {}).get("lm_valid") == "1"
                  and r["image_id"] not in excl)


def fgadr_table(items, P, T, target, subset=None, excl=frozenset(), groups=None):
    ids = fgadr_population(items, T, excl)
    if subset == "unambiguous":
        ids = [i for i in ids if T[items[i]["image_id"]]["unambiguous"] == "1"]
    g = np.array([int(T[items[i]["image_id"]]["grade"]) for i in ids])
    if target == "loc":
        keep = g >= 1
        y = (g[keep] == 2).astype(int)
    elif target == "pres":
        keep, y = np.ones(len(g), bool), (g >= 1).astype(int)
    else:
        keep, y = np.ones(len(g), bool), (g == 2).astype(int)
    ids = [i for i, k in zip(ids, keep) if k]
    s = {m: np.array([scores(P[m][i])[target] for i in ids]) for m in P}
    g = np.array([groups[i] for i in ids]) if groups else np.array(ids)
    return ids, y, s, g


def oefi_table(items, P, L, root=None, gradable_only=False, target="ref", excl=frozenset()):
    ids = sorted(i for i, r in items.items() if r["set"] == "oefi" and r["image_id"] in L and r["image_id"] not in excl)
    if gradable_only:
        ids = [i for i in ids if gradable(root, items[i]["image_id"], "oefi")]
    y = np.array([L[items[i]["image_id"]] for i in ids])
    s = {m: np.array([scores(P[m][i])[target] for i in ids]) for m in P}
    G = oe_groups(root, ids) if root else {i: i.split("_")[1] for i in ids}     # patient + oe~oe duplicates
    return ids, y, s, np.array([G[i] for i in ids])


def contrasts(y, s, groups, n_boot, ref="FoSA_dinov3", others=COMPARATORS):
    """FoSA minus each comparator: paired group bootstrap (S.boot_diff, which also gives the two-sided p), Holm over
    the comparators (as A1 §6)."""
    out = {t: S.boot_diff(y, s[ref], s[t], groups, n_boot=n_boot) for t in others}
    adj = S.holm({t: v["p"] for t, v in out.items()})
    for t in out:
        out[t]["p_holm"] = adj[t]
        if t in CONTAMINATED:
            out[t]["contamination"] = CONTAMINATED[t]
    return out


# ------------------------------------------------------------------ A4 reading
def read_a4(root=None, n_boot=N_BOOT, write=True):
    root = root or ROOT
    if not os.path.exists(os.path.join(root, "prereg", "LOCKED_A4")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_A4 missing")
    summ = os.path.join(root, "results", "j3x_a4", "summary.json")
    if os.path.exists(summ):
        raise SystemExit("ABORT: results/j3x_a4/summary.json exists (A4 is read once)")
    items = read_items(root)
    P, used = load_preds(root)
    T, L = fgadr_targets(root), oefi_labels(root)
    R0 = r0_scores(root)
    ex = exclusions(root)
    G = fg_groups(root, fgadr_population(items, T, ex))
    kw = dict(excl=ex, groups=G)
    out = dict(addendum="J3X-A4", n_boot=n_boot, excluded_aud4=sorted(ex))
    fg = {}
    for tgt in ("loc", "pres", "ref"):
        ids, y, s, g = fgadr_table(items, P, T, tgt, **kw)
        fg[tgt] = dict(n=len(ids), positives=int(y.sum()), auc={m: S.auc(y, s[m]) for m in s})
        if tgt == "loc":
            fg[tgt]["auc"]["R0"] = S.auc(y, [R0[i] for i in ids])
    ids, y, s, g = fgadr_table(items, P, T, "loc", **kw)
    _, yp, sp, gp = fgadr_table(items, P, T, "pres", **kw)
    fg["E_FG1_loc_rf_vs_m0"] = S.boot_diff(y, s["FoSA_dinov3"], s["M0_dinov3"], g, n_boot=n_boot)
    fg["E_FG1_loc_rf_vs_m0"]["replicated"] = bool(fg["E_FG1_loc_rf_vs_m0"]["lo"] > 0)
    fg["E_FG2_spec_rf_vs_m0"] = S.boot_spec((y, s["FoSA_dinov3"], s["M0_dinov3"], g), (yp, sp["FoSA_dinov3"], sp["M0_dinov3"], gp), n_boot=n_boot)
    fg["E_FG2_spec_rf_vs_m0"]["replicated"] = bool(fg["E_FG2_spec_rf_vs_m0"]["lo"] > 0)
    fg["sota_loc"] = contrasts(y, s, g, n_boot)
    fg["rf_minus_r0_loc"] = S.boot_diff(y, s["FoSA_dinov3"], np.array([R0[i] for i in ids]), g, n_boot=n_boot)
    iu, yu, su, gu = fgadr_table(items, P, T, "loc", subset="unambiguous", **kw)
    fg["sensitivity_unambiguous_loc_rf_vs_m0"] = dict(n=len(iu), **S.boot_diff(yu, su["FoSA_dinov3"], su["M0_dinov3"], gu, n_boot=n_boot))
    fg["landmarks_valid"] = sum(1 for i, r in items.items() if r["set"] == "fgadr" and T.get(r["image_id"], {}).get("lm_valid") == "1")
    fg["images"] = sum(1 for r in items.values() if r["set"] == "fgadr")
    fg["bootstrap_groups_loc"] = int(len(set(g)))
    out["fgadr"] = fg
    oe = {}
    for name, grad in (("gradable", True), ("all", False)):          # primary = gradable (as Messidor-2 in A1), A4 §3
        ids, y, s, g = oefi_table(items, P, L, root, grad, excl=ex)
        r = dict(n=len(ids), positives=int(y.sum()), patients=int(len({i.split("_")[1] for i in ids})),
                 bootstrap_groups=int(len(set(g))), auc={m: S.auc(y, s[m]) for m in s})
        r["auc"]["R0"] = S.auc(y, [R0[i] for i in ids])
        r["E_OE1_ref_rf_vs_m0"] = S.boot_diff(y, s["FoSA_dinov3"], s["M0_dinov3"], g, n_boot=n_boot)
        r["E_OE1_ref_rf_vs_m0"]["replicated"] = bool(r["E_OE1_ref_rf_vs_m0"]["lo"] > 0)
        if name == "gradable":
            r["sota_ref"] = contrasts(y, s, g, n_boot)
            r["rf_minus_r0_ref"] = S.boot_diff(y, s["FoSA_dinov3"], np.array([R0[i] for i in ids]), g, n_boot=n_boot)
            _, yq, sq, gq = oefi_table(items, P, L, root, True, "pres", excl=ex)
            r["auc_pres"] = {m: S.auc(yq, sq[m]) for m in sq}
        oe[name] = r
    out["oefi"] = oe
    out["generalisation"] = dict(fgadr=fg["E_FG1_loc_rf_vs_m0"]["replicated"], oefi=oe["gradable"]["E_OE1_ref_rf_vs_m0"]["replicated"],
                                 rule="per set: CI lower bound > 0; a strong claim needs both sets")
    out["pred_sha256"] = {os.path.relpath(p, root).replace("\\", "/"): sha(p) for p in used}
    if write:
        os.makedirs(os.path.dirname(summ), exist_ok=True)
        json.dump(out, open(summ, "w", encoding="utf-8"), indent=1, default=float)
    return out


# ------------------------------------------------------------------ A3 reading (late fusion)
def unit_rank(x):
    x = np.asarray(x, float)
    return rankdata(x) / len(x)


def fusion_scores(rf, r0):
    """Pre-specified fusion (A3): mean of the within-set rank-normalised scores (label-free; ranks over ALL photographs
    of the set that enter the analysis population before any target restriction)."""
    return 0.5 * unit_rank(rf) + 0.5 * unit_rank(r0)


def read_a3(root=None, n_boot=N_BOOT, write=True):
    root = root or ROOT
    if not os.path.exists(os.path.join(root, "prereg", "LOCKED_A3")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_A3 missing")
    summ = os.path.join(root, "results", "j3x_a3", "summary.json")
    if os.path.exists(summ):
        raise SystemExit("ABORT: results/j3x_a3/summary.json exists (A3 is read once)")
    items = read_items(root)
    rf = mean_pred(pred_paths(root, "FoSA_dinov3"))
    if len(pred_paths(root, "FoSA_dinov3")) != 3:
        raise SystemExit("ABORT: FoSA applied final predictions incomplete")
    R0 = r0_scores(root)
    T, L = fgadr_targets(root), oefi_labels(root)
    ex = exclusions(root)
    out = dict(addendum="J3X-A3", n_boot=n_boot, fusion="0.5 rank(FoSA) + 0.5 rank(R0), ranks over the set's population")
    # FGADR: population = photographs with valid landmarks, not excluded by AUD-4; ranks over it; evaluation on T-loc
    pop = fgadr_population(items, T, ex)
    G = fg_groups(root, pop)
    f = dict(zip(pop, fusion_scores([scores(rf[i])["loc"] for i in pop], [R0[i] for i in pop])))
    g = np.array([int(T[items[i]["image_id"]]["grade"]) for i in pop])
    ev = [i for i, gg in zip(pop, g) if gg >= 1]
    y = np.array([int(T[items[i]["image_id"]]["grade"]) == 2 for i in ev]).astype(int)
    a_f, a_rf, a_r0 = np.array([f[i] for i in ev]), np.array([scores(rf[i])["loc"] for i in ev]), np.array([R0[i] for i in ev])
    gr = np.array([G[i] for i in ev])
    fg = dict(n=len(ev), positives=int(y.sum()), auc=dict(fusion=S.auc(y, a_f), rf=S.auc(y, a_rf), r0=S.auc(y, a_r0)),
              fusion_minus_rf=S.boot_diff(y, a_f, a_rf, gr, n_boot=n_boot), fusion_minus_r0=S.boot_diff(y, a_f, a_r0, gr, n_boot=n_boot))
    fg["GO_fusion"] = bool(fg["fusion_minus_rf"]["lo"] > 0 and fg["fusion_minus_r0"]["lo"] > 0)
    out["fgadr_loc_primary"] = fg
    # OEFI (secondary): population = the gradable labelled photographs (A4 primary population); s_ref
    pop = sorted(i for i, r in items.items() if r["set"] == "oefi" and r["image_id"] in L and r["image_id"] not in ex
                 and gradable(root, r["image_id"], "oefi"))
    y = np.array([L[items[i]["image_id"]] for i in pop])
    a_rf, a_r0 = np.array([scores(rf[i])["ref"] for i in pop]), np.array([R0[i] for i in pop])
    a_f = fusion_scores(a_rf, a_r0)
    Go = oe_groups(root, pop)
    gp = np.array([Go[i] for i in pop])
    oe = dict(n=len(pop), positives=int(y.sum()), auc=dict(fusion=S.auc(y, a_f), rf=S.auc(y, a_rf), r0=S.auc(y, a_r0)),
              fusion_minus_rf=S.boot_diff(y, a_f, a_rf, gp, n_boot=n_boot), fusion_minus_r0=S.boot_diff(y, a_f, a_r0, gp, n_boot=n_boot))
    oe["both_lo_gt_0"] = bool(oe["fusion_minus_rf"]["lo"] > 0 and oe["fusion_minus_r0"]["lo"] > 0)
    out["oefi_ref_secondary"] = oe
    if write:
        os.makedirs(os.path.dirname(summ), exist_ok=True)
        json.dump(out, open(summ, "w", encoding="utf-8"), indent=1, default=float)
    return out
