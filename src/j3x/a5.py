"""Addendum J3X-A5, development gate of FoSA-D (exploratory: every set here was SEEN by A1 / A4). Decides only whether
FoSA-D earns the fresh confirmatory test (A5 §5); it is never a claim of the paper.

G1  FGADR T-loc   AUC(FoSA-D) - AUC(FoSA) >= G1_MIN and 95 % CI lower bound > 0   (A4 population, groups, exclusions)
G2  OEFI gradable AUC(FoSA-D) - AUC(FoSA) point estimate >= -NI                    (no clear harm, A4 primary population)
G3  pool CV T-loc AUC(FoSA-D) - AUC(FoSA) point estimate >= -NI                    (no clear harm; shift items, A1 CV preds)
DEV GO = G1 and G2 and G3. Paired group bootstrap 2000 (j3x.stats.boot_diff, seed 0), as A1 / A4; CIs of G2 / G3 reported.
G2 / G3 read the POINT estimate: a CI-based non-inferiority margin of 0.01 failed the calibration before the lock (a model
EQUAL to FoSA failed it in most simulated worlds, because the CI half-widths are 0.013 to 0.026; tests/test_a5.py).
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from . import a4 as A
from . import reader as R
from . import stats as S

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
V2, REF, M0 = "FoSA-D_dinov3", "FoSA_dinov3", "M0_dinov3"
G1_MIN, NI = 0.02, 0.02
N_BOOT = 2000
LR_REF = 3e-05                                     # the A1 lr of FoSA and M0 (configs/lr_selected.yaml), also used by v2


def decide(g1: dict, g2: dict, g3: dict) -> dict:
    p1 = bool(g1["diff"] >= G1_MIN and g1["lo"] > 0)
    p2 = bool(g2["diff"] >= -NI)
    p3 = bool(g3["diff"] >= -NI)
    return dict(G1=p1, G2=p2, G3=p3, DEV_GO=bool(p1 and p2 and p3),
                rule=f"G1 FGADR T-loc diff >= {G1_MIN} and lo > 0; G2 OEFI diff >= -{NI}; G3 pool CV T-loc diff >= -{NI}")


def v2_pred_paths(root):
    return sorted(glob.glob(os.path.join(root, "outputs_a5", "pred", V2, "lr*", "seed*", "pred.csv")))


def v2_cv_paths(root):
    return sorted(glob.glob(os.path.join(root, "outputs_a5", "train", "cv", "dme", V2, "lr*", "fold*", "pred.csv")))


def external(root, n_boot=N_BOOT):
    items = A.read_items(root)
    P = {m: A.mean_pred(A.pred_paths(root, m)) for m in (REF, M0)}
    vp = v2_pred_paths(root)
    if len(vp) != 3:
        raise SystemExit(f"ABORT: {V2}: {len(vp)} of 3 applied final predictions")
    P[V2] = A.mean_pred(vp)
    T, L, R0, ex = A.fgadr_targets(root), A.oefi_labels(root), A.r0_scores(root), A.exclusions(root)
    G = A.fg_groups(root, A.fgadr_population(items, T, ex))
    fg = {}
    for tgt in ("loc", "pres", "ref"):
        ids, y, s, g = A.fgadr_table(items, P, T, tgt, excl=ex, groups=G)
        fg[tgt] = dict(n=len(ids), auc={m: S.auc(y, s[m]) for m in s})
    ids, y, s, g = A.fgadr_table(items, P, T, "loc", excl=ex, groups=G)
    fg["v2_minus_rf_loc"] = S.boot_diff(y, s[V2], s[REF], g, n_boot=n_boot)
    fg["v2_minus_m0_loc"] = S.boot_diff(y, s[V2], s[M0], g, n_boot=n_boot)
    fg["v2_minus_r0_loc"] = S.boot_diff(y, s[V2], np.array([R0[i] for i in ids]), g, n_boot=n_boot)
    ids, y, s, g = A.oefi_table(items, P, L, root, True, excl=ex)
    oe = dict(n=len(ids), auc={m: S.auc(y, s[m]) for m in s},
              v2_minus_rf_ref=S.boot_diff(y, s[V2], s[REF], g, n_boot=n_boot),
              v2_minus_m0_ref=S.boot_diff(y, s[V2], s[M0], g, n_boot=n_boot))
    return fg, oe


def pool(root, n_boot=N_BOOT):
    items = R.read_items(os.path.join(root, "data", "dme", "j3x_items.csv"))
    labels = R.read_csv_map(os.path.join(root, "data", "dme", "dme_labels_pool.csv"), "image_id", "dme")
    cv = v2_cv_paths(root)
    if len(cv) != 5:
        raise SystemExit(f"ABORT: {V2}: {len(cv)} of 5 CV folds")
    ref = [R.cell("cv", "dme", REF, LR_REF, f"fold{k}", root=os.path.join(root, "outputs")) for k in range(5)]
    m0 = [R.cell("cv", "dme", M0, LR_REF, f"fold{k}", root=os.path.join(root, "outputs")) for k in range(5)]
    tv, tr, tm = (R.tables(R.pooled(p), labels, items) for p in (cv, ref, m0))
    return dict(n_loc_shift=len(tv["shift"]["loc"][0]),
                auc_loc_shift={V2: S.auc(*tv["shift"]["loc"][:2]), REF: S.auc(*tr["shift"]["loc"][:2]), M0: S.auc(*tm["shift"]["loc"][:2])},
                v2_minus_rf_loc_shift=R.contrast(tv, tr, "shift", "loc", n_boot),
                v2_minus_m0_loc_shift=R.contrast(tv, tm, "shift", "loc", n_boot))


def read_dev(root=None, n_boot=N_BOOT, write=True):
    root = root or ROOT
    if not os.path.exists(os.path.join(root, "prereg", "LOCKED_A5")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_A5 missing")
    summ = os.path.join(root, "results", "j3x_a5dev", "summary.json")
    if os.path.exists(summ):
        raise SystemExit("ABORT: results/j3x_a5dev/summary.json exists (the A5 development gate is read once)")
    fg, oe = external(root, n_boot)
    pl = pool(root, n_boot)
    out = dict(addendum="J3X-A5 development gate (exploratory; SEEN sets)", n_boot=n_boot, fgadr=fg, oefi_gradable=oe, pool=pl,
               decision=decide(fg["v2_minus_rf_loc"], oe["v2_minus_rf_ref"], pl["v2_minus_rf_loc_shift"]),
               pred_sha256={os.path.relpath(p, root).replace("\\", "/"): A.sha(p) for p in v2_pred_paths(root) + v2_cv_paths(root)})
    if write:
        os.makedirs(os.path.dirname(summ), exist_ok=True)
        json.dump(out, open(summ, "w", encoding="utf-8"), indent=1, default=float)
    return out
