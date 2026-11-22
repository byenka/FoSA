"""The locked J3X reader (addendum J3X-A1 §6-§8), laptop only. Kontrak §9, A10.

gate(): stage B1 -> premise (futility) + null gate; writes prereg/GATE_B1.json always and prereg/GATE_B1_PASSED only on PASS.
run():  stage B2 -> every decision of §6, ONCE (refuses without LOCKED and a passed gate, refuses when the summary exists).
Labels are read here only: pool DME (CV), Messidor-2 adjudicated DME, RFMiD test, IDRiD test (descriptive).
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os

import numpy as np
import yaml

from . import stats as S

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "outputs")
RES = os.path.join(ROOT, "results", "j3x")
PRE = os.path.join(ROOT, "prereg")
MIN_GAIN, FUTILITY, NULL_DEV, N_BOOT = 0.02, -0.02, 0.1, 2000
CONFIGS = ("M0", "M0-z", "M1", "M12", "M12-z", "M12-r", "M12-l", "FoSA", "FoSA-tmpl", "FoSA-perm")
SOTA = ("S1", "S2", "S3", "S4-g", "S4-z", "C1")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


# ------------------------------------------------------------------ inputs
def read_items(path=None):
    path = path or os.path.join(ROOT, "data", "dme", "j3x_items.csv")
    with open(path, newline="", encoding="utf-8") as f:
        return {r["item_id"]: dict(image_id=r["image_id"], rep=int(r["rep"]), cond=r["cond"], group=r["group"],
                                   role=r["role"], fold=int(r["fold"]), source=r.get("source", "")) for r in csv.DictReader(f)}


def read_csv_map(path, key, val, cast=int):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r[key]: cast(float(r[val])) for r in csv.DictReader(f)}


def load_pred(path):
    """DME pred.csv -> {item_id: (image_id, rep, cond, p (3,) renormalised)}."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = np.array([float(r["p0"]), float(r["p1"]), float(r["p2"])])
            out[r["item_id"]] = (r["image_id"], int(r["rep"]), r["cond"], p / p.sum())
    return out


def tag(model, bb="dinov3"):
    return f"{model}_{bb}" if model in CONFIGS else model


def cell(mode, task, t, lr, celltag, root=None):
    return os.path.join(root or OUT, mode, task, t, f"lr{lr:g}", celltag, "pred.csv")


def lr_selected():
    return yaml.safe_load(open(os.path.join(ROOT, "configs", "lr_selected.yaml"), encoding="utf-8"))


def pooled(paths):
    out = {}
    for p in paths:
        d = load_pred(p)
        dup = set(d) & set(out)
        if dup:
            raise ValueError(f"item predicted twice: {sorted(dup)[:3]}")
        out.update(d)
    return out


def mean_seeds(paths):
    preds = [load_pred(p) for p in paths]
    keys = set(preds[0])
    if any(set(d) != keys for d in preds):
        raise ValueError("seeds predict different items")
    return {k: (preds[0][k][0], preds[0][k][1], preds[0][k][2], np.mean([d[k][3] for d in preds], 0)) for k in keys}


# ------------------------------------------------------------------ tables
def scores(p):
    return dict(pres=p[1] + p[2], loc=p[2] / max(p[1] + p[2], 1e-12), ref=p[2])


def tables(preds: dict, labels: dict, items: dict, item_ids=None):
    """-> {cond: {target: (y, s, groups, ids)}} in a fixed item order (sorted ids), labels by image."""
    ids = sorted(item_ids if item_ids is not None else preds)
    out = {}
    for cond in ("orig", "shift"):
        it = [i for i in ids if items[i]["cond"] == cond and items[i]["image_id"] in labels]
        lab = np.array([labels[items[i]["image_id"]] for i in it])
        g = np.array([items[i]["group"] for i in it])
        sc = {t: np.array([scores(preds[i][3])[t] for i in it]) for t in ("pres", "loc", "ref")}
        keep = lab >= 1
        out[cond] = dict(loc=((lab[keep] == 2).astype(int), sc["loc"][keep], g[keep], [i for i, k in zip(it, keep) if k]),
                         pres=((lab >= 1).astype(int), sc["pres"], g, it), ref=((lab == 2).astype(int), sc["ref"], g, it))
    return out


def contrast(ta, tb, cond="shift", target="loc", n_boot=N_BOOT):
    y, sa, g, ia = ta[cond][target]
    y2, sb, g2, ib = tb[cond][target]
    if ia != ib:
        raise ValueError("arms do not cover the same items")
    return S.boot_diff(y, sa, sb, g, n_boot=n_boot)


def specificity(ta, tb, cond="shift", n_boot=N_BOOT):
    yl, al, gl, il = ta[cond]["loc"]
    _, bl, _, il2 = tb[cond]["loc"]
    yp, ap_, gp, ip = ta[cond]["pres"]
    _, bp, _, ip2 = tb[cond]["pres"]
    if il != il2 or ip != ip2:
        raise ValueError("arms do not cover the same items")
    return S.boot_spec((yl, al, bl, gl), (yp, ap_, bp, gp), n_boot=n_boot)


def decide_main(loc, spec, attr, min_gain=MIN_GAIN):
    """Addendum §6: P1 (gain >= min_gain, CI lower > 0), C1b (specificity CI lower > 0), A (attribution CI lower > 0)."""
    p1 = loc["diff"] >= min_gain and loc["lo"] > 0
    c1 = spec["lo"] > 0
    a = attr["lo"] > 0 if attr is not None else False
    return dict(P1=bool(p1), C1b=bool(c1), A=bool(a), GO=bool(p1 and c1 and a), rule="J3X-A1 §6")


# ------------------------------------------------------------------ gate (stage B1)
def null_dev(tab, items):
    """Amendment J3X-A1.1: the null labels are permuted WITHIN source strata, so a score that only recognises the source
    already separates them in the pooled AUC (the source prevalences differ). The deviation is therefore read on same-source
    pairs only, whose expectation under this null is 0.5."""
    y, s, _, ids = tab["shift"]["loc"]
    src = [items[i]["source"] for i in ids]
    if any(not x for x in src):
        raise ValueError("item without a source: the within-source null deviation needs every item's source")
    return abs(S.auc_within(y, s, src) - 0.5)


def gate(write=True, root=None, n_boot=N_BOOT):
    root = root or OUT
    items = read_items()
    labels = read_csv_map(os.path.join(ROOT, "data", "dme", "dme_labels_pool.csv"), "image_id", "dme")
    lrs = lr_selected()
    used = []
    # premise / futility: folds 0 and 1 of the CV cells, shift condition
    prem = {}
    for m in ("M0", "FoSA"):
        ps = [cell("cv", "dme", tag(m), lrs[tag(m)], f"fold{k}", root) for k in (0, 1)]
        used += ps
        prem[m] = tables(pooled(ps), labels, items)
    d_prem = S.auc(*prem["FoSA"]["shift"]["loc"][:2]) - S.auc(*prem["M0"]["shift"]["loc"][:2])
    premise = dict(delta_auc_loc_shift=d_prem, rule=f"> {FUTILITY}", passed=bool(d_prem > FUTILITY))
    # null gate: 8 replicates, fold 0 held out, permuted labels (labels_perm.csv of each cell, identical across arms)
    reps = []
    for r in range(8):
        tabs, perm = {}, None
        for m in ("M0", "FoSA"):
            p = cell("null", "dme", tag(m), lrs[tag(m)], f"rep{r}", root)
            lp = os.path.join(os.path.dirname(p), "labels_perm.csv")
            if not (os.path.exists(p) and os.path.exists(lp)):
                reps.append(dict(rep=r, present=False))
                break
            used += [p, lp]
            lab = read_csv_map(lp, "image_id", "dme")
            if perm is not None and lab != perm:
                raise ValueError(f"null rep {r}: arms used different permutations")
            perm = lab
            tabs[m] = tables(load_pred(p), lab, items)
        else:
            loc = contrast(tabs["FoSA"], tabs["M0"], n_boot=n_boot)
            spec = specificity(tabs["FoSA"], tabs["M0"], n_boot=n_boot)
            go = loc["diff"] >= MIN_GAIN and loc["lo"] > 0 and spec["lo"] > 0
            reps.append(dict(rep=r, present=True, go_null=bool(go), loc=loc, spec=spec,
                             dev={m: null_dev(tabs[m], items) for m in tabs},
                             dev_pooled_A1={m: abs(S.auc(*tabs[m]["shift"]["loc"][:2]) - 0.5) for m in tabs}))
    present = [x for x in reps if x["present"]]
    med = {m: float(np.median([x["dev"][m] for x in present])) if present else float("nan") for m in ("M0", "FoSA")}
    med_a1 = {m: float(np.median([x["dev_pooled_A1"][m] for x in present])) if present else float("nan") for m in ("M0", "FoSA")}
    null = dict(replicates=len(present), go_null=sum(x["go_null"] for x in present), median_dev=med, reps=reps,
                median_dev_rule="J3X-A1.1: |within-source AUC T-loc shift - 0.5| (same-source pairs only)",
                median_dev_pooled_A1=med_a1, passed_pooled_A1_reported_only=bool(all(v < NULL_DEV for v in med_a1.values())),
                passed=bool(len(present) == 8 and sum(x["go_null"] for x in present) == 0 and all(v < NULL_DEV for v in med.values())))
    verdict = "PASS" if premise["passed"] and null["passed"] else ("STOP_futility" if not premise["passed"] else "FAIL_null")
    rec = dict(verdict=verdict, premise=premise, null=null, pred_sha256={rel(p): sha(p) for p in used}, rule="J3X-A1 §7 as amended by J3X-A1.1")
    if write:
        os.makedirs(PRE, exist_ok=True)
        json.dump(rec, open(os.path.join(PRE, "GATE_B1.json"), "w", encoding="utf-8"), indent=1)
        if verdict == "PASS":
            json.dump(rec, open(os.path.join(PRE, "GATE_B1_PASSED"), "w", encoding="utf-8"), indent=1)
    return rec


# ------------------------------------------------------------------ run (stage B2), once
A12_RATIO = 0.7


def a12_record(root=None):
    """Amendment J3X-A1.2 disclosure: the cells rerun after a training collapse (RERUN.json) and every B2 cell whose kept
    training-loss history still meets the collapse rule (last / first > 0.7)."""
    root = root or OUT
    reruns = sorted(rel(p) for p in glob.glob(os.path.join(root, "*", "*", "*", "*", "*", "RERUN.json")))
    remaining = []
    for p in sorted(glob.glob(os.path.join(root, "cv", "*", "*", "*", "*", "DONE")) + glob.glob(os.path.join(root, "final", "*", "*", "*", "*", "DONE"))):
        h = [float(x["train_loss"]) for x in json.load(open(p, encoding="utf-8")).get("history", [])]
        if h and h[-1] / h[0] > A12_RATIO:
            remaining.append(dict(cell=rel(os.path.dirname(p)), ratio=h[-1] / h[0]))
    return dict(rule=f"J3X-A1.2: last/first training loss > {A12_RATIO} -> rerun with seed + 1000 k (k <= 2)",
                reruns=reruns, still_collapsed=remaining)


def a13_sensitivity(arms, labels, items, pool_items, lrs, T, attr, n_boot=N_BOOT):
    """Amendment J3X-A1.3, DESCRIPTIVE only: the primary contrast with M0 fold 4 (slow start, kept by the A1.2 rule) replaced
    by its rerun with seed 3026 (outputs_sens/). The confirmatory decision stays out["primary"]."""
    m0 = "M0_dinov3"
    p = os.path.join(ROOT, "outputs_sens", "cv", "dme", m0, f"lr{lrs[m0]:g}", "fold4", "pred.csv")
    if not os.path.exists(p):
        return dict(status="missing", cell=rel(p))
    sens = load_pred(p)
    base = dict(arms[m0])
    f4 = {i for i in base if items[i]["fold"] == 4}
    if set(sens) != f4:
        raise ValueError("A1.3: the sensitivity cell does not predict exactly the fold-4 items of M0")
    base.update(sens)
    Ts = tables(base, labels, items, pool_items)
    loc = contrast(T["FoSA_dinov3"], Ts, n_boot=n_boot)
    spec = specificity(T["FoSA_dinov3"], Ts, n_boot=n_boot)
    done = os.path.join(os.path.dirname(p), "DONE")
    h = [float(x["train_loss"]) for x in json.load(open(done, encoding="utf-8"))["history"]] if os.path.exists(done) else []
    return dict(status="ok", descriptive=True, rule="J3X-A1.3 (descriptive; the decision is out['primary'])", cell=rel(p),
                pred_sha256=sha(p), train_loss_ratio=(h[-1] / h[0]) if h else None,
                auc_m0_loc_shift=S.auc(*Ts["shift"]["loc"][:2]), loc_rf_vs_m0=loc, spec_rf_vs_m0=spec,
                decision_as_if=decide_main(loc, spec, attr))


A13_LR = 1e-5


def a13_lr_robustness(labels, items, pool_items, n_boot=N_BOOT):
    """Amendment J3X-A1.3 (b), DESCRIPTIVE only: M0 and FoSA (DINOv3) trained at lr 1e-5 (outside the locked grid, where
    M0 trains stably), CV folds 0-4 from outputs_sens/: P1 and C1b point estimates and CIs. No attribution arm, no GO."""
    sens = os.path.join(ROOT, "outputs_sens")
    paths = {m: [cell("cv", "dme", m, A13_LR, f"fold{k}", sens) for k in range(5)] for m in ("M0_dinov3", "FoSA_dinov3")}
    missing = [rel(p) for ps in paths.values() for p in ps if not os.path.exists(p)]
    if missing:
        return dict(status="missing", missing=missing)
    Tl = {m: tables(pooled(ps), labels, items, pool_items) for m, ps in paths.items()}
    loc = contrast(Tl["FoSA_dinov3"], Tl["M0_dinov3"], n_boot=n_boot)
    spec = specificity(Tl["FoSA_dinov3"], Tl["M0_dinov3"], n_boot=n_boot)
    return dict(status="ok", descriptive=True, lr=A13_LR, rule="J3X-A1.3 (b), descriptive; no decision",
                auc_loc_shift={m: S.auc(*Tl[m]["shift"]["loc"][:2]) for m in Tl},
                auc_pres_shift={m: S.auc(*Tl[m]["shift"]["pres"][:2]) for m in Tl},
                loc_rf_vs_m0=loc, spec_rf_vs_m0=spec,
                P1_as_if=bool(loc["diff"] >= MIN_GAIN and loc["lo"] > 0), C1b_as_if=bool(spec["lo"] > 0),
                pred_sha256={rel(p): sha(p) for ps in paths.values() for p in ps})


def gate_passed():
    p = os.path.join(PRE, "GATE_B1_PASSED")
    return os.path.exists(p) and json.load(open(p, encoding="utf-8")).get("verdict") == "PASS"


def cv_preds(t, lr, root=None):
    return pooled([cell("cv", "dme", t, lr, f"fold{k}", root) for k in range(5)])


def run(root=None, n_boot=N_BOOT, require_lock=True):
    root = root or OUT
    if require_lock and not os.path.exists(os.path.join(PRE, "LOCKED")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED missing")
    if not gate_passed():
        raise SystemExit("ABORT: the B1 gate did not pass (prereg/GATE_B1_PASSED missing): CV and final are never read")
    summ = os.path.join(RES, "summary.json")
    if os.path.exists(summ):
        raise SystemExit(f"ABORT: {rel(summ)} exists (the run is read once)")
    items = read_items()
    pool_items = [i for i, m in items.items() if m["role"].startswith("fold")]
    labels = read_csv_map(os.path.join(ROOT, "data", "dme", "dme_labels_pool.csv"), "image_id", "dme")
    lrs = lr_selected()
    arms = {tag(m): cv_preds(tag(m), lrs[tag(m)], root) for m in CONFIGS}
    arms.update({tag(m, "eva02"): cv_preds(tag(m, "eva02"), lrs[tag(m, "eva02")], root) for m in ("M0", "FoSA")})
    arms.update({s: cv_preds(s, lrs[s], root) for s in SOTA})
    for t, p in arms.items():
        miss = set(pool_items) - set(p)
        if miss:
            raise SystemExit(f"ABORT: {t} lacks {len(miss)} pool items")
    T = {t: tables(p, labels, items, pool_items) for t, p in arms.items()}
    rf, m0 = "FoSA_dinov3", "M0_dinov3"
    out = dict(rule="J3X-A1 §6", n_boot=n_boot, lr=lrs)
    out["auc"] = {t: {c: {g: S.auc(*T[t][c][g][:2]) for g in ("loc", "pres", "ref")} for c in ("orig", "shift")} for t in T}
    loc = contrast(T[rf], T[m0], n_boot=n_boot)
    spec = specificity(T[rf], T[m0], n_boot=n_boot)
    attr = contrast(T[rf], T["FoSA-perm_dinov3"], n_boot=n_boot)
    out["primary"] = dict(loc_rf_vs_m0=loc, spec_rf_vs_m0=spec, loc_rf_vs_perm=attr, decision=decide_main(loc, spec, attr))
    out["a13_sensitivity_m0_fold4"] = a13_sensitivity(arms, labels, items, pool_items, lrs, T, attr, n_boot)
    out["a13_lr_robustness_1e-5"] = a13_lr_robustness(labels, items, pool_items, n_boot)
    out["ablations"] = {t: dict(loc=contrast(T[t], T[m0], n_boot=n_boot), spec=specificity(T[t], T[m0], n_boot=n_boot))
                        for t in [tag(m) for m in CONFIGS if m != "M0"]}
    out["eva02"] = dict(loc=contrast(T["FoSA_eva02"], T["M0_eva02"], n_boot=n_boot),
                        spec=specificity(T["FoSA_eva02"], T["M0_eva02"], n_boot=n_boot))
    sota = {s: contrast(T[rf], T[s], n_boot=n_boot) for s in SOTA}
    adj = S.holm({s: v["p"] for s, v in sota.items()})
    for s in SOTA:
        sota[s]["p_holm"] = adj[s]
        sota[s]["better"] = bool(adj[s] < 0.05 and sota[s]["diff"] > 0)
        sota[s]["not_worse"] = bool(sota[s]["lo"] > -0.02)
    out["sota"] = sota
    # R0 (no training) on the same pool items, shift condition
    r0 = read_csv_map(os.path.join(ROOT, "outputs_r0", "r0_scores.csv"), "item_id", "r0", float)
    y, s_rf, g, ids = T[rf]["shift"]["loc"]
    out["r0"] = dict(auc_shift=S.auc(y, [r0[i] for i in ids]), rf_minus_r0=S.boot_diff(y, s_rf, [r0[i] for i in ids], g, n_boot=n_boot))

    def decenter_fn(a):
        return (a["shift"]["rf"] - a["orig"]["rf"]) - (a["shift"]["m0"] - a["orig"]["m0"])
    blocks = {c: (T[rf][c]["loc"][0], {"rf": T[rf][c]["loc"][1], "m0": T[m0][c]["loc"][1]}, T[rf][c]["loc"][2]) for c in ("orig", "shift")}
    out["decentering"] = S.boot_contrast(blocks, decenter_fn, n_boot=n_boot)
    out["external"] = external(lrs, root, n_boot, T)
    out["a12_technical_failures"] = a12_record(root)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "cv_pooled.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "item_id", "p0", "p1", "p2"])
        for t, p in arms.items():
            for i in sorted(pool_items):
                w.writerow([t, i] + [repr(float(v)) for v in p[i][3]])
    json.dump(out, open(summ, "w", encoding="utf-8"), indent=1, default=float)
    return out


def dup_groups(ids, pairs):
    """Union-find over within-set duplicate pairs (AUD m2~m2 and, when supplied, exam pairs): {id: group root}."""
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}


def m2_pairs():
    """Flagged (DUPLICATE or REVIEW) Messidor-2 ~ Messidor-2 pairs of the AUD run, plus exam pairs of the official ADCIS
    file when it was supplied in data/external/Messidor2/pairs/ (addendum §2)."""
    out = []
    p = os.path.join(ROOT, "data", "audit", "j3x_dups.csv")
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8") as f:
            out += [(r["query_id"], r["train_id"]) for r in csv.DictReader(f)
                    if r["query_split"] == "m2" and r["train_split"] == "m2" and r["decision"] in ("DUPLICATE", "REVIEW")]
    for fp in glob.glob(os.path.join(ROOT, "data", "external", "Messidor2", "pairs", "*.csv")):
        with open(fp, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        for r in rows[1:]:
            if len(r) >= 2:
                out.append(("M2_" + os.path.splitext(r[0].strip())[0], "M2_" + os.path.splitext(r[1].strip())[0]))
    return out


IDRID_TEST = os.path.join("data", "dme_raw", "idrid", "b. IDRiD_Disease Grading_Testing Labels.csv")


def idrid_test_labels():
    """{DME_IDRiDte_###: dme} from the official IDRiD grading test table, with the J3 mapping (ref_J3 a22_real.py
    labels_from_tables: image column 'Image name' IDRiD_### -> DME_IDRiDte_###, DME column 'Risk of macular edema')."""
    p = os.path.join(ROOT, IDRID_TEST)
    if not os.path.exists(p):
        raise SystemExit(f"ABORT: {IDRID_TEST} missing")
    with open(p, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    norm = {" ".join(h.split()).lower(): h for h in rows[0]}
    img = next(norm[k] for k in norm if "image" in k)
    dme = next(norm[k] for k in norm if "macular" in k)
    return {f"DME_IDRiDte_{str(r[img]).strip().split('_')[-1].zfill(3)}": int(float(r[dme])) for r in rows if str(r[img]).strip()}


def external(lrs, root, n_boot, T):
    res = {}
    excl = set()
    ex = os.path.join(ROOT, "data", "audit", "j3x_exclude_external.csv")
    if not os.path.exists(ex):
        raise SystemExit("ABORT: data/audit/j3x_exclude_external.csv missing (AUD-1..3 must pass first)")
    with open(ex, newline="", encoding="utf-8") as f:
        excl = {r["image_id"] for r in csv.DictReader(f)}
    finals = {t: sorted(glob.glob(os.path.join(root, "final", "dme", t, f"lr{lrs[t]:g}", "seed*", "pred.csv")))
              for t in ["FoSA_dinov3", "M0_dinov3", "S1", "S2", "S3", "S4-z", "C1"]}
    if any(len(v) != 3 for v in finals.values()):
        raise SystemExit(f"ABORT: final cells incomplete {{t: len}}: { {t: len(v) for t, v in finals.items()} }")
    F = {t: mean_seeds(v) for t, v in finals.items()}
    # Messidor-2 (s_ref), gradable and not excluded by AUD-1
    lab, grad = {}, {}
    with open(os.path.join(ROOT, "data", "external", "Messidor2", "labels", "messidor_data.csv"), newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            iid = "M2_" + os.path.splitext(r["id_code"])[0]
            if r["adjudicated_dme"] not in ("", None):
                lab[iid] = int(float(r["adjudicated_dme"]))
                grad[iid] = int(float(r["adjudicated_gradable"] or 0))
    pairs = os.path.join(ROOT, "data", "external", "Messidor2", "pairs")
    unit = "exam" if os.path.isdir(pairs) and os.listdir(pairs) else "image"
    m2 = sorted(i for i, v in F["FoSA_dinov3"].items() if v[0].startswith("M2_") and v[0] in lab and grad[v[0]] == 1 and v[0] not in excl)
    y = np.array([lab[F["FoSA_dinov3"][i][0]] for i in m2])
    grp = dup_groups([F["FoSA_dinov3"][i][0] for i in m2], m2_pairs())   # addendum §2: duplicates (and exams) together
    g = np.array([grp[F["FoSA_dinov3"][i][0]] for i in m2])
    s = {t: np.array([F[t][i][3][2] for i in m2]) for t in F}
    m2res = dict(n=len(m2), positives=int(y.sum()), excluded_aud1=len({i for i in lab if i in excl}), bootstrap_unit=unit,
                 bootstrap_groups=int(len(set(g))),
                 auc={t: S.auc(y, s[t]) for t in F},
                 E1=S.boot_diff(y, s["FoSA_dinov3"], s["M0_dinov3"], g, n_boot=n_boot),
                 rf_vs={t: S.boot_diff(y, s["FoSA_dinov3"], s[t], g, n_boot=n_boot) for t in F if t != "FoSA_dinov3"})
    m2res["E1"]["replicated"] = bool(m2res["E1"]["lo"] > 0)
    r0 = read_csv_map(os.path.join(ROOT, "outputs_r0", "r0_scores.csv"), "item_id", "r0", float)
    if all(i in r0 for i in m2):
        m2res["auc"]["R0"] = S.auc(y, [r0[i] for i in m2])
    # operating point: Youden threshold of FoSA's CV s_ref (originals), applied to Messidor-2
    yr, sr, _, _ = T["FoSA_dinov3"]["orig"]["ref"]
    thr = sorted(set(sr))
    j = [((sr >= t)[yr == 1].mean() + (sr < t)[yr == 0].mean(), t) for t in thr]
    t_best = max(j)[1]
    pos = s["FoSA_dinov3"] >= t_best
    m2res["operating_point"] = dict(threshold=float(t_best), sensitivity=float(pos[y == 1].mean()), specificity=float((~pos[y == 0]).mean()))
    res["messidor2"] = m2res
    # IDRiD test (descriptive, SEEN)
    idl = idrid_test_labels()
    ide = sorted(i for i, v in F["FoSA_dinov3"].items() if v[0] in idl and v[1] < 0)
    n_ide = sum(1 for v in F["FoSA_dinov3"].values() if v[0].startswith("DME_IDRiDte_") and v[1] < 0)
    if not ide or len(ide) != n_ide:
        raise SystemExit(f"ABORT: IDRiD test labels cover {len(ide)} of the {n_ide} predicted IDRiD test photographs")
    yi = np.array([idl[F["FoSA_dinov3"][i][0]] for i in ide])
    res["idrid_test_descriptive"] = {t: dict(n=len(ide), pres=S.auc(yi >= 1, [scores(F[t][i][3])["pres"] for i in ide]),
                                             loc=S.auc((yi[yi >= 1] == 2), [scores(F[t][i][3])["loc"] for i, k in zip(ide, yi >= 1) if k]))
                                     for t in F}
    res["rfmid"] = rfmid(lrs, root, n_boot, excl)
    return res


def rfmid(lrs, root, n_boot, excl):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "j3x.yaml"), encoding="utf-8"))["rfmid"]
    fam = cfg["families"]
    P = {}
    for t in ("FoSA_dinov3", "M0_dinov3"):
        ps = sorted(glob.glob(os.path.join(root, "final", "rfmid", t, f"lr{lrs[t]:g}", "seed*", "pred.csv")))
        if len(ps) != 3:
            raise SystemExit(f"ABORT: RFMiD final cells of {t}: {len(ps)} of 3")
        runs = []
        for p in ps:
            with open(p, newline="", encoding="utf-8") as f:
                runs.append({r["image_id"]: {c: float(r[f"p_{c}"]) for c in cfg["conditions"]} for r in csv.DictReader(f)})
        P[t] = {i: {c: float(np.mean([r[i][c] for r in runs])) for c in cfg["conditions"]} for i in runs[0]}
    lab = {}
    with open(os.path.join(ROOT, "data", "external", "RFMiD", "labels", "all_classes", "c. RFMiD_Testing_Labels.csv"),
              newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            lab[f"RFMiD_te_{int(float(r['ID']))}"] = {c: int(float(r[c])) for c in cfg["conditions"]}
    ids = sorted(i for i in P["FoSA_dinov3"] if i in lab and i not in excl)
    g = np.array(ids)
    per = {}
    for c in cfg["conditions"]:
        y = np.array([lab[i][c] for i in ids])
        if 0 < y.sum() < len(y):
            per[c] = dict(positives=int(y.sum()), auc={t: S.auc(y, [P[t][i][c] for i in ids]) for t in P})
    blocks = {c: (np.array([lab[i][c] for i in ids]), {t: np.array([P[t][i][c] for i in ids]) for t in P}, g)
              for c in fam["macula"] + fam["disc"] + fam["diffuse"] if c in per}

    def fam_gain(names):
        return lambda a: float(np.mean([a[c]["FoSA_dinov3"] - a[c]["M0_dinov3"] for c in names if c in a]))

    def contrast_fn(target):
        return lambda a: fam_gain(fam[target])(a) - fam_gain(fam["diffuse"])(a)

    out = dict(n=len(ids), excluded_aud2=len([i for i in lab if i in excl]), per_condition=per,
               R1_macula=S.boot_contrast({c: blocks[c] for c in fam["macula"] + fam["diffuse"] if c in blocks}, contrast_fn("macula"), n_boot=n_boot),
               R2_disc=S.boot_contrast({c: blocks[c] for c in fam["disc"] + fam["diffuse"] if c in blocks}, contrast_fn("disc"), n_boot=n_boot))
    return out
