import csv
import json
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit_j3x as AJ

ROOT = AJ.ROOT


def rebuild_affected(root):

    e1, e2 = set(), set()
    with open(os.path.join(root, "data", "audit", "j3x_dups_pool.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["class"] == "CROSS_FOLD" and r["decision"] in ("DUPLICATE", "REVIEW"):
                e1 |= {r["a"], r["b"]}
    with open(os.path.join(root, "data", "audit", "j3x_dups_pool_candidates.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["class"] == "CROSS_FOLD":
                e2 |= {r["a"], r["b"]}
    return e1, e1 | e2


def run(root=ROOT, n_boot=2000):
    A = AJ.Audit(root, n_boot=n_boot)
    leak = json.load(open(os.path.join(root, "results", "j3x_leak", "summary.json"), encoding="utf-8"))
    a1 = json.load(open(os.path.join(root, "results", "j3x", "summary.json"), encoding="utf-8"))
    lrs = yaml.safe_load(open(os.path.join(root, "configs", "lr_selected.yaml"), encoding="utf-8"))
    items = A.items()
    with open(os.path.join(root, "data", "dme", "dme_labels_pool.csv"), newline="", encoding="utf-8") as f:
        labels = {r["image_id"]: int(r["dme"]) for r in csv.DictReader(f)}
    excl, excl2 = rebuild_affected(root)
    pool = [i for i, r in items.items() if r["role"].startswith("fold")]
    photos = {items[i]["image_id"] for i in pool}
    A.check("L1_affected", sorted(photos & excl) == leak["affected_E1"] and sorted(photos & excl2) == leak["affected_E2"], "affected sets")
    rf, m0, pm = "FoSA_dinov3", "M0_dinov3", "FoSA-perm_dinov3"
    C = {t: A.cv(t, lrs[t]) for t in (rf, m0, pm, "S1", "S2", "S3", "S4-g", "S4-z", "C1")}

    def primary(ids):
        y, a, g = A.table(C[rf], labels, items, ids, "shift", "loc")
        _, b, _ = A.table(C[m0], labels, items, ids, "shift", "loc")
        _, c, _ = A.table(C[pm], labels, items, ids, "shift", "loc")
        yp, ap, gp = A.table(C[rf], labels, items, ids, "shift", "pres")
        _, bp, _ = A.table(C[m0], labels, items, ids, "shift", "pres")
        p1 = A.auc(y, a) - A.auc(y, b)
        at = A.auc(y, a) - A.auc(y, c)
        sp = (A.lg(A.auc(y, a)) - A.lg(A.auc(y, b))) - (A.lg(A.auc(yp, ap)) - A.lg(A.auc(yp, bp)))
        d = lambda sa, sb: (lambda r: None if y[r].min() == y[r].max() else A.auc(y[r], sa[r]) - A.auc(y[r], sb[r]))
        lo1, hi1, _ = A.boot(g, d(a, b))
        loa, hia, _ = A.boot(g, d(a, c))
        sota = {s: A.auc(y, a) - A.auc(y, A.table(C[s], labels, items, ids, "shift", "loc")[1]) for s in ("S1", "S2", "S3", "S4-g", "S4-z", "C1")}
        return dict(p1=p1, a=at, spec=sp, p1_ci=(lo1, hi1), a_ci=(loa, hia), sota=sota)

    o = primary(pool)
    for key, val in (("loc_rf_vs_m0", o["p1"]), ("loc_rf_vs_perm", o["a"]), ("spec_rf_vs_m0", o["spec"])):
        A.check("L2_original", abs(val - a1["primary"][key]["diff"]) < 1e-9 and abs(val - leak["original"]["primary"][key]["diff"]) < 1e-9,
                f"{key} {val} A1 {a1['primary'][key]['diff']}")
    kept = [i for i in pool if items[i]["image_id"] not in excl]
    e = primary(kept)
    E = leak["excluded"]["primary"]
    A.check("L3_excluded", abs(e["p1"] - E["loc_rf_vs_m0"]["diff"]) < 1e-9 and abs(e["a"] - E["loc_rf_vs_perm"]["diff"]) < 1e-9
            and abs(e["spec"] - E["spec_rf_vs_m0"]["diff"]) < 1e-9, "points")
    A.check("L3_excluded", abs(e["p1_ci"][0] - E["loc_rf_vs_m0"]["lo"]) < 1e-6 and abs(e["p1_ci"][1] - E["loc_rf_vs_m0"]["hi"]) < 1e-6
            and abs(e["a_ci"][0] - E["loc_rf_vs_perm"]["lo"]) < 1e-6, "CIs")
    go = E["loc_rf_vs_m0"]["diff"] >= 0.02 and E["loc_rf_vs_m0"]["lo"] > 0 and E["spec_rf_vs_m0"]["lo"] > 0 and E["loc_rf_vs_perm"]["lo"] > 0
    A.check("L3_excluded", go == E["decision"]["GO"] == leak["robust"]["primary"], "decision")
    for s, v in e["sota"].items():
        A.check("L4_sota_premise", abs(v - leak["excluded"]["sota"][s]["diff"]) < 1e-9, s)
    e2 = primary([i for i in pool if items[i]["image_id"] not in excl2])
    E2 = leak["excluded_loose"]["primary"]
    A.check("L3_excluded", abs(e2["p1"] - E2["loc_rf_vs_m0"]["diff"]) < 1e-9 and abs(e2["a"] - E2["loc_rf_vs_perm"]["diff"]) < 1e-9
            and abs(e2["spec"] - E2["spec_rf_vs_m0"]["diff"]) < 1e-9, "loose points")
    pr = {}
    for m, t in (("M0", m0), ("FoSA", rf)):
        d = {}
        for k in (0, 1):
            d.update(A.raw(A.p("outputs", "cv", "dme", t, f"lr{lrs[t]:g}", f"fold{k}", "pred.csv")))
        ids = [i for i in d if items[i]["image_id"] not in excl]
        y, s, _ = A.table(d, labels, items, ids, "shift", "loc")
        pr[m] = A.auc(y, s)
    A.check("L4_sota_premise", abs((pr["FoSA"] - pr["M0"]) - leak["premise_delta"]["excluded"]) < 1e-9, "premise")
    out = dict(verdict="PASS" if all(v["ok"] for v in A.res.values()) else "FAIL", checks=A.res)
    json.dump(out, open(os.path.join(root, "audit", "audit_leak.json"), "w", encoding="utf-8"), indent=1)
    return out


if __name__ == "__main__":
    r = run()
    print(r["verdict"], {k: v["ok"] for k, v in r["checks"].items()})
    sys.exit(0 if r["verdict"] == "PASS" else 1)
