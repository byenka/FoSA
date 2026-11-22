import argparse
import csv
import glob
import hashlib
import json
import os
import sys

import networkx as nx
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

MODELS = ["FoSA_dinov3", "M0_dinov3", "S1", "S2", "S3", "S4-z", "C1", "S6", "S5"]
SOTA6 = ["S1", "S2", "S3", "S4-z", "C1", "S6"]
TOL = 1e-9


def mean3(root, m):
    ps = sorted(glob.glob(os.path.join(root, "outputs_a6", "pred", m, "*", "seed*", "pred.csv")))
    assert len(ps) == 3, (m, ps)
    acc = {}
    for p in ps:
        for r in csv.DictReader(open(p, encoding="utf-8")):
            v = np.array([float(r["p0"]), float(r["p1"]), float(r["p2"])])
            acc.setdefault(r["item_id"], []).append(v / v.sum())
    return {k: np.mean(v, 0) for k, v in acc.items()}, ps


def score(p, kind):
    return {"ref": p[2], "pres": p[1] + p[2], "loc": p[2] / max(p[1] + p[2], 1e-12)}[kind]


def run(root):
    S = json.load(open(os.path.join(root, "results", "j3x_a6", "summary.json"), encoding="utf-8"))
    items = [r for r in csv.DictReader(open(os.path.join(root, "data", "external", "j3x_items_a6.csv"), encoding="utf-8"))
             if int(r["rep"]) < 0 and r["set"] == "sustech"]
    T = {r["image_id"]: r for r in csv.DictReader(open(os.path.join(root, "data", "external", "SusTech", "sustech_targets.csv"), encoding="utf-8"))}
    ex = {r["image_id"] for r in csv.DictReader(open(os.path.join(root, "data", "audit", "j3x_exclude_a6.csv"), encoding="utf-8"))}
    R0 = {r["item_id"]: float(r["r0"]) for r in csv.DictReader(open(os.path.join(root, "outputs_r0", "r0_scores_a6.csv"), encoding="utf-8"))}
    pop = sorted(r["item_id"] for r in items if T.get(r["image_id"], {}).get("lm_valid") == "1" and r["image_id"] not in ex)
    img = {r["item_id"]: r["image_id"] for r in items}
    P, hashes = {}, {}
    for m in MODELS:
        P[m], ps = mean3(root, m)
        for p in ps:
            hashes[os.path.relpath(p, root).replace("\\", "/")] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    G = nx.Graph()
    G.add_nodes_from(pop)
    dp = os.path.join(root, "data", "audit", "j3x_dups_a6.csv")
    if os.path.exists(dp):
        for r in csv.DictReader(open(dp, encoding="utf-8")):
            if r["query_split"] == "su" == r["train_split"] and r["decision"] in ("DUPLICATE", "REVIEW") and r["query_id"] in G and r["train_id"] in G:
                G.add_edge(r["query_id"], r["train_id"])
    comp = {n: k for k, c in enumerate(nx.connected_components(G)) for n in c}
    checks = {}

    def block(target, key):
        kind = {"ref": "ref", "loc": "loc"}[target]
        g = np.array([int(T[img[i]]["grade"]) for i in pop])
        keep = g >= 1 if target == "loc" else np.ones(len(pop), bool)
        ids = [i for i, k in zip(pop, keep) if k]
        y = (g[keep] == 2).astype(int)
        s = {m: np.array([score(P[m][i], kind) for i in ids]) for m in MODELS}
        rf_all = np.array([score(P["FoSA_dinov3"][i], kind) for i in pop])
        h = (0.5 * rankdata(rf_all) / len(pop) + 0.5 * rankdata([R0[i] for i in pop]) / len(pop))[keep]
        r0 = np.array([R0[i] for i in ids])
        auc = {m: roc_auc_score(y, s[m]) for m in MODELS}
        auc.update(R0=roc_auc_score(y, r0), hybrid=roc_auc_score(y, h))
        B = S[key]
        ok = len(ids) == B["n"] and int(y.sum()) == B["positives"] and all(abs(auc[k] - B["auc"][k]) < TOL for k in auc)
        ok &= len({comp[i] for i in ids}) == B["bootstrap_groups"]
        ok &= abs((auc["FoSA_dinov3"] - auc["M0_dinov3"]) - B["F1_rf_minus_m0"]["diff"]) < TOL
        ok &= all(abs((auc["FoSA_dinov3"] - auc[t]) - B["F2_rf_minus_sota"][t]["diff"]) < TOL for t in SOTA6)
        ok &= all(abs((auc["hybrid"] - auc[t]) - B["F4_hybrid_minus_sota"][t]["diff"]) < TOL for t in SOTA6)
        ok &= abs((auc["hybrid"] - auc["FoSA_dinov3"]) - B["F3_hybrid"]["hybrid_minus_rf"]["diff"]) < TOL
        ok &= abs((auc["hybrid"] - auc["R0"]) - B["F3_hybrid"]["hybrid_minus_r0"]["diff"]) < TOL
        ok &= "S5" not in B["F2_rf_minus_sota"] and "S5" not in B["F4_hybrid_minus_sota"]
        return bool(ok), auc

    checks["T_ref_numbers"], _ = block("ref", "primary_T_ref")
    checks["T_loc_numbers"], _ = block("loc", "secondary_T_loc")
    pr = S["primary_T_ref"]
    d = S["decision"]
    checks["claims_follow_numbers"] = bool(
        d["F1"] == (pr["F1_rf_minus_m0"]["lo"] > 0)
        and d["F3"] == (pr["F3_hybrid"]["hybrid_minus_rf"]["lo"] > 0 and pr["F3_hybrid"]["hybrid_minus_r0"]["lo"] > 0)
        and all(d["F2"][t] == (pr["F2_rf_minus_sota"][t]["p_holm"] < 0.05 and pr["F2_rf_minus_sota"][t]["diff"] > 0) for t in SOTA6)
        and all(d["F4"][t] == (pr["F4_hybrid_minus_sota"][t]["p_holm"] < 0.05 and pr["F4_hybrid_minus_sota"][t]["diff"] > 0) for t in SOTA6))
    checks["population"] = len(pop) == S["population"]
    checks["pred_hashes"] = hashes == S["pred_sha256"]
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
    a = ap.parse_args(argv)
    c = run(a.root)
    verdict = "PASS" if all(c.values()) else "FAIL"
    json.dump(dict(verdict=verdict, checks=c), open(os.path.join(a.root, "audit", "audit_a6.json"), "w"), indent=1)
    print(verdict, c)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
