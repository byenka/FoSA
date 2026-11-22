import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MODELS = ("FoSA_dinov3", "M0_dinov3", "S1", "S2", "S3", "S4-z", "C1", "S5", "S6")


def h(p):
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


def rows(p, **kw):
    with open(p, newline="", encoding=kw.get("enc", "utf-8")) as f:
        return list(csv.DictReader(f))


def mean_p(root, m):
    acc = {}
    ps = sorted(glob.glob(os.path.join(root, "outputs_a4", "pred", m, "lr*", "seed*", "pred.csv")))
    for p in ps:
        for r in rows(p):
            v = np.array([float(r["p0"]), float(r["p1"]), float(r["p2"])])
            acc.setdefault(r["item_id"], []).append(v / v.sum())
    return {k: np.mean(v, 0) for k, v in acc.items()}, ps


def run(root=ROOT, a3=False):
    res = {}

    def check(name, ok, detail=""):
        r = res.setdefault(name, dict(ok=True, fails=[]))
        if not ok:
            r["ok"] = False
            r["fails"].append(str(detail)[:300])

    excl = {r["image_id"] for r in rows(os.path.join(root, "data", "audit", "j3x_exclude_a4.csv"))}
    items = {r["item_id"]: r for r in rows(os.path.join(root, "data", "external", "j3x_items_a4.csv")) if int(r["rep"]) < 0}
    T = {r["image_id"]: r for r in rows(os.path.join(root, "data", "external", "FGADR", "fgadr_targets.csv"))}
    L = {"OE_" + os.path.splitext(r["Name"].strip())[0]: int(r["DME"]) for r in rows(os.path.join(root, "data", "external", "OEFI", "EYE FUNDUS.csv"), enc="utf-8-sig")
         if str(r["DME"]).strip() in ("0", "1")}
    R0 = {r["item_id"]: float(r["r0"]) for r in rows(os.path.join(root, "outputs_r0", "r0_scores_a4.csv"))}
    fg_pop = sorted(i for i, r in items.items() if r["set"] == "fgadr" and T.get(i, {}).get("lm_valid") == "1" and i not in excl)
    fg_loc = [i for i in fg_pop if int(T[i]["grade"]) >= 1]
    y_fg = np.array([int(T[i]["grade"]) == 2 for i in fg_loc]).astype(int)
    def grad(i):
        pj = os.path.join(root, "data", "provider", "oefi", i, "provider.json")
        q = (json.load(open(pj, encoding="utf-8")).get("quality") or {}) if os.path.exists(pj) else {}
        v = [q.get("q1"), q.get("q2"), q.get("q3")]
        return None not in v and v[2] < max(v[0], v[1])
    oe_pop = sorted(i for i, r in items.items() if r["set"] == "oefi" and i in L and i not in excl and grad(i))
    y_oe = np.array([L[i] for i in oe_pop])
    loc = lambda p: p[2] / max(p[1] + p[2], 1e-12)
    out = {}
    if not a3:
        s = json.load(open(os.path.join(root, "results", "j3x_a4", "summary.json"), encoding="utf-8"))
        for rp, hh in s["pred_sha256"].items():
            check("C1_hashes", os.path.exists(os.path.join(root, rp)) and h(os.path.join(root, rp)) == hh, rp)
        P = {m: mean_p(root, m)[0] for m in MODELS}
        for m in MODELS:
            a = roc_auc_score(y_fg, [loc(P[m][i]) for i in fg_loc])
            check("C3_auc", abs(a - s["fgadr"]["loc"]["auc"][m]) < 1e-9, f"FGADR {m}")
            b = roc_auc_score(y_oe, [P[m][i][2] for i in oe_pop])
            check("C3_auc", abs(b - s["oefi"]["gradable"]["auc"][m]) < 1e-9, f"OEFI {m}")
        d_fg = roc_auc_score(y_fg, [loc(P["FoSA_dinov3"][i]) for i in fg_loc]) - roc_auc_score(y_fg, [loc(P["M0_dinov3"][i]) for i in fg_loc])
        d_oe = roc_auc_score(y_oe, [P["FoSA_dinov3"][i][2] for i in oe_pop]) - roc_auc_score(y_oe, [P["M0_dinov3"][i][2] for i in oe_pop])
        e1, o1 = s["fgadr"]["E_FG1_loc_rf_vs_m0"], s["oefi"]["gradable"]["E_OE1_ref_rf_vs_m0"]
        check("C2_primary", abs(d_fg - e1["diff"]) < 1e-9 and abs(d_oe - o1["diff"]) < 1e-9, f"{d_fg} {d_oe}")
        check("C2_primary", e1["replicated"] == (e1["lo"] > 0) and o1["replicated"] == (o1["lo"] > 0), "replicated flags")
        check("C2_primary", s["fgadr"]["loc"]["n"] == len(fg_loc) and s["oefi"]["gradable"]["n"] == len(oe_pop), "n")
        name = "audit_a4.json"
    else:
        s = json.load(open(os.path.join(root, "results", "j3x_a3", "summary.json"), encoding="utf-8"))
        rf, _ = mean_p(root, "FoSA_dinov3")
        u = lambda x: rankdata(np.asarray(x, float)) / len(x)
        f_all = dict(zip(fg_pop, 0.5 * u([loc(rf[i]) for i in fg_pop]) + 0.5 * u([R0[i] for i in fg_pop])))
        fa = roc_auc_score(y_fg, [f_all[i] for i in fg_loc])
        ra = roc_auc_score(y_fg, [loc(rf[i]) for i in fg_loc])
        za = roc_auc_score(y_fg, [R0[i] for i in fg_loc])
        F = s["fgadr_loc_primary"]
        check("C4_fusion", abs(fa - F["auc"]["fusion"]) < 1e-9 and abs(ra - F["auc"]["rf"]) < 1e-9 and abs(za - F["auc"]["r0"]) < 1e-9, "aucs")
        check("C4_fusion", abs((fa - ra) - F["fusion_minus_rf"]["diff"]) < 1e-9 and abs((fa - za) - F["fusion_minus_r0"]["diff"]) < 1e-9, "diffs")
        check("C4_fusion", F["GO_fusion"] == (F["fusion_minus_rf"]["lo"] > 0 and F["fusion_minus_r0"]["lo"] > 0), "GO")
        name = "audit_a3.json"
    out = dict(verdict="PASS" if all(v["ok"] for v in res.values()) else "FAIL", checks=res)
    os.makedirs(os.path.join(root, "audit"), exist_ok=True)
    json.dump(out, open(os.path.join(root, "audit", name), "w", encoding="utf-8"), indent=1)
    return out


if __name__ == "__main__":
    r = run(a3="--a3" in sys.argv)
    print(r["verdict"], {k: v["ok"] for k, v in r["checks"].items()})
    sys.exit(0 if r["verdict"] == "PASS" else 1)
