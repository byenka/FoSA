import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CONFIGS = ("M0", "M0-z", "M1", "M12", "M12-z", "M12-r", "M12-l", "FoSA", "FoSA-tmpl", "FoSA-perm")
SOTA = ("S1", "S2", "S3", "S4-g", "S4-z", "C1")


def h(p):
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


class Audit:
    def __init__(self, root=ROOT, n_boot=2000):
        self.root, self.n_boot = root, n_boot
        self.res = {}

    def p(self, *a):
        return os.path.join(self.root, *a)

    def check(self, name, ok, detail=""):
        cur = self.res.setdefault(name, dict(ok=True, fails=[]))
        if not ok:
            cur["ok"] = False
            cur["fails"].append(str(detail)[:300])


    def items(self):
        with open(self.p("data", "dme", "j3x_items.csv"), newline="", encoding="utf-8") as f:
            return {r["item_id"]: r for r in csv.DictReader(f)}

    def raw(self, path):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        out = {}
        for r in rows:
            v = np.array([float(r["p0"]), float(r["p1"]), float(r["p2"])])
            out[r["item_id"]] = (r, v / v.sum())
        return out

    def cv(self, t, lr):
        d = {}
        for k in range(5):
            d.update(self.raw(self.p("outputs", "cv", "dme", t, f"lr{lr:g}", f"fold{k}", "pred.csv")))
        return d


    @staticmethod
    def auc(y, s):
        return float(roc_auc_score(np.asarray(y).astype(int), np.asarray(s, float)))

    @staticmethod
    def lg(a):
        a = min(max(a, 1e-6), 1 - 1e-6)
        return float(np.log(a / (1 - a)))

    def boot(self, groups, stat):

        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [np.where(inv == k)[0] for k in range(len(uniq))]
        rng = np.random.default_rng(0)
        vals = []
        for _ in range(self.n_boot):
            pick = rng.integers(0, len(uniq), len(uniq))
            v = stat(np.concatenate([members[k] for k in pick]))
            if v is not None:
                vals.append(v)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        p = min(1.0, 2 * min(np.mean(np.array(vals) <= 0), np.mean(np.array(vals) >= 0)))
        return float(lo), float(hi), float(p)

    def table(self, preds, labels, items, ids, cond, target):
        keep = [i for i in sorted(ids) if items[i]["cond"] == cond and items[i]["image_id"] in labels]
        lab = np.array([labels[items[i]["image_id"]] for i in keep])
        P = np.array([preds[i][1] for i in keep])
        g = np.array([items[i]["group"] for i in keep])
        if target == "loc":
            m = lab >= 1
            return (lab[m] == 2).astype(int), (P[:, 2] / (P[:, 1] + P[:, 2]))[m], g[m]
        if target == "pres":
            return (lab >= 1).astype(int), P[:, 1] + P[:, 2], g
        return (lab == 2).astype(int), P[:, 2], g

    def auc_within(self, y, s, strata):

        y, s, st = np.asarray(y).astype(int), np.asarray(s, float), np.asarray(strata)
        num = den = 0.0
        for k in sorted(set(st.tolist())):
            m = st == k
            npos, nneg = int(y[m].sum()), int((1 - y[m]).sum())
            if npos and nneg:
                num += self.auc(y[m], s[m]) * npos * nneg
                den += npos * nneg
        return num / den

    def gate_recompute(self, g, items, pool, labels, lrs):


        tg = lambda m: f"{m}_dinov3"
        prem = {}
        for m in ("M0", "FoSA"):
            d = {}
            for k in (0, 1):
                d.update(self.raw(self.p("outputs", "cv", "dme", tg(m), f"lr{lrs[tg(m)]:g}", f"fold{k}", "pred.csv")))
            y, s, _ = self.table(d, labels, items, list(d), "shift", "loc")
            prem[m] = self.auc(y, s)
        dp = prem["FoSA"] - prem["M0"]
        self.check("A2_gate", abs(dp - g["premise"]["delta_auc_loc_shift"]) < 1e-9, f"premise {dp}")
        self.check("A2_gate", dp > -0.02, f"premise futility {dp}")
        devs = {"M0": [], "FoSA": []}
        for r in range(8):
            for m in ("M0", "FoSA"):
                cdir = self.p("outputs", "null", "dme", tg(m), f"lr{lrs[tg(m)]:g}", f"rep{r}")
                with open(os.path.join(cdir, "labels_perm.csv"), newline="", encoding="utf-8") as f:
                    lp = {x["image_id"]: int(x["dme"]) for x in csv.DictReader(f)}
                d = self.raw(os.path.join(cdir, "pred.csv"))
                keep = [i for i in sorted(d) if items[i]["cond"] == "shift" and lp.get(items[i]["image_id"], 0) >= 1]
                y = [int(lp[items[i]["image_id"]] == 2) for i in keep]
                s = [d[i][1][2] / (d[i][1][1] + d[i][1][2]) for i in keep]
                src = [items[i]["source"] for i in keep]
                dev = abs(self.auc_within(y, s, src) - 0.5)
                rec = g["null"]["reps"][r]
                self.check("A2_gate", abs(dev - rec["dev"][m]) < 1e-9, f"null rep{r} {m} within {dev} vs {rec['dev'][m]}")
                self.check("A2_gate", abs(abs(self.auc(y, s) - 0.5) - rec["dev_pooled_A1"][m]) < 1e-9, f"null rep{r} {m} pooled")
                devs[m].append(dev)
        for m, v in devs.items():
            self.check("A2_gate", float(np.median(v)) < 0.1, f"null median within-source deviation {m} {np.median(v)}")


    def run(self):
        summ = json.load(open(self.p("results", "j3x", "summary.json"), encoding="utf-8"))
        lrs = yaml.safe_load(open(self.p("configs", "lr_selected.yaml"), encoding="utf-8"))
        items = self.items()
        pool = [i for i, r in items.items() if r["role"].startswith("fold")]
        with open(self.p("data", "dme", "dme_labels_pool.csv"), newline="", encoding="utf-8") as f:
            labels = {r["image_id"]: int(r["dme"]) for r in csv.DictReader(f)}
        tags = [f"{m}_dinov3" for m in CONFIGS] + ["M0_eva02", "FoSA_eva02"] + list(SOTA)

        files = [self.p("outputs", "cv", "dme", t, f"lr{lrs[t]:g}", f"fold{k}", "pred.csv") for t in tags for k in range(5)]
        files += glob.glob(self.p("outputs", "final", "*", "*", "*", "seed*", "pred.csv"))
        for f in files:
            done = os.path.join(os.path.dirname(f), "DONE")
            ok = os.path.exists(f) and os.path.exists(done) and json.load(open(done, encoding="utf-8")).get("pred_sha256") == h(f)
            self.check("A1_copyback", ok, f)
        for f in glob.glob(self.p("outputs", "final", "*", "*", "*", "seed*", "pred.csv")):
            with open(f, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    ys = [v for k, v in r.items() if k == "y" or k.startswith("y_")]
                    self.check("A1_copyback", all(float(v) == -1 for v in ys), f"label on the server: {f}")
                    break

        g = json.load(open(self.p("prereg", "GATE_B1_PASSED"), encoding="utf-8"))
        self.check("A2_gate", g.get("verdict") == "PASS", g.get("verdict"))
        for rp, hh in g.get("pred_sha256", {}).items():
            self.check("A2_gate", os.path.exists(self.p(rp)) and h(self.p(rp)) == hh, rp)
        self.gate_recompute(g, items, pool, labels, lrs)

        C = {t: self.cv(t, lrs[t]) for t in tags}
        for t in tags:
            for c in ("orig", "shift"):
                for tg in ("loc", "pres", "ref"):
                    y, s, _ = self.table(C[t], labels, items, pool, c, tg)
                    self.check("A3_auc", abs(self.auc(y, s) - summ["auc"][t][c][tg]) < 1e-9, f"{t} {c} {tg}")

        rf, m0, pm = "FoSA_dinov3", "M0_dinov3", "FoSA-perm_dinov3"
        y, a, g_ = self.table(C[rf], labels, items, pool, "shift", "loc")
        _, b, _ = self.table(C[m0], labels, items, pool, "shift", "loc")
        _, c_, _ = self.table(C[pm], labels, items, pool, "shift", "loc")

        def d_stat(sa, sb):
            return lambda r: None if y[r].min() == y[r].max() else self.auc(y[r], sa[r]) - self.auc(y[r], sb[r])
        P = summ["primary"]
        for key, sb in (("loc_rf_vs_m0", b), ("loc_rf_vs_perm", c_)):
            d0 = self.auc(y, a) - self.auc(y, sb)
            lo, hi, _ = self.boot(g_, d_stat(a, sb))
            self.check("A4_primary", abs(d0 - P[key]["diff"]) < 1e-9 and abs(lo - P[key]["lo"]) < 1e-6 and abs(hi - P[key]["hi"]) < 1e-6, key)
        yp, ap, gp = self.table(C[rf], labels, items, pool, "shift", "pres")
        _, bp, _ = self.table(C[m0], labels, items, pool, "shift", "pres")
        spec0 = (self.lg(self.auc(y, a)) - self.lg(self.auc(y, b))) - (self.lg(self.auc(yp, ap)) - self.lg(self.auc(yp, bp)))
        self.check("A4_primary", abs(spec0 - P["spec_rf_vs_m0"]["diff"]) < 1e-9, "specificity point")
        dec = P["decision"]
        p1 = P["loc_rf_vs_m0"]["diff"] >= 0.02 and P["loc_rf_vs_m0"]["lo"] > 0
        c1 = P["spec_rf_vs_m0"]["lo"] > 0
        at = P["loc_rf_vs_perm"]["lo"] > 0
        self.check("A4_primary", dec == dict(dec, P1=p1, C1b=c1, A=at, GO=p1 and c1 and at), dec)

        sv = summ.get("a13_sensitivity_m0_fold4", {})
        sp = self.p("outputs_sens", "cv", "dme", m0, f"lr{lrs[m0]:g}", "fold4", "pred.csv")
        self.check("A4b_sensitivity", (sv.get("status") == "ok") == os.path.exists(sp), f"status {sv.get('status')}")
        if sv.get("status") == "ok":
            alt = dict(C[m0])
            alt.update(self.raw(sp))
            _, bs, _ = self.table(alt, labels, items, pool, "shift", "loc")
            _, bsp, _ = self.table(alt, labels, items, pool, "shift", "pres")
            self.check("A4b_sensitivity", abs(self.auc(y, bs) - sv["auc_m0_loc_shift"]) < 1e-9, "sens M0 AUC")
            self.check("A4b_sensitivity", abs((self.auc(y, a) - self.auc(y, bs)) - sv["loc_rf_vs_m0"]["diff"]) < 1e-9, "sens loc diff")
            s1 = (self.lg(self.auc(y, a)) - self.lg(self.auc(y, bs))) - (self.lg(self.auc(yp, ap)) - self.lg(self.auc(yp, bsp)))
            self.check("A4b_sensitivity", abs(s1 - sv["spec_rf_vs_m0"]["diff"]) < 1e-9, "sens spec")
        lr13 = summ.get("a13_lr_robustness_1e-5", {})
        if lr13.get("status") == "ok":
            Ls = {}
            for t in (rf, m0):
                d = {}
                for k in range(5):
                    d.update(self.raw(self.p("outputs_sens", "cv", "dme", t, "lr1e-05", f"fold{k}", "pred.csv")))
                Ls[t] = d
            yl, al, _ = self.table(Ls[rf], labels, items, pool, "shift", "loc")
            _, bl, _ = self.table(Ls[m0], labels, items, pool, "shift", "loc")
            self.check("A4b_sensitivity", abs((self.auc(yl, al) - self.auc(yl, bl)) - lr13["loc_rf_vs_m0"]["diff"]) < 1e-9, "lr 1e-5 loc diff")

        ps = {}
        for s in SOTA:
            _, sb, _ = self.table(C[s], labels, items, pool, "shift", "loc")
            d0 = self.auc(y, a) - self.auc(y, sb)
            lo, hi, p = self.boot(g_, d_stat(a, sb))
            v = summ["sota"][s]
            ps[s] = p
            self.check("A5_sota", abs(d0 - v["diff"]) < 1e-9 and abs(lo - v["lo"]) < 1e-6 and abs(p - v["p"]) < 1e-9, s)
        order = sorted(ps, key=ps.get)
        run_max = 0.0
        for i, s in enumerate(order):
            run_max = max(run_max, min(1.0, (len(order) - i) * ps[s]))
            self.check("A5_sota", abs(run_max - summ["sota"][s]["p_holm"]) < 1e-9, f"holm {s}")

        ex = set()
        with open(self.p("data", "audit", "j3x_exclude_external.csv"), newline="", encoding="utf-8") as f:
            ex = {r["image_id"] for r in csv.DictReader(f)}
        lab2, grad = {}, {}
        with open(self.p("data", "external", "Messidor2", "labels", "messidor_data.csv"), newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                k = "M2_" + os.path.splitext(r["id_code"])[0]
                if r["adjudicated_dme"]:
                    lab2[k], grad[k] = int(float(r["adjudicated_dme"])), int(float(r["adjudicated_gradable"] or 0))
        F = {}
        for t in ("FoSA_dinov3", "M0_dinov3"):
            runs = [self.raw(f) for f in sorted(glob.glob(self.p("outputs", "final", "dme", t, f"lr{lrs[t]:g}", "seed*", "pred.csv")))]
            F[t] = {k: np.mean([r[k][1] for r in runs], 0) for k in runs[0]}
        ids = sorted(k for k in F[rf] if k.startswith("M2_") and k in lab2 and grad[k] == 1 and k not in ex)
        ym = np.array([lab2[k] for k in ids])
        e1 = self.auc(ym, [F[rf][k][2] for k in ids]) - self.auc(ym, [F[m0][k][2] for k in ids])
        m2 = summ["external"]["messidor2"]
        self.check("A6_messidor2", m2["n"] == len(ids) and abs(e1 - m2["E1"]["diff"]) < 1e-9, (m2["n"], len(ids), e1, m2["E1"]["diff"]))

        cfg = yaml.safe_load(open(self.p("configs", "j3x.yaml"), encoding="utf-8"))["rfmid"]
        R = {}
        for t in ("FoSA_dinov3", "M0_dinov3"):
            runs = []
            for f in sorted(glob.glob(self.p("outputs", "final", "rfmid", t, f"lr{lrs[t]:g}", "seed*", "pred.csv"))):
                with open(f, newline="", encoding="utf-8") as fh:
                    runs.append({r["image_id"]: r for r in csv.DictReader(fh)})
            R[t] = {k: {c: np.mean([float(r[k][f"p_{c}"]) for r in runs]) for c in cfg["conditions"]} for k in runs[0]}
        with open(self.p("data", "external", "RFMiD", "labels", "all_classes", "c. RFMiD_Testing_Labels.csv"), newline="", encoding="utf-8-sig") as f:
            L = {f"RFMiD_te_{int(float(r['ID']))}": r for r in csv.DictReader(f)}
        rid = sorted(k for k in R[rf] if k in L and k not in ex)

        def gain(c):
            yy = np.array([int(float(L[k][c])) for k in rid])
            if yy.min() == yy.max():
                return None
            return self.auc(yy, [R[rf][k][c] for k in rid]) - self.auc(yy, [R[m0][k][c] for k in rid])
        fam = cfg["families"]

        def famg(n):
            v = [gain(c) for c in fam[n]]
            return float(np.mean([x for x in v if x is not None]))
        rr = summ["external"]["rfmid"]
        self.check("A7_rfmid", rr["n"] == len(rid), (rr["n"], len(rid)))
        self.check("A7_rfmid", abs((famg("macula") - famg("diffuse")) - rr["R1_macula"]["diff"]) < 1e-9, "R1")
        self.check("A7_rfmid", abs((famg("disc") - famg("diffuse")) - rr["R2_disc"]["diff"]) < 1e-9, "R2")
        verdict = all(v["ok"] for v in self.res.values())
        out = dict(verdict="PASS" if verdict else "FAIL", checks=self.res)
        json.dump(out, open(self.p("audit", "audit_j3x.json"), "w", encoding="utf-8"), indent=1)
        return out


if __name__ == "__main__":
    r = Audit().run()
    print(json.dumps({k: v["ok"] for k, v in r["checks"].items()} | dict(verdict=r["verdict"]), indent=1))
    sys.exit(0 if r["verdict"] == "PASS" else 1)
