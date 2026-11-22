import hashlib
import json
import math
import os
import re
import sys

import yaml

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def h(p):
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


def p_greater(x0, n0, x1, n1):

    K, N = x0 + x1, n0 + n1
    tot = math.comb(N, n0)
    return sum(math.comb(K, k) * math.comb(N - K, n0 - k) for k in range(x0, min(K, n0) + 1)) / tot


def wilson(x, n, z=1.959963984540054):
    p = x / n
    a = p + z * z / (2 * n)
    b = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (a - b) / (1 + z * z / n), (a + b) / (1 + z * z / n)


def run(root=ROOT):
    res, fails = {}, []

    def check(name, ok, detail=""):
        r = res.setdefault(name, dict(ok=True, fails=[]))
        if not ok:
            r["ok"] = False
            r["fails"].append(str(detail)[:300])

    s = json.load(open(os.path.join(root, "results", "j3x_a2", "summary.json"), encoding="utf-8"))
    plan = yaml.safe_load(open(os.path.join(root, "configs", "run_plan_a2.yaml"), encoding="utf-8"))
    thr = float(plan["rule"]["collapse_ratio"])
    near = []
    for c in s["cells"]:
        d = os.path.join(root, plan["out_root"], f"s{c['seed']}", "cv", "dme", f"{c['model']}_{plan['backbone']}", f"lr{c['lr']:g}", f"fold{c['fold']}")
        check("B3_hashes", h(os.path.join(d, "DONE")) == c["done_sha256"], d)
        losses = [float(m.group(1)) for m in re.finditer(r"epoch\s+\d+/\d+ loss (\S+)", open(os.path.join(d, "console.log"), encoding="utf-8", errors="replace").read())]
        r = losses[-1] / losses[0]
        check("B1_ratios", abs(r - c["ratio"]) < 1e-3, f"{d} console {r} vs {c['ratio']}")
        if abs(r - thr) < 2e-3:
            near.append(d)
        else:
            check("B1_ratios", (r > thr) == c["collapse"], f"{d} collapse")
    P = s["primary"]
    m0 = [c for c in s["cells"] if c["group"] == "primary" and c["model"] == "M0"]
    m1 = [c for c in s["cells"] if c["group"] == "primary" and c["model"] == "M1"]
    x0, x1 = sum(c["collapse"] for c in m0), sum(c["collapse"] for c in m1)
    check("B2_stats", (x0, x1, len(m0), len(m1)) == (P["collapses_M0"], P["collapses_M1"], P["n_M0"], P["n_M1"]), "counts")
    p = p_greater(x0, len(m0), x1, len(m1))
    check("B2_stats", abs(p - P["p_fisher"]) < 1e-12, f"fisher {p} vs {P['p_fisher']}")
    p0, p1 = x0 / len(m0), x1 / len(m1)
    l0, u0 = wilson(x0, len(m0))
    l1, u1 = wilson(x1, len(m1))
    lo = (p0 - p1) - math.sqrt((p0 - l0) ** 2 + (u1 - p1) ** 2)
    hi = (p0 - p1) + math.sqrt((u0 - p0) ** 2 + (p1 - l1) ** 2)
    check("B2_stats", abs(lo - P["newcombe_lo"]) < 1e-12 and abs(hi - P["newcombe_hi"]) < 1e-12, "newcombe")
    go = p < plan["rule"]["alpha"] and (p0 - p1) >= plan["rule"]["min_diff"]
    check("B3_decision", go == P["GO"], f"GO {go} vs {P['GO']}")
    out = dict(verdict="PASS" if all(v["ok"] for v in res.values()) else "FAIL", checks=res, near_threshold_cells=near)
    json.dump(out, open(os.path.join(root, "audit", "audit_a2.json"), "w", encoding="utf-8"), indent=1)
    return out


if __name__ == "__main__":
    r = run()
    print(r["verdict"], {k: v["ok"] for k, v in r["checks"].items()})
    sys.exit(0 if r["verdict"] == "PASS" else 1)
