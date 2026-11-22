import argparse
import csv
import json
import math
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
N, TOL_PX = 20, 2.0


def ids():
    with open(os.path.join(ROOT, "data", "dme", "j3x_items.csv"), newline="", encoding="utf-8") as f:
        orig = sorted(r["image_id"] for r in csv.DictReader(f) if int(r["rep"]) < 0)
    return orig[:: len(orig) // N][:N]


def make_list(_):
    out = os.path.join(ROOT, "data", "provider_lists", "dmecheck.csv")
    vout = os.path.join(ROOT, "data", "provider_lists", "vascx", "dmecheck_part00.csv")
    os.makedirs(os.path.dirname(vout), exist_ok=True)
    sel = ids()
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "image_path"])
        w.writerows((i, f"data/DME_1024/{i}.png") for i in sel)
    with open(vout, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "path"])
        w.writerows((i, os.path.join(ROOT, "data", "DME_1024", f"{i}.png")) for i in sel)
    print(f"{len(sel)} ids -> {os.path.relpath(out, ROOT)}")


def compare(_):
    rows, worst = [], 0.0
    for i in ids():
        a = os.path.join(ROOT, "data", "provider", "dme_a22", i, "landmarks.json")
        b = os.path.join(ROOT, "data", "provider", "dmecheck", i, "landmarks.json")
        if not os.path.exists(b):
            rows.append(dict(id=i, status="missing"))
            worst = math.inf
            continue
        A, B = json.load(open(a, encoding="utf-8")), json.load(open(b, encoding="utf-8"))
        d = {k: math.dist(A[k], B[k]) for k in ("fovea_xy", "od_xy")}
        worst = max(worst, *d.values())
        rows.append(dict(id=i, status="ok", d_fovea_px=d["fovea_xy"], d_od_px=d["od_xy"]))
    rep = dict(n=len(rows), tol_px=TOL_PX, worst_px=worst, verdict="PASS" if worst <= TOL_PX else "FAIL", rows=rows)
    os.makedirs(os.path.join(ROOT, "outputs_prep"), exist_ok=True)
    json.dump(rep, open(os.path.join(ROOT, "outputs_prep", "vascx_consistency.json"), "w", encoding="utf-8"), indent=1)
    print(f"VascX consistency: worst {worst:.3f} px over {len(rows)} images -> {rep['verdict']}")
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("list", "compare"))
    a = ap.parse_args()
    sys.exit({"list": make_list, "compare": compare}[a.cmd](a) or 0)
