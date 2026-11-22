from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
COLS = ["item_id", "image_id", "rep", "cond", "image_rel", "mask_rel", "role", "fold", "group", "source", "set", "lm_ok",
        "lm_src", "fovea_x", "fovea_y", "od_x", "od_y"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def compute_s0(rows) -> dict:
    vals = []
    for r in rows:
        if int(r["rep"]) < 0 and r["role"].startswith("fold") and int(r["lm_ok"]) == 1:
            d = math.hypot(float(r["od_x"]) - float(r["fovea_x"]), float(r["od_y"]) - float(r["fovea_y"]))
            vals.append(512.0 / d)
    return dict(s0=statistics.median(vals), n=len(vals), q25=statistics.quantiles(vals, n=4)[0],
                q75=statistics.quantiles(vals, n=4)[2], rule="median over pool originals (lm_ok=1) of 512 / d_OF(1024 px)")


def dme(a):
    src = os.path.join(ROOT, "data", "dme", "a22f_items.csv")
    out = os.path.join(ROOT, "data", "dme", "j3x_items.csv")
    with open(src, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["set"] = "dme"
    if os.path.exists(out) and not a.force:
        raise SystemExit(f"ABORT: {out} exists (use --force only before any lock)")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    s0 = compute_s0(rows) | dict(source=os.path.relpath(src, ROOT).replace("\\", "/"), source_sha256=sha(src))
    os.makedirs(os.path.join(ROOT, "configs"), exist_ok=True)
    with open(os.path.join(ROOT, "configs", "s0.json"), "w", encoding="utf-8") as f:
        json.dump(s0, f, indent=1)
    print(json.dumps(dict(items=len(rows), out=os.path.relpath(out, ROOT), sha256=sha(out), s0=s0["s0"], n_s0=s0["n"])))


A4_SETS = {"fgadr": ("data/FGADR_1024", "data/provider/fgadr", "FGADR", 1842),
           "oefi": ("data/OEFI_1024", "data/provider/oefi", "OEFI", 1548)}
A6_SETS = {"sustech": ("data/SUSTECH_1024", "data/provider/sustech", "SUSTech-SYSU", 1219)}


def external(a, sets=None, out_name="j3x_items_external.csv"):


    sets = sets or {"messidor2": ("data/M2_1024", "data/provider/m2", "Messidor-2", 1744),
                    "rfmid": ("data/RFMiD_1024", "data/provider/rfmid", "RFMiD", 3200)}
    rows, report = [], {}
    for name, (img_dir, prov, source, n_expected) in sets.items():
        rep_path = os.path.join(ROOT, "outputs_prep", f"{name}_process.json")
        pdir = os.path.join(ROOT, prov)
        if not (os.path.exists(rep_path) and os.path.isdir(pdir)):
            raise SystemExit(f"ABORT: {rel(rep_path)} or {prov} missing (server session A, run_server.md §4)")
        ids = sorted(r["image"] for r in json.load(open(rep_path, encoding="utf-8"))["outputs"])
        if len(ids) != n_expected:
            raise SystemExit(f"ABORT: {name}: {len(ids)} processed images, expected {n_expected}")
        failed = 0
        for iid in ids:
            lj = os.path.join(pdir, iid, "landmarks.json")
            L = json.load(open(lj, encoding="utf-8")) if os.path.exists(lj) else {}
            fov, od = L.get("fovea_xy"), L.get("od_xy")
            ok = int(fov is not None and od is not None)
            failed += 1 - ok
            fov, od = fov or [512.0, 512.0], od or [512.0, 512.0]
            rows.append(dict(item_id=iid, image_id=iid, rep=-1, cond="orig", image_rel=f"{img_dir}/{iid}.png",
                             mask_rel=f"{img_dir}/{iid}_mask.png", role=f"external_{name}", fold=-1, group=iid, source=source,
                             set=name, lm_ok=ok, lm_src="orig" if ok else "template", fovea_x=f"{fov[0]:.3f}",
                             fovea_y=f"{fov[1]:.3f}", od_x=f"{od[0]:.3f}", od_y=f"{od[1]:.3f}"))
        report[name] = dict(images=len(ids), landmarks_failed=failed)
    out = os.path.join(ROOT, "data", "external", out_name)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(dict(items=len(rows), out=rel(out), sets=report, sha256=sha(out))))


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dme", "external", "external-a4", "external-a6"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "external-a4":
        return external(a, A4_SETS, "j3x_items_a4.csv")
    if a.cmd == "external-a6":
        return external(a, A6_SETS, "j3x_items_a6.csv")
    {"dme": dme, "external": external}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
