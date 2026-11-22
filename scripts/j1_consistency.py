import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N = 10
LIST = ROOT / "data" / "dme" / "j1check_list.csv"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_list(_):
    with open(ROOT / "data" / "dme" / "dme_process_list.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    sel = []
    for src in sorted(by_src):
        rs = by_src[src]
        k = max(1, N // len(by_src))
        sel += rs[:: max(1, len(rs) // k)][:k]
    sel = sel[:N]
    with open(LIST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(sel)
    with open(ROOT / "data" / "dme" / "j1check_files.txt", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(r["original"].replace("data/external/DME_originals/", "", 1) + "\n" for r in sel)
    print(f"{len(sel)} originals -> {LIST.relative_to(ROOT)} ({sorted({r['source'] for r in sel})})")


def run(a):
    sys.path.insert(0, str(ROOT / "third_party" / "j1"))
    import retina_processor_FIXED as rp
    if not rp.GPU_AVAILABLE and not a.allow_cpu:
        raise SystemExit("ABORT: the J1 processor has no GPU (cupy); the GPU path is required (run_server.md §4)")
    proc = rp.CombinedProcessor()
    ref = {r["image"]: r for r in json.load(open(ROOT / "data" / "dme" / "reports_j3" / "process.json", encoding="utf-8"))["outputs"]}
    man = {}
    with open(ROOT / "data" / "external" / "DME_originals" / "MANIFEST_SHA256_dme_originals.tsv", newline="", encoding="utf-8") as f:
        man = {r["path"]: r["sha256"] for r in csv.DictReader(f, delimiter="\t")}
    out = ROOT / "data_check" / "j1"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(LIST, newline="", encoding="utf-8") as f:
        sel = list(csv.DictReader(f))
    for r in sel:
        src = ROOT / r["original"]
        if sha(src) != man[r["original"]]:
            raise SystemExit(f"ABORT: original differs from the manifest: {r['original']}")
        ok = proc.process_image(src, out / r["image_id"])[0]
        png, mask = out / f"{r['image_id']}.png", out / f"{r['image_id']}_mask.png"
        rows.append(dict(id=r["image_id"], processed=bool(ok),
                         png_identical=ok and sha(png) == ref[r["image_id"]]["png_sha256"],
                         mask_identical=ok and mask.exists() and sha(mask) == ref[r["image_id"]]["mask_sha256"]))
    allok = all(x["png_identical"] and x["mask_identical"] for x in rows)
    rep = dict(gpu=bool(rp.GPU_AVAILABLE), n=len(rows), verdict="PASS" if allok else "FAIL", rows=rows)
    (ROOT / "outputs_prep").mkdir(exist_ok=True)
    name = "j1_consistency.json" if rp.GPU_AVAILABLE else "j1_consistency_cpu_control.json"
    json.dump(rep, open(ROOT / "outputs_prep" / name, "w", encoding="utf-8"), indent=1)
    print(f"J1 consistency (gpu={rep['gpu']}): {sum(x['png_identical'] and x['mask_identical'] for x in rows)}/{len(rows)} "
          f"identical -> {rep['verdict']}")
    return 0 if allok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("list", "run"))
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    sys.exit({"list": make_list, "run": run}[a.cmd](a) or 0)
