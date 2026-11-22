import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "third_party" / "j1"
PLISTS = ROOT / "data" / "provider_lists"
SETS = {
    "messidor2": dict(folder="Messidor2", manifest="MANIFEST_SHA256_messidor2.tsv", out="M2_1024", short="m2", n=1744),
    "rfmid": dict(folder="RFMiD", manifest="MANIFEST_SHA256_rfmid.tsv", out="RFMiD_1024", short="rfmid", n=3200),

    "fgadr": dict(folder="FGADR", manifest="MANIFEST_SHA256_fgadr_std.tsv", out="FGADR_1024", short="fgadr", n=1842,
                  prefix="Original_Images/", exts=(".png",)),
    "oefi": dict(folder="OEFI", manifest="MANIFEST_SHA256_oefi_std.tsv", out="OEFI_1024", short="oefi", n=1548,
                 prefix="EYE FUNDUS/", exts=(".jpg",)),

    "sustech": dict(folder="SusTech", manifest="MANIFEST_SHA256_sustech_std.tsv", out="SUSTECH_1024", short="sustech", n=1219,
                    prefix="originalImages/", exts=(".jpg",)),
}
RF_SPLIT = {"train": "tr", "val": "va", "test": "te"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_id(set_name, rel):

    parts = rel.split("/")
    stem = os.path.splitext(parts[-1])[0]
    if set_name == "messidor2":
        return f"M2_{stem}"
    if set_name == "fgadr":
        return f"FG_{stem}"
    if set_name == "oefi":
        return f"OE_{stem}"
    if set_name == "sustech":
        return f"SU_{stem}"
    return f"RFMiD_{RF_SPLIT[parts[1]]}_{int(stem)}"


def image_list(set_name):
    s = SETS[set_name]
    base = ROOT / "data" / "external" / s["folder"]
    pre, exts = s.get("prefix", "images/"), s.get("exts", None)
    with open(base / s["manifest"], newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["path"].startswith(pre)
                and (exts is None or r["path"].lower().endswith(exts))]
    return base, [dict(image_id=image_id(set_name, r["path"]), path=base / r["path"], sha256=r["sha256"]) for r in rows]


def processor():
    sys.path.insert(0, str(PROC_DIR))
    import retina_processor_FIXED as rp
    if os.path.normcase(os.path.dirname(os.path.abspath(rp.__file__))) != os.path.normcase(str(PROC_DIR)):
        raise SystemExit(f"ABORT: J1 processor shadowed: {rp.__file__}")
    return rp, rp.CombinedProcessor()


def process(a):
    s = SETS[a.set]
    _, items = image_list(a.set)
    if a.limit is None and len(items) != s["n"]:
        raise SystemExit(f"ABORT: manifest lists {len(items)} images, expected {s['n']}")
    ids = [i["image_id"] for i in items]
    if len(set(ids)) != len(ids):
        raise SystemExit("ABORT: duplicate image ids")
    if a.limit is not None:
        items = items[:: max(1, len(items) // a.limit)][: a.limit]
    missing = [str(i["path"]) for i in items if not i["path"].exists()]
    if missing:
        raise SystemExit(f"ABORT: images missing: {missing[:3]}")
    changed = [str(i["path"]) for i in items if sha(i["path"]) != i["sha256"]]
    if changed:
        raise SystemExit(f"ABORT: images differ from the manifest: {changed[:3]}")
    out_dir = Path(a.out_dir or ROOT / "data" / s["out"])
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"ABORT: {out_dir} is not empty (process runs once)")
    out_dir.mkdir(parents=True, exist_ok=True)
    rp, proc = processor()
    if not rp.GPU_AVAILABLE and not a.allow_cpu:
        raise SystemExit("ABORT: no GPU path (cupy) for the J1 processor; DME_1024 was made with the GPU path and the CPU "
                         "path differs (scripts/j1_consistency.py). --allow-cpu is for the laptop smoke only")
    from PIL import Image
    rows, errors = [], []
    for i in items:
        iid = i["image_id"]
        if not proc.process_image(i["path"], out_dir / iid)[0]:
            errors.append(f"processor failed {iid}")
            continue
        png, mask = out_dir / f"{iid}.png", out_dir / f"{iid}_mask.png"
        size = Image.open(png).size
        rows.append(dict(image=iid, source=str(i["path"].relative_to(ROOT)).replace("\\", "/"), width=size[0], height=size[1],
                         png_sha256=sha(png), mask_sha256=sha(mask) if mask.exists() else ""))
    bad = [r["image"] for r in rows if (r["width"], r["height"]) != (1024, 1024) or not r["mask_sha256"]]
    rep = dict(set=a.set, gpu=bool(rp.GPU_AVAILABLE), images_expected=len(items), images_written=len(rows), errors=errors,
               not_1024_or_no_mask=bad, smoke=a.limit is not None, outputs=rows)
    report = Path(a.report or ROOT / "outputs_prep" / f"{a.set}_process{'_smoke' if a.limit else ''}.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(report, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: rep[k] for k in ("set", "gpu", "images_expected", "images_written", "smoke")} | dict(errors=len(errors), bad=len(bad))))
    if errors or bad or len(rows) != len(items):
        raise SystemExit("ABORT: not every image was processed (see the report)")


def provider_list(a):
    s = SETS[a.set]
    img_dir = ROOT / "data" / s["out"]
    rep = json.load(open(ROOT / "outputs_prep" / f"{a.set}_process.json", encoding="utf-8"))
    if rep.get("smoke"):
        raise SystemExit("ABORT: the report is a smoke run")
    want = {f"{r['image']}.png": r["png_sha256"] for r in rep["outputs"]} | {f"{r['image']}_mask.png": r["mask_sha256"] for r in rep["outputs"]}
    have = {q.name for q in img_dir.iterdir()} if img_dir.exists() else set()
    missing, extra = sorted(set(want) - have), sorted(have - set(want))
    changed = sorted(n for n in set(want) & have if sha(img_dir / n) != want[n])
    if missing or extra or changed or len(rep["outputs"]) != s["n"]:
        raise SystemExit(f"ABORT: processed images differ from the report (missing {len(missing)}, extra {len(extra)}, changed {len(changed)})")
    out, vout = PLISTS / f"{s['short']}.csv", PLISTS / "vascx" / f"{s['short']}_part00.csv"
    if out.exists() or vout.exists():
        raise SystemExit(f"ABORT: {out.name} or {vout.name} exists (refuses to overwrite)")
    vout.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted(r["image"] for r in rep["outputs"])
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "image_path"])
        w.writerows((i, f"data/{s['out']}/{i}.png") for i in ids)
    with open(vout, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "path"])
        w.writerows((i, str((img_dir / f"{i}.png").resolve())) for i in ids)
    print(json.dumps(dict(set=a.set, images=len(ids), list=str(out.relative_to(ROOT)), vascx=str(vout.relative_to(ROOT)))))


def main(argv=None):
    ap = argparse.ArgumentParser(description="External sets through the J1 processor (no label read)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("process")
    p.add_argument("--set", required=True, choices=SETS)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--report", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--allow-cpu", action="store_true", help="laptop smoke only (the CPU path differs from the GPU path)")
    v = sp.add_parser("provider-list")
    v.add_argument("--set", required=True, choices=SETS)
    a = ap.parse_args(argv)
    {"process": process, "provider-list": provider_list}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    from zovnet.runlog import run_main
    run_main(main, "prepare_external")
