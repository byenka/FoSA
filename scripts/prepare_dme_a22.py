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
ORIG_ROOT = ROOT / "data" / "external" / "DME_originals"
N_EXPECTED = 1516


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def processor():
    sys.path.insert(0, str(PROC_DIR))
    import retina_processor_FIXED as rp

    return rp, rp.CombinedProcessor()


def no_labels(raw_dir):
    bad = [p for p in Path(raw_dir).rglob("*") if p.suffix.lower() in (".csv", ".xlsx", ".xls", ".txt")]
    if bad:
        raise SystemExit(f"ABORT: label-like files under {raw_dir} (never upload the labels): {[str(b) for b in bad[:3]]}")


def read_manifest(path):
    return {r["path"]: r["sha256"] for r in csv.DictReader(open(path, newline="", encoding="utf-8"), delimiter="\t")}


def process(a):
    no_labels(a.orig_root)
    out_dir = Path(a.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"ABORT: {out_dir} is not empty (process runs once)")
    rows_in = list(csv.DictReader(open(a.list, newline="", encoding="utf-8")))
    if a.limit is None and len(rows_in) != a.expected:
        raise SystemExit(f"ABORT: the list has {len(rows_in)} images, expected {a.expected}")
    man = read_manifest(a.manifest)
    missing = [r["original"] for r in rows_in if r["original"] not in man or not (ROOT / r["original"]).exists()]
    if missing:
        raise SystemExit(f"ABORT: originals missing from the manifest or the disk: {missing[:3]}")
    if a.limit is not None:
        rows_in = rows_in[:: max(1, len(rows_in) // a.limit)][: a.limit]
    changed = [r["original"] for r in rows_in if sha(ROOT / r["original"]) != man[r["original"]]]
    if changed:
        raise SystemExit(f"ABORT: originals differ from the locked manifest: {changed[:3]}")
    rp, proc = processor()
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    rows, errors = [], []
    for r in rows_in:
        iid = r["image_id"]
        if not proc.process_image(ROOT / r["original"], out_dir / iid)[0]:
            errors.append(f"processor failed {iid}")
            continue
        png, mask = out_dir / f"{iid}.png", out_dir / f"{iid}_mask.png"
        size = Image.open(png).size
        rows.append(dict(image=iid, source=r["source"], set=r["set"], width=size[0], height=size[1], png_sha256=sha(png),
                         mask_sha256=sha(mask) if mask.exists() else ""))
    bad = [r["image"] for r in rows if (r["width"], r["height"]) != (1024, 1024) or not r["mask_sha256"]]
    rep = dict(gpu=bool(rp.GPU_AVAILABLE), images_expected=len(rows_in), images_written=len(rows), errors=errors,
               not_1024_or_no_mask=bad, smoke=a.limit is not None, outputs=rows)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(a.report, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: rep[k] for k in ("gpu", "images_expected", "images_written", "smoke")} | dict(errors=len(errors), bad=len(bad))))
    if errors or bad or len(rows) != len(rows_in):
        raise SystemExit("ABORT: not every image was processed (see the report)")


def provider_list(a):
    img_dir = Path(a.images_dir)
    rep = json.load(open(a.report, encoding="utf-8"))
    if rep.get("smoke"):
        raise SystemExit("ABORT: the report is a smoke run")
    want = {f"{r['image']}.png": r["png_sha256"] for r in rep["outputs"]} | {f"{r['image']}_mask.png": r["mask_sha256"] for r in rep["outputs"]}
    have = {q.name for q in img_dir.iterdir()} if img_dir.exists() else set()
    missing, extra = sorted(set(want) - have), sorted(have - set(want))
    changed = sorted(n for n in set(want) & have if sha(img_dir / n) != want[n])
    if missing or extra or changed or len(rep["outputs"]) != a.expected:
        raise SystemExit(f"ABORT: the processed images differ from the process report (rows {len(rep['outputs'])}; missing "
                         f"{len(missing)} {missing[:2]}, extra {len(extra)} {extra[:2]}, changed {len(changed)} {changed[:2]})")
    out, vout = PLISTS / "dme_a22.csv", PLISTS / "vascx" / "dme_a22_part00.csv"
    if out.exists() or vout.exists():
        raise SystemExit(f"ABORT: {out.name} or {vout.name} exists (refuses to overwrite)")
    vout.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted(r["image"] for r in rep["outputs"])
    rel = lambda i: os.path.relpath(img_dir / f"{i}.png", ROOT).replace("\\", "/")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "image_path"])
        w.writerows((i, rel(i)) for i in ids)
    with open(vout, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "path"])
        w.writerows((i, str((img_dir / f"{i}.png").resolve())) for i in ids)
    print(json.dumps(dict(images=len(ids), verified_files=len(want), list=str(out.relative_to(ROOT)), vascx=str(vout.relative_to(ROOT)))))


def main(argv=None):
    ap = argparse.ArgumentParser(description="A22 K1: the original DME images through the J1 processor (no label read)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("process")
    p.add_argument("--list", default=str(ROOT / "data" / "dme" / "dme_process_list.csv"))
    p.add_argument("--manifest", default=str(ORIG_ROOT / "MANIFEST_SHA256_dme_originals.tsv"))
    p.add_argument("--orig-root", default=str(ORIG_ROOT))
    p.add_argument("--out-dir", default=str(ROOT / "data" / "DME_1024"))
    p.add_argument("--report", default=str(ROOT / "outputs_dmeprep" / "process.json"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--expected", type=int, default=N_EXPECTED)
    v = sp.add_parser("provider-list")
    v.add_argument("--images-dir", default=str(ROOT / "data" / "DME_1024"))
    v.add_argument("--report", default=str(ROOT / "outputs_dmeprep" / "process.json"))
    v.add_argument("--expected", type=int, default=N_EXPECTED)
    a = ap.parse_args(argv)
    {"process": process, "provider-list": provider_list}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    from zovnet.runlog import run_main

    run_main(main, "prepare_dme_a22")
