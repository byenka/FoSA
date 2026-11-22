import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLISTS = ROOT / "data" / "provider_lists"
N_EXPECTED = 4548
MAT = ("m00", "m01", "m02", "m10", "m11", "m12")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def no_labels(folder):
    bad = [p for p in Path(folder).rglob("*") if p.suffix.lower() in (".csv", ".xlsx", ".xls", ".txt")]
    if bad:
        raise SystemExit(f"ABORT: label-like files under {folder} (never upload the labels): {[str(b) for b in bad[:3]]}")


def inverse_coeffs(M):

    A, t = M[:, :2], M[:, 2]
    Ai = np.linalg.inv(A)
    ti = -Ai @ t
    return (Ai[0, 0], Ai[0, 1], ti[0], Ai[1, 0], Ai[1, 1], ti[1])


def warp(img, mask, M):

    from PIL import Image

    c = inverse_coeffs(M)
    return (img.transform(img.size, Image.AFFINE, c, resample=Image.BILINEAR, fillcolor=(0, 0, 0)),
            mask.transform(mask.size, Image.AFFINE, c, resample=Image.NEAREST, fillcolor=0))


def read_draws(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    for r in rows:
        r["M"] = np.array([[float(r[k]) for k in MAT[:3]], [float(r[k]) for k in MAT[3:]]])
        r["rep"] = int(r["rep"])
    return rows


def want_from_report(report):
    rep = json.load(open(report, encoding="utf-8"))
    if rep.get("smoke"):
        raise SystemExit("ABORT: the report is a smoke run")
    return rep, ({f"{r['image']}.png": r["png_sha256"] for r in rep["outputs"]}
                 | {f"{r['image']}_mask.png": r["mask_sha256"] for r in rep["outputs"]})


def render(a):
    from PIL import Image
    import PIL

    img_dir, out_dir = Path(a.images_dir), Path(a.out_dir)
    no_labels(img_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"ABORT: {out_dir} is not empty (render runs once)")
    draws = read_draws(a.draws)
    if a.limit is None and len(draws) != a.expected:
        raise SystemExit(f"ABORT: the draw table has {len(draws)} rows, expected {a.expected}")
    if a.limit is not None:
        draws = draws[:: max(1, len(draws) // a.limit)][: a.limit]
    _, want = want_from_report(a.report_in)
    need = sorted({f"{r['image_id']}{s}" for r in draws for s in (".png", "_mask.png")})
    missing = [n for n in need if n not in want or not (img_dir / n).exists()]
    if missing:
        raise SystemExit(f"ABORT: processed files missing from the K1 report or the disk: {missing[:3]}")
    changed = [n for n in need if sha(img_dir / n) != want[n]]
    if changed:
        raise SystemExit(f"ABORT: processed files differ from the K1 report: {changed[:3]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in draws:
        iid, oid = r["image_id"], f"{r['image_id']}_s{r['rep']}"
        img = Image.open(img_dir / f"{iid}.png").convert("RGB")
        mask = Image.open(img_dir / f"{iid}_mask.png").convert("L")
        wi, wm = warp(img, mask, r["M"])
        png, mpng = out_dir / f"{oid}.png", out_dir / f"{oid}_mask.png"
        wi.save(png)
        wm.save(mpng)
        rows.append(dict(image=oid, parent=iid, rep=r["rep"], source=r.get("source", ""), width=wi.size[0], height=wi.size[1],
                         png_sha256=sha(png), mask_sha256=sha(mpng), **{k: float(r[k]) for k in MAT}))
    bad = [r["image"] for r in rows if (r["width"], r["height"]) != (1024, 1024)]
    rep = dict(pillow=PIL.__version__, images_expected=len(draws), images_written=len(rows), not_1024=bad,
               smoke=a.limit is not None, draws=os.path.relpath(a.draws, ROOT).replace("\\", "/"), draws_sha256=sha(a.draws),
               outputs=rows)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(a.report, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: rep[k] for k in ("pillow", "images_expected", "images_written", "smoke")} | dict(bad=len(bad))))
    if bad or len(rows) != len(draws):
        raise SystemExit("ABORT: not every copy was rendered (see the report)")


def provider_list(a):
    img_dir = Path(a.images_dir)
    rep, want = want_from_report(a.report)
    have = {q.name for q in img_dir.iterdir()} if img_dir.exists() else set()
    missing, extra = sorted(set(want) - have), sorted(have - set(want))
    changed = sorted(n for n in set(want) & have if sha(img_dir / n) != want[n])
    if missing or extra or changed or len(rep["outputs"]) != a.expected:
        raise SystemExit(f"ABORT: the rendered copies differ from the render report (rows {len(rep['outputs'])}; missing "
                         f"{len(missing)} {missing[:2]}, extra {len(extra)} {extra[:2]}, changed {len(changed)} {changed[:2]})")
    out, vout = PLISTS / "dme_a22s.csv", PLISTS / "vascx" / "dme_a22s_part00.csv"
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
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("render")
    r.add_argument("--draws", default=str(ROOT / "data" / "dme" / "shift_draws_v1.csv"))
    r.add_argument("--images-dir", default=str(ROOT / "data" / "DME_1024"))
    r.add_argument("--report-in", default=str(ROOT / "outputs_dmeprep" / "process.json"))
    r.add_argument("--out-dir", default=str(ROOT / "data" / "DME_1024_shift"))
    r.add_argument("--report", default=str(ROOT / "outputs_dmeprep" / "shift_render.json"))
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--expected", type=int, default=N_EXPECTED)
    v = sp.add_parser("provider-list")
    v.add_argument("--images-dir", default=str(ROOT / "data" / "DME_1024_shift"))
    v.add_argument("--report", default=str(ROOT / "outputs_dmeprep" / "shift_render.json"))
    v.add_argument("--expected", type=int, default=N_EXPECTED)
    a = p.parse_args(argv)
    {"render": render, "provider-list": provider_list}[a.cmd](a)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from zovnet.runlog import run_main

    run_main(main, "prepare_dme_a22_shift")
