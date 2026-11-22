import argparse
import csv
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from zovnet.providers import convert_vascx_one, read_vascx_tables
from zovnet.runlog import progress, set_status

_T = {}


def _init(vascx_dir, out, version, align):
    _T.update(zip(("bounds", "fovea", "quality"), read_vascx_tables(vascx_dir)), vascx_dir=vascx_dir, out=out,
              version=version, align=align)


def _one(job):
    iid, path = job
    try:
        return convert_vascx_one(iid, path, _T["vascx_dir"], _T["out"], _T["bounds"], _T["fovea"], _T["quality"],
                                 _T["version"], _T["align"])
    except Exception as e:
        return dict(image_id=iid, status=f"error: {type(e).__name__}: {e}")


def overlay(image_path, folder, out_path):


    from skimage.draw import circle_perimeter, line
    from skimage.io import imread, imsave
    from skimage.transform import rescale

    from zovnet.providers import load_generic

    p = load_generic(folder)
    img = imread(image_path)[..., :3].astype(np.float32)
    m0, m1 = p["variants"][0] > 0.5, p["variants"][-1] > 0.5
    img[m0] = 0.4 * img[m0] + 0.6 * np.array([0, 255, 0])
    img[m1 & ~m0] = 0.4 * img[m1 & ~m0] + 0.6 * np.array([0, 120, 255])
    lm, (h, w) = p["landmarks"], img.shape[:2]
    t = max(1, int(round(max(h, w) / 512)))
    for d in range(-t, t + 1):
        rr, cc = circle_perimeter(int(lm.od_xy[1]), int(lm.od_xy[0]), max(int(lm.od_radius) + d, 1), shape=(h, w))
        img[rr, cc] = 255
    fx, fy, k = int(lm.fovea_xy[0]), int(lm.fovea_xy[1]), 12 * t
    for d in range(-t, t + 1):
        for (r0, c0, r1, c1) in ((fy - k, fx - k + d, fy + k, fx + k + d), (fy - k, fx + k + d, fy + k, fx - k + d)):
            rr, cc = line(r0, c0, r1, c1)
            ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            img[rr[ok], cc[ok]] = (255, 255, 0)
    sc = min(1.0, 1024 / max(h, w))
    if sc < 1:
        img = rescale(img, sc, channel_axis=-1, preserve_range=True, anti_aliasing=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    imsave(out_path, img.clip(0, 255).astype(np.uint8), quality=90)


def main():
    ap = argparse.ArgumentParser(description="VascX output -> generic provider folders")
    ap.add_argument("--vascx-dir", required=True, nargs="+", help="one or more VascX output folders (parts)")
    ap.add_argument("--list", required=True, nargs="+", help="provider list csv(s): image_id,image_path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--version", default="2.1.0", help="retinalysis-vascx version (provenance)")
    ap.add_argument("--no-align", action="store_true", help="skip the alignment QC (faster)")
    ap.add_argument("--overlays", type=int, default=0, help="also save N check images to <out>/_qc_overlays/")
    a = ap.parse_args()
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    paths = {}
    for lst in a.list:
        with open(lst, newline="", encoding="utf-8") as f:
            paths.update({r["image_id"]: os.path.join(root, r["image_path"]) for r in csv.DictReader(f)})
    os.makedirs(a.out, exist_ok=True)
    total_bad = 0
    for vd in a.vascx_dir:
        ids = sorted(os.path.splitext(n)[0] for n in os.listdir(os.path.join(vd, "vessels")))
        unknown = [i for i in ids if i not in paths]
        if unknown:
            raise SystemExit(f"ABORT: {len(unknown)} ids of {vd} are not in {a.list}, e.g. {unknown[:3]}")
        jobs = [(i, paths[i]) for i in ids]
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(vd, a.out, a.version, not a.no_align)) as ex:
            rows = list(progress(ex.map(_one, jobs, chunksize=8), total=len(jobs),
                                 desc=f"convert {os.path.basename(vd.rstrip('/'))}", unit="img"))
        qc = os.path.join(a.out, f"convert_qc_{os.path.basename(vd.rstrip('/'))}.csv")
        cols = ["image_id", "status", "od_radius", "align_corr", "align_shift_px", "vessel_frac_m0", "agree_m0_m1"]
        with open(qc, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        st = Counter(r["status"].split(":")[0] for r in rows)
        print(f"{vd}: {len(rows)} images  status {dict(st)}  -> {qc}")
        for k in ("align_corr", "align_shift_px", "agree_m0_m1", "od_radius"):
            v = np.array([float(r[k]) for r in rows if r.get(k, "") != ""])
            if v.size:
                print(f"  {k:15s} min {v.min():.3f}  p5 {np.percentile(v, 5):.3f}  median {np.median(v):.3f}  "
                      f"max {v.max():.3f}")
        bad = [r for r in rows if r["status"] != "ok"]
        for r in bad[:5]:
            print(f"  {r['image_id']}: {r['status']}")
        total_bad += len(bad)
        if a.overlays:
            ok = [r["image_id"] for r in rows if r["status"] in ("ok", "align_fail")]
            ok = ok[:: max(1, len(ok) // a.overlays)][: a.overlays]
            odir = os.path.join(a.out, "_qc_overlays")
            for iid in ok:
                overlay(paths[iid], os.path.join(a.out, iid), os.path.join(odir, f"{iid}.jpg"))
            print(f"  {len(ok)} check images -> {odir}")
    if total_bad:
        set_status(f"ok with {total_bad} images not ok (see convert_qc_*.csv)")


if __name__ == "__main__":
    from zovnet.runlog import run_main

    run_main(main, "convert_vascx")
