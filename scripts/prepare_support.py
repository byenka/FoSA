import argparse
import csv
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from zovnet.j1_geometry import THRESH, circle_params, map_mask, map_points, transform_params

DATA = os.path.join(ROOT, "data")
FOV_IOU_MIN, IMG_CORR_MIN = 0.97, 0.60
CIRCLE_THRESH = 20

FGADR_LESIONS = (("microaneurysm", "MA"), ("hemohedge", "HE"), ("hemorrhage", "HE"), ("hardexudate", "EX"),
                 ("softexudate", "SE"), ("irma", "IRMA"), ("neovascular", "NV"))


def rel(p):
    try:
        return os.path.relpath(p, ROOT).replace("\\", "/")
    except ValueError:
        return p.replace("\\", "/")


def run(fn, jobs, workers):
    from zovnet.runlog import progress

    desc = fn.__name__.strip("_").replace("_one", "")
    if workers <= 1:
        return [fn(j) for j in progress(jobs, desc=desc, unit="img")]
    with Pool(workers) as pool:
        return list(progress(pool.imap(fn, jobs, chunksize=4), total=len(jobs), desc=desc, unit="img"))


def raw_index():

    out = {}
    for p in glob.glob(os.path.join(DATA, "raw", "*", "*.png")):
        if p.endswith("_mask.png"):
            continue
        iid = os.path.splitext(os.path.basename(p))[0]
        out[iid] = (p, p[:-4] + "_mask.png", int(os.path.basename(os.path.dirname(p))))
    return out


def j3_splits():
    path = os.path.join(DATA, "j1_images.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image_id"]: r["split"] for r in csv.DictReader(f)}


def _gray(rgb):
    rgb = np.asarray(rgb)[..., :3].astype(np.float64)
    return np.round(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])


def _down(a, k=4):
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def check(original_rgb, j1_img_path, j1_mask_path):


    from scipy.ndimage import binary_erosion, gaussian_filter
    from skimage.io import imread

    g = _gray(original_rgb)
    ref = imread(j1_mask_path) > 0
    if ref.ndim == 3:
        ref = ref[..., 0]
    best = None
    for make in (lambda: transform_params(original_rgb), lambda: circle_params(original_rgb, ref, CIRCLE_THRESH)):
        try:
            p = make()
        except Exception:
            continue
        t = CIRCLE_THRESH if p.get("kind") == "similarity" else THRESH
        fov = map_mask((g > t).astype(np.uint8), p) > 0
        iou = float((fov & ref).sum() / max((fov | ref).sum(), 1))
        if best is None or iou > best[1] + 0.002:
            best = (p, iou)
    p, iou = best


    bp = lambda x: gaussian_filter(x, 1) - gaussian_filter(x, 6)
    mapped = bp(_down(map_mask(g.astype(np.float32), p, order=1)))
    j1 = bp(_down(_gray(imread(j1_img_path))))
    inside = binary_erosion(_down(ref.astype(np.float32)) > 0.99, iterations=8)
    a, b = mapped[inside], j1[inside]
    corr = float(np.corrcoef(a, b)[0, 1]) if a.size > 10 and a.std() > 0 and b.std() > 0 else 0.0
    return p, iou, corr


def status(iou, corr):
    if iou < FOV_IOU_MIN:
        return "fail_fov"
    return "ok" if corr >= IMG_CORR_MIN else "fail_identity"


def summary(rows):
    for k in ("fov_iou", "img_corr"):
        v = np.array([r[k] for r in rows if r[k] != ""], dtype=float)
        if v.size:
            print(f"  {k:8s} min {v.min():.3f}  p5 {np.percentile(v, 5):.3f}  median {np.median(v):.3f}")
    st, gt = {}, {}
    for r in rows:
        st[r["status"]] = st.get(r["status"], 0) + 1
        gt[r["geom_thresh"]] = gt.get(r["geom_thresh"], 0) + 1
    print(f"  status: {st}   geometry threshold: {gt}")


def write_csv(rows, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {rel(out)}")


def _fgadr_one(job):
    from skimage.io import imread, imsave

    src, iid, raw, split, grade_fgadr, mask_dirs, out_dir = job
    row = dict(image_id=iid, image_path="", split=split, grade_j1="", grade_fgadr=grade_fgadr, geom_thresh="",
               fov_iou="", img_corr="", status="not_in_j1_raw", original=rel(src))
    row.update({f"area_{c}": "" for _, c in FGADR_LESIONS})
    if raw is None:
        return row
    img_p, mask_p, g = raw
    orig = imread(src)
    p, iou, corr = check(orig, img_p, mask_p)
    row.update(image_path=rel(img_p), grade_j1=g, geom_thresh=p["thresh"], fov_iou=round(iou, 4),
               img_corr=round(corr, 4), status=status(iou, corr))
    for code, d in mask_dirs.items():
        hits = glob.glob(os.path.join(d, os.path.splitext(os.path.basename(src))[0] + ".*"))
        if not hits:
            continue
        m = imread(hits[0])
        m = (m[..., 0] if m.ndim == 3 else m) > 127
        frac = map_mask(m.astype(np.float32), p, order=1, area=True)
        imsave(os.path.join(out_dir, f"{iid}_{code}.png"), ((frac >= 0.5) * 255).astype(np.uint8), check_contrast=False)
        row[f"area_{code}"] = round(float(frac.sum()), 1)
    return row


def cmd_fgadr(a):
    base = os.path.join(DATA, "external", "FGADR_SegSet")
    img_dir = os.path.join(base, "Original_Images")
    if not os.path.isdir(img_dir):
        raise SystemExit(f"ABORT: {rel(img_dir)} not found. Copy FGADR Seg-set into data/external/FGADR_SegSet first.")
    mask_dirs = {}
    for d in sorted(glob.glob(os.path.join(base, "*"))):
        key = os.path.basename(d).lower().replace("_", "").replace(" ", "")
        for kw, code in FGADR_LESIONS:
            if os.path.isdir(d) and kw in key and code not in mask_dirs:
                mask_dirs[code] = d
    print("mask folders:", {c: os.path.basename(d) for c, d in mask_dirs.items()})
    grades = {}
    for lab in glob.glob(os.path.join(base, "*.csv")):
        with open(lab, newline="", encoding="utf-8-sig") as f:
            for r in csv.reader(f):
                if len(r) >= 2 and r[1].strip().isdigit():
                    grades[os.path.splitext(r[0].strip())[0]] = int(r[1])
    out_dir = os.path.join(DATA, "annotations", "fgadr_lesions")
    os.makedirs(out_dir, exist_ok=True)
    raw, splits = raw_index(), j3_splits()
    jobs = []
    for src in sorted(glob.glob(os.path.join(img_dir, "*"))):
        if os.path.splitext(src)[1].lower() not in (".png", ".jpg", ".jpeg", ".tif"):
            continue
        stem = os.path.splitext(os.path.basename(src))[0]
        iid = f"FGADR_{stem}"
        jobs.append((src, iid, raw.get(iid), splits.get(iid, "unused"), grades.get(stem, ""), mask_dirs, out_dir))
    jobs = jobs[: a.limit or None]
    rows = run(_fgadr_one, jobs, a.workers)
    bad_grade = [r["image_id"] for r in rows if r["grade_j1"] != "" and r["grade_fgadr"] != ""
                 and int(r["grade_j1"]) != int(r["grade_fgadr"])]
    print(f"FGADR: {len(rows)} originals; grade J1 != grade FGADR for {len(bad_grade)} (e.g. {bad_grade[:3]})")
    summary(rows)
    sp = {}
    for r in rows:
        if r["status"] == "ok":
            sp[r["split"]] = sp.get(r["split"], 0) + 1
    print(f"  usable by J3 split: {sp}   (independence tests T2/T3: use split != train)")
    write_csv(rows, os.path.join(DATA, "annotations", "fgadr_lesions.csv"))


def _read_markups(path):

    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.reader(f):
            if len(r) < 3 or not r[0].strip().startswith("IDRiD"):
                continue
            try:
                out[r[0].strip()] = (float(r[1]), float(r[2]))
            except ValueError:
                continue
    return out


def _idrid_one(job):
    from skimage.io import imread

    src, iid, raw, split, od, fov = job
    row = dict(image_id=iid, image_path="", split=split, od_x="", od_y="", fovea_x="", fovea_y="",
               od_x_orig=od[0], od_y_orig=od[1], fovea_x_orig=fov[0], fovea_y_orig=fov[1], geom_thresh="",
               fov_iou="", img_corr="", status="not_in_j1_raw", original=rel(src))
    if raw is None:
        return row
    img_p, mask_p, _ = raw
    p, iou, corr = check(imread(src), img_p, mask_p)
    (ox, oy), (fx, fy) = map_points([od, fov], p)
    row.update(image_path=rel(img_p), od_x=round(ox, 2), od_y=round(oy, 2), fovea_x=round(fx, 2),
               fovea_y=round(fy, 2), geom_thresh=p["thresh"], fov_iou=round(iou, 4), img_corr=round(corr, 4), status=status(iou, corr))
    return row


def cmd_idrid(a):
    base = os.path.join(DATA, "external", "IDRiD_Localization")
    if not os.path.isdir(base):
        raise SystemExit(f"ABORT: {rel(base)} not found. Copy IDRiD 'C. Localization' into it first.")
    csvs = glob.glob(os.path.join(base, "**", "*.csv"), recursive=True)
    pick = lambda kw: [c for c in csvs if kw in os.path.basename(c).lower() and "train" in os.path.basename(c).lower()]
    od_csv, fov_csv = pick("od_center"), pick("fovea_center")
    if len(od_csv) != 1 or len(fov_csv) != 1:
        raise SystemExit(f"ABORT: expected one OD and one fovea TRAINING markup csv, found {od_csv} / {fov_csv}")
    od, fov = _read_markups(od_csv[0]), _read_markups(fov_csv[0])


    imgs = {os.path.splitext(os.path.basename(p))[0]: p
            for p in glob.glob(os.path.join(base, "**", "*.*"), recursive=True)
            if "train" in p.lower() and os.path.splitext(p)[1].lower() in (".jpg", ".jpeg", ".png", ".tif")}
    raw, splits = raw_index(), j3_splits()
    jobs = [(imgs[k], k, raw.get(k), splits.get(k, "unused"), od[k], fov[k])
            for k in sorted(od) if k in fov and k in imgs]
    print(f"IDRiD: {len(od)} OD, {len(fov)} fovea markups, {len(imgs)} training images, {len(jobs)} complete")
    jobs = jobs[: a.limit or None]
    rows = run(_idrid_one, jobs, a.workers)
    summary(rows)
    write_csv(rows, os.path.join(DATA, "annotations", "idrid_landmarks.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fgadr", "idrid-loc"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cmd_fgadr(a) if a.cmd == "fgadr" else cmd_idrid(a)


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from zovnet.runlog import run_main

    run_main(main, "prepare_support")
