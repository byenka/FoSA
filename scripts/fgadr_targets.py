import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), HERE]

MIN_AREA = 5
RATIO_LO, RATIO_HI = 1.8, 3.6
NEAR, FAR = 0.8, 1.25
BASE = os.path.join(ROOT, "data", "external", "FGADR")


def landmark_valid(lm):
    if not lm or lm.get("fovea_xy") is None or lm.get("od_xy") is None or not lm.get("od_radius"):
        return False
    d = float(np.hypot(lm["od_xy"][0] - lm["fovea_xy"][0], lm["od_xy"][1] - lm["fovea_xy"][1]))
    return RATIO_LO <= d / (2.0 * float(lm["od_radius"])) <= RATIO_HI


def grade_of(ex, lm):

    area = int(ex.sum())
    if area < MIN_AREA:
        return 0, True, area, 0
    yx = np.argwhere(ex)
    dist = np.hypot(yx[:, 1] - lm["fovea_xy"][0], yx[:, 0] - lm["fovea_xy"][1]) / (2.0 * float(lm["od_radius"]))
    near = int((dist <= 1.0).sum())
    if near >= MIN_AREA:
        return 2, bool((dist <= NEAR).sum() >= MIN_AREA), area, near
    return 1, bool((dist <= FAR).sum() < MIN_AREA), area, near


def _one(job):
    from skimage.io import imread
    from zovnet.j1_geometry import map_mask
    iid, orig, png, mask, ex_path, lmj, geo = job
    lm = json.load(open(lmj, encoding="utf-8")) if os.path.exists(lmj) else {}
    if geo is not None:
        p, iou, corr = geo["p"], geo["fov_iou"], geo["img_corr"]
    else:
        from prepare_support import check
        p, iou, corr = check(imread(orig), png, mask)
    m = imread(ex_path)
    m = (m[..., 0] if m.ndim == 3 else m) > 127
    ex = map_mask(m.astype(np.float32), p, order=1, area=True) >= 0.5
    row = dict(image_id=iid, geom_thresh=str(p.get("thresh")), fov_iou=round(iou, 4), img_corr=round(corr, 4),
               lm_valid=int(landmark_valid(lm)), grade="", unambiguous="", ex_area=int(ex.sum()), ex_near_area="")
    if row["lm_valid"]:
        g, u, a, n = grade_of(ex, lm)
        row.update(grade=g, unambiguous=int(u), ex_near_area=n)
    return row


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor
    from prepare_external import image_list
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(BASE, "fgadr_targets.csv"))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"ABORT: {a.out} exists (built once)")
    _, items = image_list("fgadr")
    gp = os.path.join(ROOT, "outputs_prep", "fgadr_geometry.json")
    geo = json.load(open(gp, encoding="utf-8"))["params"] if os.path.exists(gp) else {}
    jobs = []
    for i in items:
        iid, stem = i["image_id"], os.path.splitext(os.path.basename(str(i["path"])))[0]
        jobs.append((iid, str(i["path"]), os.path.join(ROOT, "data", "FGADR_1024", iid + ".png"),
                     os.path.join(ROOT, "data", "FGADR_1024", iid + "_mask.png"), os.path.join(BASE, "HardExudate_Masks", stem + ".png"),
                     os.path.join(ROOT, "data", "provider", "fgadr", iid, "landmarks.json"), geo.get(iid)))
    miss = [j[0] for j in jobs if not ((j[6] is not None or os.path.exists(j[2])) and os.path.exists(j[4]))]
    if miss:
        raise SystemExit(f"ABORT: {len(miss)} processed images or masks missing, e.g. {miss[:3]}")
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_one, jobs, chunksize=8))
    rows.sort(key=lambda r: r["image_id"])
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    v = [r for r in rows if r["lm_valid"]]
    print(json.dumps(dict(images=len(rows), landmarks_valid=len(v), grade={g: sum(r["grade"] == g for r in v) for g in (0, 1, 2)},
                          ambiguous=sum(r["unambiguous"] == 0 for r in v), fov_iou_min=min(r["fov_iou"] for r in rows),
                          img_corr_min=min(r["img_corr"] for r in rows))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
