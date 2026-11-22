import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]


def jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (tuple, list, np.ndarray)):
        return [jsonable(x) for x in v]
    return v


def _one(job):
    from prepare_support import check
    from skimage.io import imread
    iid, orig, png, mask = job
    p, iou, corr = check(imread(orig), png, mask)
    return iid, {k: jsonable(v) for k, v in p.items()}, float(iou), float(corr)


def main(argv=None):
    from prepare_external import SETS, image_list
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=("fgadr", "oefi"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    out = os.path.join(ROOT, "outputs_prep", f"{a.set}_geometry.json")
    if os.path.exists(out):
        raise SystemExit(f"ABORT: {out} exists")
    _, items = image_list(a.set)
    d = os.path.join(ROOT, "data", SETS[a.set]["out"])
    jobs = [(i["image_id"], str(i["path"]), os.path.join(d, i["image_id"] + ".png"), os.path.join(d, i["image_id"] + "_mask.png")) for i in items]
    with ProcessPoolExecutor(a.workers) as ex:
        res = {iid: dict(p=p, fov_iou=iou, img_corr=corr) for iid, p, iou, corr in ex.map(_one, jobs, chunksize=8)}
    json.dump(dict(set=a.set, n=len(res), params=res), open(out, "w", encoding="utf-8"))
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print(json.dumps(dict(set=a.set, n=len(res), fov_iou_min=min(r["fov_iou"] for r in res.values()),
                          img_corr_min=min(r["img_corr"] for r in res.values()), sha256=h)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
