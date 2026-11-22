import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "scripts"), os.path.join(HERE, "..", "src")]
import audit_dups_pool as P
import audit_dups_a4 as A4

ROOT = P.ROOT
_D = {}


def features(path):
    g = cv2.imread(os.path.join(ROOT, path), cv2.IMREAD_GRAYSCALE)
    s = 1024 / max(g.shape)
    g = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=500)
    out = []
    for im in (g, cv2.flip(g, 1)):
        kp, de = orb.detectAndCompute(im, None)
        pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
        out.append((pts, de if de is not None else np.zeros((0, 32), np.uint8)))
    return out


def score(fa, fb):

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    pa, da = fa[0]
    best = 0
    for pb, db in fb:
        if len(da) < 8 or len(db) < 8:
            continue
        m = bf.knnMatch(da, db, k=2)
        good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
        if len(good) < 8:
            continue
        src = pa[[g.queryIdx for g in good]]
        dst = pb[[g.trainIdx for g in good]]
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if mask is not None:
            best = max(best, int(mask.sum()))
    return best


def _init(feats):
    _D["f"] = feats


def _row(i):
    f = _D["f"]
    return i, [score(f[i], f[j]) for j in range(i + 1, len(f))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    imgs = [m for m in A4.image_sets() if m["set"] == "dme"]
    roles = P.pool_roles()
    with ProcessPoolExecutor(a.workers) as ex:
        feats = list(ex.map(features, [m["path"] for m in imgs], chunksize=8))
    n = len(imgs)
    Sc = np.zeros((n, n), np.int32)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(feats,)) as ex:
        for i, row in ex.map(_row, range(n), chunksize=4):
            Sc[i, i + 1:] = row
    Sc = np.maximum(Sc, Sc.T)
    src = np.array(["IDRiD" if "IDRiD" in m["id"] else "M1" for m in imgs])
    null = Sc[np.ix_(src == "IDRiD", src == "M1")]
    T = int(null.max())
    ctrl_dir = os.path.join(ROOT, "data", "audit", "pool_ctrl")
    ctrl = sorted(f for f in os.listdir(ctrl_dir) if f.startswith("deg_"))
    idx = {m["id"]: i for i, m in enumerate(imgs)}
    cs = [score(features(os.path.relpath(os.path.join(ctrl_dir, f), ROOT)), feats[idx[f[4:-4]]]) for f in ctrl]
    sensitive = len(ctrl) == 20 and min(cs) > T
    pairs = []
    for i, j in zip(*np.nonzero(np.triu(Sc, 1) > T)):
        if src[i] == src[j]:
            pairs.append(dict(a=imgs[i]["id"], b=imgs[j]["id"], inliers=int(Sc[i, j]), **{"class": P.classify(imgs[i]["id"], imgs[j]["id"], roles)}))
    frac = len({p["a"] for p in pairs} | {p["b"] for p in pairs}) / n
    usable = bool(sensitive and frac <= 0.10)
    with open(os.path.join(ROOT, "outputs_audit", "orb_pool_pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["a", "b", "class", "inliers"], lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(pairs, key=lambda p: -p["inliers"]))
    from collections import Counter
    rep = dict(images=n, null_pairs=int(null.size), T=T, null_quantiles={q: float(np.percentile(null, q)) for q in (50, 99, 99.99)},
               control_inliers=cs, sensitive=bool(sensitive), fraction_with_flagged_partner=frac, usable=usable,
               flagged_pairs=len(pairs), by_class=dict(Counter(p["class"] for p in pairs)))
    json.dump(rep, open(os.path.join(ROOT, "outputs_audit", "orb_pool.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
