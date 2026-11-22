import argparse
import csv
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "data")
T = 128
VERIFY_SIZE = 384
THUMB_VERSION = "circle-v2"
DUP_MIN, DUP_CELLS, REVIEW_MIN = 20, 12, 12
STRONG_MIN, STRONG_CELLS = 60, 20
VESSEL_DUP, VESSEL_REVIEW = 0.45, 0.30
TRAIN_SIDE = {"train", "id_dev"}
TEST_SIDE = {"id_test", "ood_test", "mfiddr_test", "mfiddr2_test"}


def thumb(path, size=T, green=False):


    from scipy.ndimage import gaussian_filter
    from skimage.io import imread
    from skimage.transform import SimilarityTransform, warp

    from zovnet.j1_geometry import _fov_circle

    rgb = imread(os.path.join(ROOT, path))[..., :3]
    g = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    pick = rgb[..., 1].astype(np.float32) if green else g
    k = max(1, int(np.ceil(max(g.shape) / 1024)))
    if k > 1:
        h, w = (g.shape[0] // k) * k, (g.shape[1] // k) * k
        g = g[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
        pick = pick[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3)) if green else g
    try:
        cx, cy, r = _fov_circle(g > 20)
    except Exception:
        ys, xs = np.nonzero(g > 5)
        cx, cy, r = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, max(np.ptp(xs), np.ptp(ys)) / 2
    s = (60.0 / 128 * size) / r
    c = (size - 1) / 2
    pick = gaussian_filter(pick, max(0.0, (1 / s - 1) / 2))
    inv = SimilarityTransform(scale=1 / s, translation=(cx - c / s, cy - c / s))
    return np.clip(warp(pick, inv, output_shape=(size, size), order=1, preserve_range=True), 0, 255).astype(np.uint8)


def sift_inliers(ta, tb, max_shift=8.0):


    import cv2

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(nfeatures=1500)
    kd = []
    for t in (ta, tb):
        m = cv2.erode((t > 5).astype(np.uint8), np.ones((9, 9), np.uint8))
        kd.append(sift.detectAndCompute(clahe.apply(np.ascontiguousarray(t)), m))
    (ka, da), (kb, db) = kd
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return 0, 0
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.8 * n.distance]
    if not good:
        return 0, 0
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    ok = np.hypot(*(pa - pb).T) < max_shift
    cells = len({(int(x // 48), int(y // 48)) for x, y in pa[ok]})
    return int(ok.sum()), cells


def vessel_corr(ta, tb):


    import cv2
    from scipy.ndimage import binary_erosion

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    vs, ms = [], []
    for t in (ta, tb):
        t = np.ascontiguousarray(t)
        vs.append(cv2.morphologyEx(clahe.apply(t).astype(np.float32), cv2.MORPH_BLACKHAT, k))
        ms.append(binary_erosion(t > 5, iterations=15))
    m = ms[0] & ms[1]
    x, y = vs[0][m], vs[1][m]
    if x.size < 2000 or x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


_YY, _XX = np.mgrid[:T, :T]
DISC = np.hypot(_XX - 63.5, _YY - 63.5) <= 52


def inner(t, margin=4):

    from scipy.ndimage import binary_erosion

    return DISC & binary_erosion(t > 5, iterations=margin)


def bandpass(t, s1=1.0, s2=4.0):

    from scipy.ndimage import gaussian_filter

    x = t.astype(np.float32)
    return (gaussian_filter(x, s1) - gaussian_filter(x, s2)) * (t > 5)


def vec(t):

    b = np.where(inner(t), bandpass(t, 1.5, 6.0), 0).astype(np.float32).reshape(32, 4, 32, 4).mean(axis=(1, 3)).ravel()
    b -= b.mean()
    return b / max(float(np.linalg.norm(b)), 1e-6)


def _thumbs(path):
    try:
        return thumb(path), thumb(path, VERIFY_SIZE, green=True)
    except Exception as e:
        return str(e)


_V = None


def _init_verify(path, shape):
    global _V
    _V = np.load(path, mmap_mode="r") if shape is None else np.memmap(path, np.uint8, "r", shape=shape)


def _verify(job):
    q, d, mirror = job
    tq = _V[q][:, ::-1] if mirror else _V[q]
    return sift_inliers(np.ascontiguousarray(tq), _V[d])


def _vessel_job(job):
    path_q, path_d, mirror = job
    tq = thumb(path_q, VERIFY_SIZE, green=True)
    return vessel_corr(tq[:, ::-1] if mirror else tq, thumb(path_d, VERIFY_SIZE, green=True))


def progress(*args, **kw):
    from zovnet.runlog import progress as p

    return p(*args, **kw)


def decide(rows, workers):

    with ProcessPoolExecutor(workers) as ex:
        vc = list(progress(ex.map(_vessel_job, [(r["query_path"], r["train_path"], str(r["mirrored"]) == "1")
                                                for r in rows], chunksize=4), total=len(rows), desc="vessel check",
                           unit="pair"))
    out = []
    for r, v in zip(rows, vc):
        m, cells = int(r["inplace_matches"]), int(r["cells"])
        strong = m >= STRONG_MIN and cells >= STRONG_CELLS
        sift_dup = m >= DUP_MIN and cells >= DUP_CELLS
        if strong or (sift_dup and v >= VESSEL_DUP):
            d = "DUPLICATE"
        elif sift_dup or v >= VESSEL_REVIEW:
            d = "REVIEW"
        else:
            continue
        out.append({**r, "vessel_corr": round(v, 3), "decision": d})
    return out


def report(rows, ctrl_ids, out):
    cols = ["query_id", "query_split", "train_id", "train_split", "sim32", "mirrored", "inplace_matches", "cells",
            "vessel_corr", "decision", "verdict", "query_path", "train_path"]
    rows = sorted(rows, key=lambda r: (r["decision"] != "DUPLICATE", -float(r["vessel_corr"])))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    found = {r["query_id"] for r in rows if r["verdict"] == "CONTROL" and r["decision"] == "DUPLICATE"
             and r["query_id"] == "CTRL_" + r["train_id"]}
    for src in ("FGADR", "IDRiD"):
        ids_src = [i for i in ctrl_ids if i.split("_")[1] == src]
        if ids_src:
            miss = [i for i in ids_src if i not in found]
            print(f"POSITIVE CONTROLS {src}: original file found as DUPLICATE of its J1 copy in "
                  f"{len(ids_src) - len(miss)}/{len(ids_src)}" + (f"; missed {miss[:6]}" if miss else ""))
    real = [r for r in rows if r["verdict"] != "CONTROL"]
    c = Counter((r["decision"], r["verdict"]) for r in real)
    print(f"result: {dict(c) or 'no duplicate and nothing to review'} -> {os.path.relpath(out, ROOT)}")
    for key in ("LEAK", "T2T3_RISK"):
        q = {r["query_id"] for r in real if r["verdict"] == key and r["decision"] == "DUPLICATE"}
        q_rev = {r["query_id"] for r in real if r["verdict"] == key and r["decision"] == "REVIEW"} - q
        print(f"  {key}: {len(q)} query images with a confirmed duplicate, {len(q_rev)} more to review")
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--top-k", type=int, default=20, help="training neighbours verified per query")
    ap.add_argument("--top-k-mirror", type=int, default=10, help="... for the mirrored query")
    ap.add_argument("--limit", type=int, default=0, help="smoke: random N images only")
    ap.add_argument("--rescore", action="store_true",
                    help="only re-apply the decision (incl. vessel check) to data/audit/duplicates_sift.csv")
    ap.add_argument("--controls", type=int, default=100,
                    help="positive controls: N FGADR + N IDRiD ORIGINAL files (data/external) whose J1 copy is on the "
                         "training side, added as queries; the audit must find each one (skipped if absent)")
    a = ap.parse_args()
    out_dir = os.path.join(DATA, "audit")
    if a.rescore:
        with open(os.path.join(out_dir, "duplicates_sift.csv"), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ctrl = open(os.path.join(out_dir, "controls.txt"), encoding="utf-8").read().split()
        c = report(decide(rows, a.workers), ctrl, os.path.join(out_dir, "duplicates.csv"))
        sys.exit(1 if c[("DUPLICATE", "LEAK")] else 0)

    with open(os.path.join(DATA, "j1_images.csv"), newline="", encoding="utf-8") as f:
        items = [(r["image_id"], r["image_path"], r["split"], r["source"]) for r in csv.DictReader(f)]
    known = {i for i, *_ in items}
    pl = os.path.join(DATA, "provider_lists", "j1.csv")
    if os.path.exists(pl):
        with open(pl, newline="", encoding="utf-8") as f:
            items += [(r["image_id"], r["image_path"], "annot_only", r["image_id"].split("_")[0])
                      for r in csv.DictReader(f) if r["image_id"] not in known]
    if a.limit:
        rng = np.random.default_rng(0)
        items = [items[k] for k in sorted(rng.choice(len(items), a.limit, replace=False))]
    if a.controls:
        for name in ("fgadr_lesions.csv", "idrid_landmarks.csv"):
            p = os.path.join(DATA, "annotations", name)
            if not os.path.exists(p):
                continue
            with open(p, newline="", encoding="utf-8") as f:
                ok = [r for r in csv.DictReader(f) if r["status"] == "ok" and r["split"] in TRAIN_SIDE
                      and os.path.exists(os.path.join(ROOT, r["original"]))]
            in_items = {i for i, *_ in items}
            ok = [r for r in ok if r["image_id"] in in_items][: a.controls]
            items += [("CTRL_" + r["image_id"], r["original"], "control", r["image_id"].split("_")[0]) for r in ok]
    n = len(items)
    print(f"{n} images: {dict(Counter(s for _, _, s, _ in items))}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "controls.txt"), "w", encoding="utf-8").write(
        "\n".join(i for i, _, s, _ in items if s == "control"))
    tag = f"{THUMB_VERSION}_n{n}" + (f"_lim{a.limit}" if a.limit else "")
    f128, f384 = os.path.join(out_dir, f"thumbs128_{tag}.npy"), os.path.join(out_dir, f"thumbs384g_{tag}.u8")
    fids = os.path.join(out_dir, f"thumbs_{tag}_ids.txt")
    ids = [i for i, *_ in items]
    if os.path.exists(fids) and open(fids, encoding="utf-8").read().split("\n") == ids:
        thumbs = np.load(f128)
        print("thumbnails from cache", flush=True)
    else:
        thumbs = np.zeros((n, T, T), np.uint8)
        big = np.memmap(f384, np.uint8, "w+", shape=(n, VERIFY_SIZE, VERIFY_SIZE))
        bad = []
        with ProcessPoolExecutor(a.workers) as ex:
            res = ex.map(_thumbs, [p for _, p, _, _ in items], chunksize=16)
            for k, t in enumerate(progress(res, total=n, desc="thumbnails", unit="img")):
                if isinstance(t, str):
                    bad.append((ids[k], t))
                else:
                    thumbs[k], big[k] = t
        big.flush()
        del big
        if bad:
            print(f"WARNING: {len(bad)} unreadable images, e.g. {bad[:2]}")
        np.save(f128, thumbs)
        open(fids, "w", encoding="utf-8").write("\n".join(ids))

    side = np.array(["train" if s in TRAIN_SIDE else "test" if s in TEST_SIDE else s for _, _, s, _ in items])
    q_idx, d_idx = np.nonzero(side != "train")[0], np.nonzero(side == "train")[0]
    v = np.stack([vec(t) for t in thumbs])
    vm = np.stack([vec(t[:, ::-1]) for t in thumbs[q_idx]])
    vd = v[d_idx]
    jobs, sims = [], {}
    for qv, k, mirror in ((v[q_idx], a.top_k, False), (vm, a.top_k_mirror, True)):
        k = min(k, len(d_idx))
        for i0 in range(0, len(q_idx), 1024):
            sim = qv[i0:i0 + 1024] @ vd.T
            top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
            for r, row in enumerate(top):
                for c in row:
                    q, d = int(q_idx[i0 + r]), int(d_idx[c])
                    jobs.append((q, d, mirror))
                    sims[(q, d, mirror)] = round(float(sim[r, c]), 3)
    print(f"queries {len(q_idx)} (test side + annotation-only) x training side {len(d_idx)}: "
          f"{len(jobs)} candidate pairs to verify", flush=True)

    with ProcessPoolExecutor(a.workers, initializer=_init_verify,
                             initargs=(f384, (n, VERIFY_SIZE, VERIFY_SIZE))) as ex:
        inl = list(progress(ex.map(_verify, jobs, chunksize=64), total=len(jobs), desc="SIFT verify", unit="pair"))
    inl = np.array(inl)
    print(f"in-place SIFT matches over all candidates: median {np.median(inl[:, 0]):.0f}, "
          f"p99 {np.percentile(inl[:, 0], 99):.0f}, max {inl[:, 0].max()}")

    rows = []
    for (q, d, mirror), (m, cells) in zip(jobs, inl):
        if m < REVIEW_MIN:
            continue
        kind = {"test": "LEAK", "control": "CONTROL"}.get(side[q], "T2T3_RISK")
        rows.append(dict(query_id=items[q][0], query_split=items[q][2], train_id=items[d][0], train_split=items[d][2],
                         sim32=sims[(q, d, mirror)], mirrored=int(mirror), inplace_matches=int(m), cells=int(cells),
                         verdict=kind, query_path=items[q][1], train_path=items[d][1]))
    with open(os.path.join(out_dir, "duplicates_sift.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0].keys()) if rows else ["query_id"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} pairs with >= {REVIEW_MIN} in-place matches -> vessel check", flush=True)
    c = report(decide(rows, a.workers), [i for i, _, s, _ in items if s == "control"],
               os.path.join(out_dir, "duplicates.csv"))
    sys.exit(1 if c[("DUPLICATE", "LEAK")] else 0)


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from zovnet.runlog import run_main

    run_main(main, "audit_duplicates")
