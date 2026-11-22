import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
import r0_j2 as R

assert os.path.normcase(os.path.dirname(os.path.abspath(R.__file__))) == os.path.normcase(HERE)
OUT = os.path.join(ROOT, "outputs_r0", "teacher_pool.npz")


def build(rows, dets, mats):
    eye = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    ids, pts, scs, off = [], [], [], [0]
    for r in rows:
        if not r["role"].startswith("fold"):
            continue
        if r["image_id"] not in dets:
            raise SystemExit(f"ABORT: no detection record for {r['image_id']}")
        M = eye if r["rep"] < 0 else mats[(r["image_id"], r["rep"])]
        q, s = R.item_points(dets[r["image_id"]], M)
        ids.append(r["item_id"])
        pts.append(q.reshape(-1, 2))
        scs.append(np.asarray(s, np.float64))
        off.append(off[-1] + len(q))
    return (np.array(ids), np.array(off, np.int64), np.concatenate(pts) if pts else np.zeros((0, 2)),
            np.concatenate(scs) if scs else np.zeros(0))


def check(path, rows):

    from j3x.teacher import load_points
    T = load_points(path)
    ref = {r["item_id"]: float(r["r0"]) for r in csv.DictReader(open(os.path.join(ROOT, "outputs_r0", "r0_scores.csv"), encoding="utf-8"))}
    tm = R.rule_template(rows)
    bad = []
    for r in rows:
        if r["item_id"] in T:
            q, s = T[r["item_id"]]
            if abs(R.rule_score(q, s, R.lm_of(r, tm)) - ref[r["item_id"]]) > 1e-12:
                bad.append(r["item_id"])
    print(f"check: {len(T)} items, {len(bad)} differ from r0_scores.csv", bad[:3])
    return 0 if not bad and len(T) > 0 else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    rows = R.read_items(R.ITEMS)
    if a.check:
        return check(OUT, rows)
    if os.path.exists(OUT):
        raise SystemExit(f"ABORT: {OUT} exists")
    ids, off, pts, scs = build(rows, R.load_dets(R.POOL_DET, R.POOL_MAP), R.shift_matrices())
    np.savez(OUT, item_ids=ids, offsets=off, points=pts, scores=scs)
    print(f"{len(ids)} items, {len(pts)} Hard_EX points -> {OUT}")
    return check(OUT, rows)


if __name__ == "__main__":
    sys.exit(main())
