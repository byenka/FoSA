import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
OUT = os.path.join(ROOT, "outputs_r0")
POOL_DET = os.path.join(ROOT, "data", "detections_j2_dme", "dme_a22.npz")
POOL_MAP = os.path.join(ROOT, "data", "detections_j2_dme", "dme_a22_mapped.npz")
ITEMS = os.path.join(ROOT, "data", "dme", "j3x_items.csv")
ITEMS_EXT = os.path.join(ROOT, "data", "external", "j3x_items_external.csv")
DRAWS = os.path.join(ROOT, "data", "dme", "shift_draws_v1.csv")
HARD_EX, DME_EDGE, IMG = 3, 0.333, 1024
J3_AUC = dict(orig=0.9283361911760704, shift=0.9226401628214317)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canon(lm, xy):
    from zovnet.frame import Landmarks, frame_from_landmarks
    fr = frame_from_landmarks(Landmarks(tuple(lm["od_xy"]), 0.2, tuple(lm["fovea_xy"])))
    return fr.apply(np.asarray(xy, float))


def rule_score(q, s, lm):
    if len(q) == 0:
        return 0.0
    r = np.hypot(*canon(lm, q).T)
    inside = r <= DME_EDGE
    return float(np.asarray(s)[inside].max()) if inside.any() else 0.0


def side(lm):
    return bool(lm["od_xy"][0] < lm["fovea_xy"][0])


def rule_template(rows):

    acc = {False: [], True: []}
    for r in rows:
        if r["rep"] < 0 and r.get("lm_ok", 1):
            acc[side(r["lm"])].append(r["lm"])
    out = {s: dict(fovea_xy=list(np.mean([l["fovea_xy"] for l in v], 0)), od_xy=list(np.mean([l["od_xy"] for l in v], 0)))
           for s, v in acc.items() if v}
    for s in (False, True):
        if s not in out:
            out[s] = out[not s]
    return out


def lm_of(row, tm):

    return row["lm"] if row["lm_ok"] else tm[side(row["lm"])]


def load_dets(det_npz, map_npz):

    z, m = np.load(det_npz), np.load(map_npz)
    if list(z["image_ids"]) != list(m["image_ids"]) or str(m["source_npz_sha256"]) != sha(det_npz):
        raise SystemExit("ABORT: the mapped file does not belong to the export")
    ids, det_img = list(z["image_ids"]), z["det_image"]
    order = np.argsort(det_img, kind="stable")
    bounds = np.searchsorted(det_img[order], np.arange(len(ids) + 1))
    out = {}
    for k, iid in enumerate(ids):
        rows = order[bounds[k]:bounds[k + 1]]
        out[iid] = (m["det_cxy"][rows].astype(np.float64), z["det_score"][rows].astype(np.float64), z["det_label"][rows].astype(np.int8))
    return out


def item_points(det, M):

    cxy, s, lab = det
    keep = lab == HARD_EX
    q = cxy[keep] @ M[:, :2].T + M[:, 2]
    inside = (q >= 0).all(1) & (q < IMG).all(1)
    return q[inside], s[keep][inside]


def read_items(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["rep"], r["lm_ok"] = int(r["rep"]), int(r["lm_ok"])
            r["lm"] = dict(fovea_xy=[float(r["fovea_x"]), float(r["fovea_y"])], od_xy=[float(r["od_x"]), float(r["od_y"])])
            rows.append(r)
    return rows


def shift_matrices():
    out = {}
    with open(DRAWS, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["image_id"], int(r["rep"]))] = np.array([[float(r["m00"]), float(r["m01"]), float(r["m02"])],
                                                           [float(r["m10"]), float(r["m11"]), float(r["m12"])]])
    return out


def scores_for(rows, dets, mats=None):
    tm = rule_template(rows)
    eye = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    out = []
    for r in rows:
        if r["image_id"] not in dets:
            continue
        M = eye if r["rep"] < 0 else mats[(r["image_id"], r["rep"])]
        q, s = item_points(dets[r["image_id"]], M)
        out.append((r["item_id"], r["image_id"], r["rep"], r["set"], rule_score(q, s, lm_of(r, tm))))
    return out


def ext_list(set_name):
    from prepare_external import image_list
    _, items = image_list(set_name)
    return [(i["image_id"], os.path.relpath(i["path"], ROOT).replace("\\", "/")) for i in items]


def cmd_export(a):
    import torch
    from torch.utils.data import DataLoader
    import a16_detector as A
    npz = os.path.join(OUT, "detections", f"{a.set}.npz")
    if os.path.exists(npz):
        raise SystemExit(f"ABORT: {npz} exists (the export runs once)")
    if not A.sentinel_ok(a.sentinel, sha(os.path.abspath(A.__file__))):
        raise SystemExit("ABORT: no passed sentinel of a16_detector.py (run: python scripts/a16_detector.py sentinel)")
    lst = ext_list(a.set)
    if a.limit:
        lst = lst[: a.limit]
    model, _ = A.build_detector(detections_per_img=A.EXPORT_DETS, device=a.device)
    model.roi_heads.score_thresh = A.EXPORT_SCORE
    dl = DataLoader(A._Photos([p for _, p in lst]), batch_size=2, shuffle=False, num_workers=a.workers, collate_fn=list)
    d_img, d_lab, d_sco, d_box, areas, hw, k = [], [], [], [], [], [], 0
    with torch.no_grad():
        for batch in dl:
            for p, (_, area, shp) in zip(model([t.to(a.device) for t, _, _ in batch]), batch):
                keep = p["scores"] >= A.EXPORT_SCORE
                d_img.append(np.full(int(keep.sum()), k, np.int32))
                d_lab.append(p["labels"][keep].cpu().numpy().astype(np.int8))
                d_sco.append(p["scores"][keep].cpu().numpy().astype(np.float32))
                d_box.append(p["boxes"][keep].cpu().numpy().astype(np.float32).reshape(-1, 4))
                areas.append(area)
                hw.append(shp)
                k += 1
            if k % 200 < 2:
                print(f"{a.set}: {k}/{len(lst)}", flush=True)
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    np.savez_compressed(npz, image_ids=np.array([i for i, _ in lst]), image_paths=np.array([p for _, p in lst]),
                        det_image=np.concatenate(d_img), det_label=np.concatenate(d_lab), det_score=np.concatenate(d_sco),
                        det_box=np.concatenate(d_box).reshape(-1, 4), fov_area=np.array(areas, np.int64), hw=np.array(hw, np.int32))
    info = dict(set=a.set, photographs=len(lst), detections=int(sum(len(x) for x in d_img)), npz_sha256=sha(npz),
                checkpoint_sha256=A.CKPT_SHA, a16_script_sha256=sha(os.path.abspath(A.__file__)), limit=a.limit)
    json.dump(info, open(os.path.join(OUT, f"export_{a.set}.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(info))


def _map_one(job):
    from prepare_support import check
    from skimage.io import imread
    iid, orig, png, mask = job
    p, iou, corr = check(imread(orig), png, mask)
    p = {k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) and not isinstance(v, bool) else v) for k, v in p.items()}
    return iid, p, float(iou), float(corr)


def cmd_map(a):
    from concurrent.futures import ProcessPoolExecutor
    from zovnet.j1_geometry import map_points
    from prepare_external import SETS
    det = os.path.join(OUT, "detections", f"{a.set}.npz")
    out = os.path.join(OUT, "detections", f"{a.set}_mapped.npz")
    if os.path.exists(out):
        raise SystemExit(f"ABORT: {out} exists (the mapping runs once)")
    z = np.load(det)
    img_dir = os.path.join(ROOT, "data", SETS[a.set]["out"])
    ids, paths = list(z["image_ids"]), list(z["image_paths"])
    jobs = [(i, os.path.join(ROOT, p), os.path.join(img_dir, i + ".png"), os.path.join(img_dir, i + "_mask.png")) for i, p in zip(ids, paths)]
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for iid, p, iou, corr in ex.map(_map_one, jobs, chunksize=4):
            res[iid] = (p, iou, corr)
    det_img = z["det_image"]
    box_m = np.zeros((len(det_img), 4), np.float32)
    cxy = np.zeros((len(det_img), 2), np.float32)
    for k, iid in enumerate(ids):
        rows = np.flatnonzero(det_img == k)
        if len(rows):
            b = z["det_box"][rows].astype(float)
            p1, p2 = map_points(b[:, :2], res[iid][0]), map_points(b[:, 2:], res[iid][0])
            bm = np.concatenate([np.minimum(p1, p2), np.maximum(p1, p2)], 1)
            box_m[rows], cxy[rows] = bm, (bm[:, :2] + bm[:, 2:]) / 2
    iou = np.array([res[i][1] for i in ids])
    corr = np.array([res[i][2] for i in ids])
    np.savez_compressed(out, image_ids=np.array(ids), det_cxy=cxy, det_box_mapped=box_m, photo_fov_iou=iou, photo_img_corr=corr,
                        photo_kind=np.array([str(res[i][0].get("thresh")) for i in ids]), source_npz_sha256=np.array(sha(det)))
    rep = dict(set=a.set, photographs=len(ids), fov_iou_min=float(iou.min()), fov_iou_below_0_97=int((iou < 0.97).sum()),
               img_corr_min=float(corr.min()), img_corr_below_0_60=int((corr < 0.60).sum()), mapped_sha256=sha(out))
    json.dump(rep, open(os.path.join(OUT, f"map_{a.set}.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep))


def cmd_score(a):
    rows = read_items(ITEMS)
    res = scores_for(rows, load_dets(POOL_DET, POOL_MAP), shift_matrices())
    if os.path.exists(ITEMS_EXT):
        ext = read_items(ITEMS_EXT)
        for s in ("messidor2", "rfmid"):
            d, m = os.path.join(OUT, "detections", f"{s}.npz"), os.path.join(OUT, "detections", f"{s}_mapped.npz")
            if os.path.exists(d) and os.path.exists(m):
                res += scores_for([r for r in ext if r["set"] == s], load_dets(d, m))
            else:
                print(f"{s}: no mapped detections yet (server session A)")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "r0_scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item_id", "image_id", "rep", "set", "r0"])
        w.writerows([*r[:4], repr(float(r[4]))] for r in res)
    print(f"{len(res)} items -> outputs_r0/r0_scores.csv")


ITEMS_A4 = os.path.join(ROOT, "data", "external", "j3x_items_a4.csv")


def cmd_score_a4(a):


    ext = read_items(ITEMS_A4)
    res = []
    for s in ("fgadr", "oefi"):
        d, m = os.path.join(OUT, "detections", f"{s}.npz"), os.path.join(OUT, "detections", f"{s}_mapped.npz")
        if not (os.path.exists(d) and os.path.exists(m)):
            raise SystemExit(f"ABORT: {s}: no mapped detections (server session A4)")
        rows = [r for r in ext if r["set"] == s]
        part = scores_for(rows, load_dets(d, m))
        if len(part) != len(rows):
            raise SystemExit(f"ABORT: {s}: {len(rows) - len(part)} items without detections record")
        res += part
    out = os.path.join(OUT, "r0_scores_a4.csv")
    if os.path.exists(out):
        raise SystemExit(f"ABORT: {out} exists")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item_id", "image_id", "rep", "set", "r0"])
        w.writerows([*r[:4], repr(float(r[4]))] for r in res)
    print(f"{len(res)} items -> outputs_r0/r0_scores_a4.csv")


ITEMS_A6 = os.path.join(ROOT, "data", "external", "j3x_items_a6.csv")


def cmd_score_a6(a):

    rows = [r for r in read_items(ITEMS_A6) if r["set"] == "sustech"]
    d, m = os.path.join(OUT, "detections", "sustech.npz"), os.path.join(OUT, "detections", "sustech_mapped.npz")
    if not (os.path.exists(d) and os.path.exists(m)):
        raise SystemExit("ABORT: sustech: no mapped detections (server session A6)")
    res = scores_for(rows, load_dets(d, m))
    if len(res) != len(rows):
        raise SystemExit(f"ABORT: sustech: {len(rows) - len(res)} items without detections record")
    out = os.path.join(OUT, "r0_scores_a6.csv")
    if os.path.exists(out):
        raise SystemExit(f"ABORT: {out} exists")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item_id", "image_id", "rep", "set", "r0"])
        w.writerows([*r[:4], repr(float(r[4]))] for r in res)
    print(f"{len(res)} items -> outputs_r0/r0_scores_a6.csv")


def cmd_check_j3(a):

    from sklearn.metrics import roc_auc_score
    rows = [r for r in read_items(ITEMS)]
    res = {r[0]: r[4] for r in scores_for(rows, load_dets(POOL_DET, POOL_MAP), shift_matrices())}
    lab = {}
    with open(os.path.join(ROOT, "data", "dme", "dme_labels_pool.csv"), newline="", encoding="utf-8") as f:
        lab = {r["image_id"]: int(r["dme"]) for r in csv.DictReader(f)}
    out = {}
    for cond in ("orig", "shift"):
        it = [r for r in rows if r["role"].startswith("fold") and r["cond"] == cond and lab.get(r["image_id"], 0) >= 1]
        y = [int(lab[r["image_id"]] == 2) for r in it]
        s = [res[r["item_id"]] for r in it]
        out[cond] = dict(n=len(it), auc=roc_auc_score(y, s), j3=J3_AUC[cond])
        out[cond]["equal"] = bool(abs(out[cond]["auc"] - J3_AUC[cond]) < 1e-9)
        out[cond]["auc"] = float(out[cond]["auc"])
    print(json.dumps(out, indent=1))
    return 0 if all(v["equal"] for v in out.values()) else 1


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("export")
    e.add_argument("--set", required=True, choices=("messidor2", "rfmid", "fgadr", "oefi", "sustech"))
    e.add_argument("--device", default="cuda")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--sentinel", default=os.path.join(ROOT, "outputs_a16", "sentinel.json"))
    m = sp.add_parser("map")
    m.add_argument("--set", required=True, choices=("messidor2", "rfmid", "fgadr", "oefi", "sustech"))
    m.add_argument("--workers", type=int, default=16)
    sp.add_parser("score")
    sp.add_parser("score-a4")
    sp.add_parser("score-a6")
    sp.add_parser("check-j3")
    a = ap.parse_args()
    return {"export": cmd_export, "map": cmd_map, "score": cmd_score, "score-a4": cmd_score_a4, "score-a6": cmd_score_a6, "check-j3": cmd_check_j3}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
