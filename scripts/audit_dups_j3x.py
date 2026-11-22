SEARCH_TO_VESSEL = 0.85
import argparse
import csv
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "src")]
import audit_duplicates as ad

ROOT = ad.ROOT
OUT_DIR = os.path.join(ad.DATA, "audit")
_A = {}


def _init(path):
    _A["t"] = np.load(path, mmap_mode="r")


def _verify(job):
    q, d, mirror = job
    tq = _A["t"][q][:, ::-1] if mirror else _A["t"][q]
    return ad.sift_inliers(np.ascontiguousarray(tq), np.ascontiguousarray(_A["t"][d]))


def degrade(src, dst):
    from PIL import Image
    with Image.open(os.path.join(ROOT, src)) as im:
        w, h = im.size
        im = im.convert("RGB").crop((int(0.03 * w), int(0.03 * h), int(0.97 * w), int(0.97 * h)))
        im = im.resize((int(im.width * 0.6), int(im.height * 0.6)))
        im.save(os.path.join(ROOT, dst), quality=80)


def m2format(src, dst):
    from PIL import Image
    with Image.open(os.path.join(ROOT, src)) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((512, 512))
        im.save(os.path.join(ROOT, dst))


def image_sets():
    imgs = []
    with open(os.path.join(ad.DATA, "dme", "dme_process_list.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            imgs.append(dict(id=r["image_id"], set="dme", path=r["original"]))
    for name, folder, man in (("m2", "Messidor2", "MANIFEST_SHA256_messidor2.tsv"), ("rf", "RFMiD", "MANIFEST_SHA256_rfmid.tsv")):
        with open(os.path.join(ad.DATA, "external", folder, man), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if not r["path"].startswith("images/"):
                    continue
                p = f"data/external/{folder}/{r['path']}"
                if name == "m2":
                    imgs.append(dict(id="M2_" + os.path.splitext(os.path.basename(p))[0], set="m2", path=p))
                else:
                    split = r["path"].split("/")[1]
                    sid = {"train": "tr", "val": "va", "test": "te"}[split]
                    imgs.append(dict(id=f"RFMiD_{sid}_{int(os.path.splitext(os.path.basename(p))[0])}",
                                     set="rf_te" if split == "test" else "rf_trva", path=p))
    return imgs


def top_pairs(qv, rv, k, qidx, ridx, mirror, skip_self=False):
    jobs, sims = [], {}
    k = min(k, len(ridx))
    for s in range(0, len(qidx), 256):
        sim = qv[s:s + 256] @ rv.T
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        for r, row in enumerate(top):
            for c in row:
                if skip_self and qidx[s + r] == ridx[c]:
                    continue
                key = (qidx[s + r], ridx[c], mirror)
                jobs.append(key)
                sims[key] = round(float(sim[r, c]), 3)
    return jobs, sims


def main():
    ap = argparse.ArgumentParser(description="AUD-1..3: J3X content-level duplicate audit")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-k-mirror", type=int, default=10)
    ap.add_argument("--controls", type=int, default=20)
    ap.add_argument("--summary", default=os.path.join(ROOT, "outputs_audit", "j3x_dups_summary.json"))
    ap.add_argument("--smoke", type=int, default=0, help="N images per set, outputs under data/audit/smoke_j3x (never used)")
    a = ap.parse_args()
    global OUT_DIR
    imgs = image_sets()
    if a.smoke:
        OUT_DIR = os.path.join(ad.DATA, "audit", "smoke_j3x")
        a.summary = os.path.join(OUT_DIR, "summary.json")
        keep = []
        for s in ("dme", "m2", "rf_trva", "rf_te"):
            keep += [m for m in imgs if m["set"] == s][: a.smoke]
        imgs = keep
    os.makedirs(os.path.join(OUT_DIR, "j3x_ctrl"), exist_ok=True)
    rng = np.random.default_rng(2026)
    by = lambda s: [i for i, m in enumerate(imgs) if m["set"] == s]
    n_real = len(imgs)
    ctrl = []
    for s, fn, tag in (("m2", degrade, "deg"), ("rf_te", degrade, "deg"), ("dme_m1", m2format, "m2f")):
        pool = [i for i in by("dme") if imgs[i]["id"].startswith("DME_M1_")] if s == "dme_m1" else by(s)
        for i in sorted(rng.choice(pool, a.controls, replace=False).tolist()):
            dst = os.path.relpath(os.path.join(OUT_DIR, "j3x_ctrl"), ROOT).replace(os.sep, "/") + f"/{tag}_{imgs[i]['id']}.{'jpg' if fn is degrade else 'png'}"
            if not os.path.exists(os.path.join(ROOT, dst)):
                fn(imgs[i]["path"], dst)
            imgs.append(dict(id=f"CTRL_{tag}_{imgs[i]['id']}", set="control", path=dst, of=i, kind=tag))
            ctrl.append(len(imgs) - 1)
    with ProcessPoolExecutor(a.workers) as ex:
        th = list(ad.progress(ex.map(ad._thumbs, [m["path"] for m in imgs], chunksize=8), total=len(imgs), desc="thumbnails", unit="img"))
    bad = [imgs[i]["path"] for i, t in enumerate(th) if isinstance(t, str)]
    if bad:
        raise SystemExit(f"ABORT: {len(bad)} unreadable images, e.g. {bad[:3]}")
    t384 = os.path.join(OUT_DIR, "j3x_thumbs384g.npy")
    np.save(t384, np.stack([t[1] for t in th]))
    v = np.stack([ad.vec(t[0]) for t in th])
    vm = np.stack([ad.vec(t[0][:, ::-1]) for t in th])
    dme, m2, rf_trva, rf_te = by("dme"), by("m2"), by("rf_trva"), by("rf_te")
    rf = rf_trva + rf_te
    plumb = sorted(rng.choice(dme, a.controls, replace=False).tolist())
    jobs, sims = [], {}
    searches = [(m2, dme, False), (rf, dme, False), (rf_te, rf_trva, False), (m2, rf, False), (m2, m2, True)]
    for q, r, skip in searches:
        for mirror, k, qv in ((False, a.top_k, v), (True, a.top_k_mirror, vm)):
            j, s = top_pairs(qv[q], v[r], k, q, r, mirror, skip)
            jobs += j
            sims.update(s)
    for i in ctrl:
        ref = {"deg": by(imgs[imgs[i]["of"]]["set"]), "m2f": dme}[imgs[i]["kind"]]
        j, s = top_pairs(v[[i]], v[ref], a.top_k, [i], ref, False)
        jobs += j
        sims.update(s)
    j, s = top_pairs(v[plumb], v[dme], a.top_k, plumb, dme, False)
    jobs += [x + ("plumb",) for x in j]
    sims.update({k + ("plumb",): val for k, val in s.items()})
    jobs = list(dict.fromkeys(jobs))
    print(f"{len(jobs)} candidate pairs ({n_real} images, {len(ctrl)} controls, {len(plumb)} plumbing)", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(t384,)) as ex:
        inl = list(ad.progress(ex.map(_verify, [x[:3] for x in jobs], chunksize=64), total=len(jobs), desc="SIFT verify", unit="pair"))
    rows = []
    for job, (m, cells) in zip(jobs, inl):
        if m < ad.REVIEW_MIN and sims[job] < SEARCH_TO_VESSEL:
            continue
        q, d, mirror = job[:3]
        rows.append(dict(query_id=imgs[q]["id"], query_split=imgs[q]["set"], train_id=imgs[d]["id"], train_split=imgs[d]["set"],
                         sim32=sims[job], mirrored=int(mirror), inplace_matches=int(m), cells=int(cells),
                         query_path=imgs[q]["path"], train_path=imgs[d]["path"], plumbing=int(len(job) == 4),
                         of=imgs[imgs[q]["of"]]["id"] if "of" in imgs[q] else ""))
    print(f"{len(rows)} pairs with >= {ad.REVIEW_MIN} in-place matches -> vessel check", flush=True)
    rows = ad.decide(rows, a.workers) if rows else []
    flagged = lambda r: r["decision"] in ("DUPLICATE", "REVIEW")
    ctrl_found = {r["query_id"] for r in rows if r["query_split"] == "control" and r["train_id"] == r["of"] and flagged(r)}
    plumb_found = {r["query_id"] for r in rows if r["plumbing"] and r["query_id"] == r["train_id"] and flagged(r)}
    real = [r for r in rows if r["query_split"] != "control" and not r["plumbing"]]
    for r in real:
        q, d = r["query_split"], r["train_split"]
        excl = (q == "m2" and d == "dme") or (q == "rf_te" and d in ("rf_trva", "dme"))
        r["verdict"] = "EXCLUDE_EXTERNAL" if excl and flagged(r) else f"LIST {q}~{d}"
    cols = ["query_id", "query_split", "train_id", "train_split", "sim32", "mirrored", "inplace_matches", "cells", "vessel_corr",
            "decision", "verdict", "query_path", "train_path"]
    with open(os.path.join(OUT_DIR, "j3x_dups.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(real, key=lambda r: (r["verdict"], r["decision"] != "DUPLICATE", -float(r["vessel_corr"]))))
    n_ctrl = Counter(imgs[i]["kind"] for i in ctrl)
    found_kind = Counter(next(imgs[i]["kind"] for i in ctrl if imgs[i]["id"] == c) for c in ctrl_found)
    excl = sorted({(r["query_id"], r["query_split"], r["train_id"], r["train_split"], r["decision"]) for r in real
                   if r["verdict"] == "EXCLUDE_EXTERNAL"})
    summary = dict(images={s: len(by(s)) for s in ("dme", "m2", "rf_trva", "rf_te")}, candidate_pairs=len(jobs),
                   controls={k: f"{found_kind.get(k, 0)}/{n}" for k, n in n_ctrl.items()},
                   plumbing=f"{len(plumb_found)}/{len(plumb)}",
                   pairs=dict(Counter(f"{r['decision']} {r['query_split']}~{r['train_split']}" for r in real)),
                   excluded_images={s: len({e[0] for e in excl if e[1] == s}) for s in ("m2", "rf_te")})
    os.makedirs(os.path.dirname(a.summary), exist_ok=True)
    json.dump(summary, open(a.summary, "w", encoding="utf-8"), indent=1)
    print(json.dumps(summary, indent=1))
    if len(ctrl_found) < len(ctrl) or len(plumb_found) < len(plumb):
        raise SystemExit(f"ABORT: controls failed ({summary['controls']}, plumbing {summary['plumbing']}); no exclusion list")
    with open(os.path.join(OUT_DIR, "j3x_exclude_external.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "set", "duplicate_of", "duplicate_set", "decision"])
        w.writerows(excl)


if __name__ == "__main__":
    from zovnet.runlog import run_main
    run_main(main, "audit_dups_j3x")
