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
import audit_dups_j3x as A1
import audit_duplicates as ad

ROOT = ad.ROOT
OUT_DIR = os.path.join(ad.DATA, "audit")


def image_sets():
    imgs = []
    with open(os.path.join(ad.DATA, "dme", "dme_process_list.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            imgs.append(dict(id=r["image_id"], set="dme", path=r["original"]))
    for name, folder, man, pre, prefix in (("su", "SusTech", "MANIFEST_SHA256_sustech_std.tsv", "originalImages/", "SU_"),
                                           ("fg", "FGADR", "MANIFEST_SHA256_fgadr_std.tsv", "Original_Images/", "FG_"),
                                           ("oe", "OEFI", "MANIFEST_SHA256_oefi_std.tsv", "EYE FUNDUS/", "OE_")):
        with open(os.path.join(ad.DATA, "external", folder, man), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="	"):
                if r["path"].startswith(pre) and r["path"].lower().endswith((".png", ".jpg")):
                    imgs.append(dict(id=prefix + os.path.splitext(os.path.basename(r["path"]))[0], set=name,
                                     path=f"data/external/{folder}/{r['path']}"))
    return imgs


def sha_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(os.path.join(ROOT, path), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def exact_pairs(imgs, workers=4):

    with ProcessPoolExecutor(workers) as ex:
        hs = list(ex.map(sha_file, [m["path"] for m in imgs], chunksize=16))
    by_hash = {}
    for i, hh in enumerate(hs):
        by_hash.setdefault(hh, []).append(i)
    out = []
    for grp in by_hash.values():
        for a in range(len(grp)):
            for b in range(a + 1, len(grp)):
                out.append((grp[a], grp[b]))
    return out


def main():
    ap = argparse.ArgumentParser(description="AUD-6: SUSTech-SYSU duplicate audit")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-k-mirror", type=int, default=10)
    ap.add_argument("--controls", type=int, default=20)
    ap.add_argument("--summary", default=os.path.join(ROOT, "outputs_audit", "j3x_dups_a6.json"))
    a = ap.parse_args()
    imgs_all = image_sets()
    exact = [(i, j) for i, j in exact_pairs(imgs_all, a.workers) if "su" in (imgs_all[i]["set"], imgs_all[j]["set"])]
    imgs = [m for m in imgs_all if m["set"] in ("dme", "su")]
    print(f"exact byte duplicates: {len(exact)} pairs", flush=True)
    os.makedirs(os.path.join(OUT_DIR, "a6_ctrl"), exist_ok=True)
    rng = np.random.default_rng(2026)
    by = lambda s: [i for i, m in enumerate(imgs) if m["set"] == s]
    n_real, ctrl = len(imgs), []
    from j3x.a4 import gradable
    for s in ("su",):
        cand = [i for i in by(s) if gradable(ROOT, imgs[i]["id"], "sustech")]
        if len(cand) < a.controls:
            raise SystemExit(f"ABORT: {s}: only {len(cand)} gradable photographs (VascX readings copied back?)")
        for i in sorted(rng.choice(cand, a.controls, replace=False).tolist()):
            dst = os.path.relpath(os.path.join(OUT_DIR, "a6_ctrl"), ROOT).replace(os.sep, "/") + f"/deg_{imgs[i]['id']}.jpg"
            if not os.path.exists(os.path.join(ROOT, dst)):
                A1.degrade(imgs[i]["path"], dst)
            imgs.append(dict(id=f"CTRL_deg_{imgs[i]['id']}", set="control", path=dst, of=i, kind="deg"))
            ctrl.append(len(imgs) - 1)
    with ProcessPoolExecutor(a.workers) as ex:
        th = list(ad.progress(ex.map(ad._thumbs, [m["path"] for m in imgs], chunksize=8), total=len(imgs), desc="thumbnails", unit="img"))
    bad = [imgs[i]["path"] for i, t in enumerate(th) if isinstance(t, str)]
    if bad:
        raise SystemExit(f"ABORT: {len(bad)} unreadable images, e.g. {bad[:3]}")
    t384 = os.path.join(OUT_DIR, "a6_thumbs384g.npy")
    np.save(t384, np.stack([t[1] for t in th]))
    v = np.stack([ad.vec(t[0]) for t in th])
    vm = np.stack([ad.vec(t[0][:, ::-1]) for t in th])
    dme, su = by("dme"), by("su")
    plumb = sorted(rng.choice(dme, a.controls, replace=False).tolist())
    jobs, sims = [], {}
    for q, r, skip in [(su, dme, False), (su, su, True)]:
        for mirror, k, qv in ((False, a.top_k, v), (True, a.top_k_mirror, vm)):
            j, s = A1.top_pairs(qv[q], v[r], k, q, r, mirror, skip)
            jobs += j
            sims.update(s)
    for i in ctrl:
        ref = by(imgs[imgs[i]["of"]]["set"])
        j, s = A1.top_pairs(v[[i]], v[ref], a.top_k, [i], ref, False)
        jobs += j
        sims.update(s)
    j, s = A1.top_pairs(v[plumb], v[dme], a.top_k, plumb, dme, False)
    jobs += [x + ("plumb",) for x in j]
    sims.update({k + ("plumb",): val for k, val in s.items()})
    jobs = list(dict.fromkeys(jobs))
    print(f"{len(jobs)} candidate pairs ({n_real} images, {len(ctrl)} controls, {len(plumb)} plumbing)", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=A1._init, initargs=(t384,)) as ex:
        inl = list(ad.progress(ex.map(A1._verify, [x[:3] for x in jobs], chunksize=64), total=len(jobs), desc="SIFT verify", unit="pair"))
    rows = []
    for job, (m, cells) in zip(jobs, inl):
        if m < ad.REVIEW_MIN and sims[job] < A1.SEARCH_TO_VESSEL:
            continue
        q, d, mirror = job[:3]
        rows.append(dict(query_id=imgs[q]["id"], query_split=imgs[q]["set"], train_id=imgs[d]["id"], train_split=imgs[d]["set"],
                         sim32=sims[job], mirrored=int(mirror), inplace_matches=int(m), cells=int(cells),
                         query_path=imgs[q]["path"], train_path=imgs[d]["path"], plumbing=int(len(job) == 4),
                         of=imgs[imgs[q]["of"]]["id"] if "of" in imgs[q] else ""))
    rows = ad.decide(rows, a.workers) if rows else []
    flagged = lambda r: r["decision"] in ("DUPLICATE", "REVIEW")
    ctrl_found = {r["query_id"] for r in rows if r["query_split"] == "control" and r["train_id"] == r["of"] and flagged(r)}
    plumb_found = {r["query_id"] for r in rows if r["plumbing"] and r["query_id"] == r["train_id"] and flagged(r)}
    real = [r for r in rows if r["query_split"] != "control" and not r["plumbing"]]
    for a_, b_ in exact:
        q, d = (a_, b_) if imgs_all[a_]["set"] == "su" else (b_, a_)
        real.append(dict(query_id=imgs_all[q]["id"], query_split=imgs_all[q]["set"], train_id=imgs_all[d]["id"], train_split=imgs_all[d]["set"],
                         sim32=1.0, mirrored=0, inplace_matches=-1, cells=-1, vessel_corr=1.0, decision="DUPLICATE",
                         query_path=imgs_all[q]["path"], train_path=imgs_all[d]["path"], exact=1))
    with open(os.path.join(ROOT, "outputs_audit", "j3x_dups_a6_controls.csv"), "w", newline="", encoding="utf-8") as f:
        crow = [r for r in rows if r["query_split"] == "control" or r["plumbing"]]
        w = csv.DictWriter(f, ["query_id", "train_id", "sim32", "inplace_matches", "vessel_corr", "decision", "plumbing", "of"],
                           extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(crow)
    for r in real:
        q, d = r["query_split"], r["train_split"]
        r["verdict"] = "EXCLUDE_A6" if q == "su" and d == "dme" and flagged(r) else f"LIST {q}~{d}"
    cols = ["query_id", "query_split", "train_id", "train_split", "sim32", "mirrored", "inplace_matches", "cells", "vessel_corr",
            "decision", "verdict", "query_path", "train_path"]
    with open(os.path.join(OUT_DIR, "j3x_dups_a6.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(real, key=lambda r: (r["verdict"], r["decision"] != "DUPLICATE", -float(r["vessel_corr"]))))
    excl = sorted({(r["query_id"], r["query_split"], r["train_id"], r["train_split"], r["decision"]) for r in real if r["verdict"] == "EXCLUDE_A6"})
    summary = dict(images={s: len(by(s)) for s in ("dme", "su")}, candidate_pairs=len(jobs),
                   controls=f"{len(ctrl_found)}/{len(ctrl)}", plumbing=f"{len(plumb_found)}/{len(plumb)}",
                   pairs=dict(Counter(f"{r['decision']} {r['query_split']}~{r['train_split']}" for r in real)),
                   excluded_images={"su": len({e[0] for e in excl if e[1] == "su"})},
                   exact_byte_pairs=len(exact), rule="v3 (controls from gradable photographs; exact byte check over all)")
    os.makedirs(os.path.dirname(a.summary), exist_ok=True)
    json.dump(summary, open(a.summary, "w", encoding="utf-8"), indent=1)
    print(json.dumps(summary, indent=1))
    if len(ctrl_found) < len(ctrl) or len(plumb_found) < len(plumb):
        raise SystemExit(f"ABORT: controls failed ({summary['controls']}, plumbing {summary['plumbing']}); no exclusion list")
    with open(os.path.join(OUT_DIR, "j3x_exclude_a6.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "set", "duplicate_of", "duplicate_set", "decision"])
        w.writerows(excl)


if __name__ == "__main__":
    from zovnet.runlog import run_main
    run_main(main, "audit_dups_a6")
