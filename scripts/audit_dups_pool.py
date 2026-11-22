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
import audit_dups_a4 as A4
import audit_dups_j3x as A1
import audit_duplicates as ad

ROOT = ad.ROOT
OUT_DIR = os.path.join(ad.DATA, "audit")


def pool_roles():
    with open(os.path.join(ad.DATA, "dme", "j3x_items.csv"), newline="", encoding="utf-8") as f:
        return {r["image_id"]: (r["role"], int(r["fold"])) for r in csv.DictReader(f) if int(r["rep"]) < 0}


def classify(a, b, roles):
    ra, rb = roles.get(a), roles.get(b)
    if ra is None or rb is None:
        return "OTHER"
    if "external_test" in (ra[0], rb[0]):
        return "TRAIN_TEST" if (ra[0].startswith("fold") or rb[0].startswith("fold")) else "OTHER"
    if ra[0].startswith("fold") and rb[0].startswith("fold"):
        return "SAME_FOLD" if ra[1] == rb[1] else "CROSS_FOLD"
    return "OTHER"


def main():
    ap = argparse.ArgumentParser(description="AUD-5: duplicates within the A1 DME pool")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-k-mirror", type=int, default=10)
    ap.add_argument("--controls", type=int, default=20)
    a = ap.parse_args()
    imgs = [m for m in A4.image_sets() if m["set"] == "dme"]
    roles = pool_roles()
    exact = A4.exact_pairs(imgs, a.workers)
    rng = np.random.default_rng(2026)
    n_real, ctrl = len(imgs), []
    os.makedirs(os.path.join(OUT_DIR, "pool_ctrl"), exist_ok=True)
    for i in sorted(rng.choice(n_real, a.controls, replace=False).tolist()):
        dst = os.path.relpath(os.path.join(OUT_DIR, "pool_ctrl"), ROOT).replace(os.sep, "/") + f"/deg_{imgs[i]['id']}.jpg"
        if not os.path.exists(os.path.join(ROOT, dst)):
            A1.degrade(imgs[i]["path"], dst)
        imgs.append(dict(id=f"CTRL_deg_{imgs[i]['id']}", set="control", path=dst, of=i))
        ctrl.append(len(imgs) - 1)
    with ProcessPoolExecutor(a.workers) as ex:
        th = list(ad.progress(ex.map(ad._thumbs, [m["path"] for m in imgs], chunksize=8), total=len(imgs), desc="thumbnails", unit="img"))
    bad = [imgs[i]["path"] for i, t in enumerate(th) if isinstance(t, str)]
    if bad:
        raise SystemExit(f"ABORT: {len(bad)} unreadable images, e.g. {bad[:3]}")
    t384 = os.path.join(OUT_DIR, "pool_thumbs384g.npy")
    np.save(t384, np.stack([t[1] for t in th]))
    v = np.stack([ad.vec(t[0]) for t in th])
    vm = np.stack([ad.vec(t[0][:, ::-1]) for t in th])
    dme = list(range(n_real))
    plumb = sorted(rng.choice(dme, a.controls, replace=False).tolist())
    jobs, sims = [], {}
    for mirror, k, qv in ((False, a.top_k, v), (True, a.top_k_mirror, vm)):
        j, s = A1.top_pairs(qv[dme], v[dme], k, dme, dme, mirror, True)
        jobs += j
        sims.update(s)
    for i in ctrl:
        j, s = A1.top_pairs(v[[i]], v[dme], a.top_k, [i], dme, False)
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
    cand = {}
    for r in rows:
        if r["query_split"] == "control" or r["plumbing"] or r["query_id"] == r["train_id"]:
            continue
        key = tuple(sorted((r["query_id"], r["train_id"])))
        cand.setdefault(key, dict(a=key[0], b=key[1], decision=r["decision"], sim32=r["sim32"], inplace_matches=r["inplace_matches"],
                                  vessel_corr=r.get("vessel_corr"), **{"class": classify(key[0], key[1], roles)}))
    ctrl_found = {r["query_id"] for r in rows if r["query_split"] == "control" and r["train_id"] == r["of"] and flagged(r)}
    plumb_found = {r["query_id"] for r in rows if r["plumbing"] and r["query_id"] == r["train_id"] and flagged(r)}
    pairs = {}
    for r in rows:
        if r["query_split"] == "control" or r["plumbing"] or not flagged(r) or r["query_id"] == r["train_id"]:
            continue
        key = tuple(sorted((r["query_id"], r["train_id"])))
        if key not in pairs or (r["decision"] == "DUPLICATE" and pairs[key]["decision"] != "DUPLICATE"):
            pairs[key] = dict(a=key[0], b=key[1], decision=r["decision"], sim32=r["sim32"], inplace_matches=r["inplace_matches"],
                              vessel_corr=r.get("vessel_corr"), exact=0)
    for x, y in exact:
        key = tuple(sorted((imgs[x]["id"], imgs[y]["id"])))
        pairs.setdefault(key, dict(a=key[0], b=key[1], decision="DUPLICATE", sim32=1.0, inplace_matches=-1, vessel_corr=1.0, exact=1))
        pairs[key]["exact"] = 1
    for p in pairs.values():
        p["class"] = classify(p["a"], p["b"], roles)
        p["role_a"], p["fold_a"] = roles.get(p["a"], ("?", -9))
        p["role_b"], p["fold_b"] = roles.get(p["b"], ("?", -9))
    summary = dict(images=n_real, candidate_pairs=len(jobs), controls=f"{len(ctrl_found)}/{len(ctrl)}",
                   plumbing=f"{len(plumb_found)}/{len(plumb)}", exact_pairs=len(exact), flagged_pairs=len(pairs),
                   by_class=dict(Counter(f"{p['class']} {p['decision']}{' exact' if p['exact'] else ''}" for p in pairs.values())))
    os.makedirs(os.path.join(ROOT, "outputs_audit"), exist_ok=True)
    json.dump(summary, open(os.path.join(ROOT, "outputs_audit", "j3x_dups_pool.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(summary, indent=1))
    if len(ctrl_found) < len(ctrl) or len(plumb_found) < len(plumb):
        raise SystemExit(f"ABORT: controls failed ({summary['controls']}, plumbing {summary['plumbing']}); no pair table")
    with open(os.path.join(OUT_DIR, "j3x_dups_pool_candidates.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["a", "b", "class", "decision", "sim32", "inplace_matches", "vessel_corr"], extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(cand.values(), key=lambda p: (p["class"], p["a"], p["b"])))
    cols = ["a", "b", "class", "decision", "exact", "sim32", "inplace_matches", "vessel_corr", "role_a", "fold_a", "role_b", "fold_b"]
    with open(os.path.join(OUT_DIR, "j3x_dups_pool.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(pairs.values(), key=lambda p: (p["class"], p["a"], p["b"])))


if __name__ == "__main__":
    from zovnet.runlog import run_main
    run_main(main, "audit_dups_pool")
