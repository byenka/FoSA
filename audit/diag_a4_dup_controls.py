import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "scripts"), os.path.join(HERE, "..", "src")]
import audit_dups_a4 as A4
import audit_duplicates as ad


def main():
    imgs = A4.image_sets()
    rng = np.random.default_rng(2026)
    by = lambda s: [i for i, m in enumerate(imgs) if m["set"] == s]
    ctrl = []
    for s in ("fg", "oe"):
        for i in sorted(rng.choice(by(s), 20, replace=False).tolist()):
            dst = os.path.relpath(os.path.join(A4.OUT_DIR, "a4_ctrl"), A4.ROOT).replace(os.sep, "/") + f"/deg_{imgs[i]['id']}.jpg"
            imgs.append(dict(id=f"CTRL_deg_{imgs[i]['id']}", set="control", path=dst, of=i))
            ctrl.append(len(imgs) - 1)
    need = sorted(set(by("fg") + by("oe") + ctrl))
    with ProcessPoolExecutor(4) as ex:
        th = dict(zip(need, ad.progress(ex.map(ad._thumbs, [imgs[i]["path"] for i in need], chunksize=8), total=len(need), desc="thumbs")))
    v = {i: ad.vec(th[i][0]) for i in need}
    t384 = np.load(os.path.join(A4.OUT_DIR, "a4_thumbs384g.npy"), mmap_mode="r")
    out = []
    for c in ctrl:
        o = imgs[c]["of"]
        ref = by(imgs[o]["set"])
        sims = np.array([float(v[c] @ v[r]) for r in ref])
        order = np.argsort(-sims)
        rank = int(np.flatnonzero(np.array(ref)[order] == o)[0]) + 1
        assert np.allclose(t384[c], th[c][1]) and np.allclose(t384[o], th[o][1]), "run-1 thumbnails differ"
        m, cells = ad.sift_inliers(np.ascontiguousarray(t384[c]), np.ascontiguousarray(t384[o]))
        row = dict(control=imgs[c]["id"], original=imgs[o]["id"], rank_of_original=rank, sim=round(float(sims[ref.index(o)]), 3),
                   top1_sim=round(float(sims[order[0]]), 3), inplace_matches=int(m), cells=int(cells))
        if m >= ad.REVIEW_MIN or row["sim"] >= A4.A1.SEARCH_TO_VESSEL:
            d = ad.decide([dict(query_id=imgs[c]["id"], query_split="control", train_id=imgs[o]["id"], train_split=imgs[o]["set"],
                                sim32=row["sim"], mirrored=0, inplace_matches=int(m), cells=int(cells), query_path=imgs[c]["path"],
                                train_path=imgs[o]["path"])], 1)
            row.update(decision=d[0]["decision"], vessel_corr=d[0].get("vessel_corr"))
        else:
            row.update(decision="not admitted to the vessel check")
        row["flagged"] = row["decision"] in ("DUPLICATE", "REVIEW") and rank <= 20
        out.append(row)
    os.makedirs(os.path.join(A4.ROOT, "outputs_audit"), exist_ok=True)
    json.dump(out, open(os.path.join(A4.ROOT, "outputs_audit", "diag_a4_dup_controls.json"), "w"), indent=1)
    for r in out:
        if not r["flagged"]:
            print("MISSED", json.dumps(r))
    print(f"{sum(r['flagged'] for r in out)}/{len(out)} controls flagged in this diagnosis")


if __name__ == "__main__":
    main()
