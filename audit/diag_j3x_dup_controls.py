import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "scripts"), os.path.join(HERE, "..", "src")]
import audit_duplicates as ad
import audit_dups_j3x as A


def main():
    imgs = A.image_sets()
    rng = np.random.default_rng(2026)
    by = lambda s: [i for i, m in enumerate(imgs) if m["set"] == s]
    out = []
    for s, kind in (("m2", "deg"), ("rf_te", "deg"), ("dme_m1", "m2f")):
        pool = [i for i in by("dme") if imgs[i]["id"].startswith("DME_M1_")] if s == "dme_m1" else by(s)
        for i in sorted(rng.choice(pool, 20, replace=False).tolist()):
            ctrl = f"data/audit/j3x_ctrl/{kind}_{imgs[i]['id']}.{'jpg' if kind == 'deg' else 'png'}"
            orig = imgs[i]["path"]
            q128, q384 = ad._thumbs(ctrl)
            o128, o384 = ad._thumbs(orig)
            sim = float(ad.vec(q128) @ ad.vec(o128))
            m, cells = ad.sift_inliers(q384, o384)
            vc = ad.vessel_corr(q384, o384)
            strong = m >= ad.STRONG_MIN and cells >= ad.STRONG_CELLS
            sift_dup = m >= ad.DUP_MIN and cells >= ad.DUP_CELLS
            dec = "DUPLICATE" if strong or (sift_dup and vc >= ad.VESSEL_DUP) else ("REVIEW" if sift_dup or vc >= ad.VESSEL_REVIEW else "-")
            if m < ad.REVIEW_MIN:
                dec = "not verified (< REVIEW_MIN in-place matches)"
            fov_mask = (o384 > 5).mean()
            out.append(dict(kind=kind, set=s, id=imgs[i]["id"], sim32=round(sim, 4), inplace=int(m), cells=int(cells),
                            vessel_corr=round(vc, 3), decision=dec, fov_fraction_384=round(float(fov_mask), 3), path=orig))
    miss = [r for r in out if r["decision"] not in ("DUPLICATE", "REVIEW")]
    os.makedirs(os.path.join(A.ROOT, "outputs_audit"), exist_ok=True)
    json.dump(dict(missed=miss, all=out), open(os.path.join(A.ROOT, "outputs_audit", "diag_j3x_dup_controls.json"), "w"), indent=1)
    print(json.dumps(miss, indent=1))
    print(f"{len(out)} controls, {len(miss)} not flagged")


if __name__ == "__main__":
    main()
