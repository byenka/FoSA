import csv
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.fft import dctn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "scripts"), os.path.join(HERE, "..", "src")]
import audit_dups_pool as P
import audit_dups_a4 as A4

ROOT = P.ROOT


def hashes(path):
    im = Image.open(os.path.join(ROOT, path)).convert("L")
    out = []
    for flip in (False, True):
        g = im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im
        a = np.asarray(g.resize((32, 32), Image.BOX), np.float64)
        c = dctn(a, norm="ortho")[:8, :8].ravel()[1:]
        ph = c > np.median(c)
        d = np.asarray(g.resize((9, 8), Image.BOX), np.float64)
        dh = (d[:, :-1] > d[:, 1:]).ravel()
        out.append((ph, dh))
    return out


def ham(a, b):
    return int(np.count_nonzero(a != b))


def dist(ha, hb):

    best = None
    for k in (0, 1):
        dp, dd = ham(ha[0][0], hb[k][0]), ham(ha[0][1], hb[k][1])
        if best is None or dp + dd < best[0] + best[1]:
            best = (dp, dd)
    return best


def main():
    imgs = [m for m in A4.image_sets() if m["set"] == "dme"]
    roles = P.pool_roles()
    H = [hashes(m["path"]) for m in imgs]
    ctrl_dir = os.path.join(ROOT, "data", "audit", "pool_ctrl")
    ctrl = sorted(f for f in os.listdir(ctrl_dir) if f.startswith("deg_"))
    if len(ctrl) != 20:
        raise SystemExit(f"ABORT: expected the 20 AUD-5 controls, found {len(ctrl)} (run scripts/audit_dups_pool.py first)")
    idx = {m["id"]: i for i, m in enumerate(imgs)}
    cd = []
    for f in ctrl:
        orig = f[4:-4]
        cd.append(dist(hashes(os.path.relpath(os.path.join(ctrl_dir, f), ROOT)), H[idx[orig]]))
    Tp, Td = max(c[0] for c in cd), max(c[1] for c in cd)
    P_ = np.array([h[0][0] for h in H]).astype(np.uint8)
    D_ = np.array([h[0][1] for h in H]).astype(np.uint8)
    Pm = np.array([h[1][0] for h in H]).astype(np.uint8)
    Dm = np.array([h[1][1] for h in H]).astype(np.uint8)
    n = len(imgs)
    pairs, nn = [], []
    for i in range(n):
        dp = np.minimum((P_[i] != P_).sum(1), (P_[i] != Pm).sum(1))
        dd = np.minimum((D_[i] != D_).sum(1), (D_[i] != Dm).sum(1))
        dp[i] = dd[i] = 999
        nn.append(int(dp.min()))
        for j in np.flatnonzero((dp <= Tp) & (dd <= Td)):
            if j > i:
                pairs.append(dict(a=imgs[i]["id"], b=imgs[j]["id"], phash=int(dp[j]), dhash=int(dd[j]),
                                  **{"class": P.classify(imgs[i]["id"], imgs[j]["id"], roles)}))
    with open(os.path.join(ROOT, "outputs_audit", "phash_pool_pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["a", "b", "class", "phash", "dhash"], lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)
    from collections import Counter
    rep = dict(images=n, control_distances=cd, T_phash=Tp, T_dhash=Td, flagged_pairs=len(pairs),
               by_class=dict(Counter(p["class"] for p in pairs)),
               nearest_neighbour_phash_quantiles=[int(np.percentile(nn, q)) for q in (1, 5, 50)])
    json.dump(rep, open(os.path.join(ROOT, "outputs_audit", "phash_pool.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
