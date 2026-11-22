import csv
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
FEAT = os.path.join(ROOT, "outputs_p6", "feat")
OUT = os.path.join(ROOT, "outputs_p6", "pred")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    import torch
    from j3x import data as D
    from j3x.p6 import ARMS, RECIPE, predict_head, train_head
    if not os.path.exists(os.path.join(ROOT, "prereg", "LOCKED_P6")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_P6 missing")
    labels = D.read_labels_dme(os.path.join(ROOT, "data", "dme", "dme_labels_pool.csv"))
    items = {r["item_id"]: r for r in D.read_items(os.path.join(ROOT, "data", "dme", "j3x_items.csv"))}
    ext_rows = {r["item_id"]: r for r in D.read_items(os.path.join(ROOT, "data", "external", "j3x_items_a4.csv"))}
    for s in (2026, 2027, 2028):
        d = os.path.join(FEAT, f"seed{s}")
        if not os.path.exists(os.path.join(d, "DONE")):
            raise SystemExit(f"ABORT: features of seed {s} missing")
        pid = open(os.path.join(d, "pool_ids.txt")).read().split()
        y = np.array([labels[items[i]["image_id"]] for i in pid])
        T = torch.from_numpy(np.load(os.path.join(d, "pool_T.npy")))
        rho = torch.from_numpy(np.load(os.path.join(d, "pool_rho.npy")))
        eid = open(os.path.join(d, "ext_ids.txt")).read().split()
        Te = torch.from_numpy(np.load(os.path.join(d, "ext_T.npy")))
        re = torch.from_numpy(np.load(os.path.join(d, "ext_rho.npy")))
        for arm in ARMS:
            out = os.path.join(OUT, arm, f"seed{s}")
            if os.path.exists(os.path.join(out, "DONE")):
                continue
            head, hist = train_head(arm, T, rho, y, seed=s * 10 + 1, log=lambda m: print(m, flush=True))
            P = predict_head(head, Te, re)
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "pred.csv"), "w", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["item_id", "image_id", "rep", "cond", "y", "p0", "p1", "p2"])
                for i, p in zip(eid, P):
                    w.writerow([i, ext_rows[i]["image_id"], -1, "orig", -1] + [repr(float(v)) for v in p])
            extra = dict(beta=float(head.log_beta.exp())) if arm == "lse" else {}
            json.dump(dict(arm=arm, seed=s, head_seed=s * 10 + 1, recipe=RECIPE, history=hist, n_train=len(y),
                           n_pred=len(eid), features_done=json.load(open(os.path.join(d, "DONE"))),
                           pred_sha256=sha(os.path.join(out, "pred.csv")), **extra), open(os.path.join(out, "DONE"), "w"), indent=1)
            del head
            torch.cuda.empty_cache()
        del T, Te
    print("P6 heads done", flush=True)


if __name__ == "__main__":
    main()
