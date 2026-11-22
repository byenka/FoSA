import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
OUT = os.path.join(ROOT, "outputs_p6", "feat")
SEEDS = (2026, 2027, 2028)
CELL = os.path.join(ROOT, "outputs", "final", "dme", "FoSA_dinov3", "lr3e-05", "seed{}")


def rows_of(which):
    from j3x import data as D
    if which == "pool":
        return [r for r in D.read_items(os.path.join(ROOT, "data", "dme", "j3x_items.csv")) if r["role"].startswith("fold")]
    return [r for r in D.read_items(os.path.join(ROOT, "data", "external", "j3x_items_a4.csv")) if r["rep"] < 0]


def extract(model, rows, size, mean, std, template, lm_source, out, device="cuda", bs=16):


    import torch
    from torch.utils.data import DataLoader
    from j3x import data as D
    os.makedirs(out, exist_ok=True)
    ds = D.FundusLandmarkDataset([[r] for r in rows], {}, size=size, template=template, root=ROOT, mean=mean, std=std, lm_source=lm_source)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=8, collate_fn=D.collate)
    N, Dm = model.grid * model.grid, model.vit.embed_dim
    T = np.lib.format.open_memmap(out + "_T.npy", mode="w+", dtype=np.float32, shape=(len(rows), N, Dm))
    R = np.zeros((len(rows), N), np.float32)
    P = np.zeros((len(rows), 3), np.float64)
    ids, k = [], 0
    model.eval()
    with torch.no_grad():
        for b in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t, q, lm = model.forward_features(b["x"].to(device), b["fovea"].to(device), b["od"].to(device))
                lg = model.head(t, q, lm)
            n = len(b["item_id"])
            T[k:k + n] = t.float().cpu().numpy()
            R[k:k + n] = torch.linalg.norm(q.float(), dim=-1).cpu().numpy()
            P[k:k + n] = torch.softmax(lg.float(), -1).cpu().numpy()
            ids += list(b["item_id"])
            k += n
    T.flush()
    np.save(out + "_rho.npy", R)
    open(out + "_ids.txt", "w").write("\n".join(ids) + "\n")
    return ids, P


def check_against_a4(seed, ids, P_live, T_path, rho_path, head, device="cuda"):

    import torch
    from j3x.p6 import RingHead
    ref = {}
    with open(os.path.join(ROOT, "outputs_a4", "pred", "FoSA_dinov3", "lr3e-05", f"seed{seed}", "pred.csv"), newline="") as f:
        for r in csv.DictReader(f):
            v = np.array([float(r["p0"]), float(r["p1"]), float(r["p2"])])
            ref[r["item_id"]] = v / v.sum()
    T = torch.from_numpy(np.load(T_path, mmap_mode="r")[:])
    rho = torch.from_numpy(np.load(rho_path))
    rh = RingHead("mean", T.shape[-1]).to(device)
    rh.fc.load_state_dict(head.fc.state_dict())
    from j3x.p6 import predict_head
    P_stored = predict_head(rh, T, rho, device)
    d_live = max(float(np.abs(P_live[i] - ref[x]).max()) for i, x in enumerate(ids))
    d_stored = max(float(np.abs(P_stored[i] - ref[x]).max()) for i, x in enumerate(ids))
    return d_live, d_stored


def main():
    import torch
    import predict_j3x as PJ
    if not os.path.exists(os.path.join(ROOT, "prereg", "LOCKED_P6")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_P6 missing")
    rep = {}
    for s in SEEDS:
        d = os.path.join(OUT, f"seed{s}")
        if os.path.exists(os.path.join(d, "DONE")):
            continue
        done, model, size, mean, std, template, lm_source = PJ.load_cell(CELL.format(s), "cuda")
        if done["model"] != "FoSA" or lm_source != "measured":
            raise SystemExit(f"ABORT: unexpected cell {done['model']} {lm_source}")
        for which in ("ext", "pool"):
            ids, P = extract(model, rows_of(which), size, mean, std, template, lm_source, os.path.join(d, which))
            if which == "ext":
                dl, ds = check_against_a4(s, ids, P, os.path.join(d, "ext_T.npy"), os.path.join(d, "ext_rho.npy"), model.head)
                print(f"seed {s}: live head vs A4 max|dp| {dl:.2e}; stored-feature head vs A4 {ds:.2e}", flush=True)
                if dl > 2e-3 or ds > 2e-3:
                    raise SystemExit(f"ABORT: seed {s}: features do not reproduce the A4 predictions ({dl:.2e}, {ds:.2e})")
                rep[s] = dict(live_max_abs_dp=dl, stored_max_abs_dp=ds)
        json.dump(dict(cell=CELL.format(s), check=rep[s], n_pool=len(rows_of("pool")), n_ext=len(rows_of("ext"))),
                  open(os.path.join(d, "DONE"), "w"), indent=1)
        del model
        torch.cuda.empty_cache()
    print("P6 extract done", flush=True)


if __name__ == "__main__":
    main()
