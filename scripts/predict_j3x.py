import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_cell(cell, device):
    import torch
    from j3x.fosa import CONFIGS
    from j3x.train import build
    done = json.load(open(os.path.join(cell, "DONE"), encoding="utf-8"))
    if done["mode"] != "final" or done["task"] != "dme":
        raise SystemExit(f"ABORT: {cell} is not a final DME cell")
    ck = torch.load(os.path.join(cell, "last.pt"), map_location="cpu", weights_only=False)
    model, size, mean, std = build(done["model"], done["backbone"] or "dinov3", 3, False, float(done["s0"]))
    if size != int(done["size"]):
        raise SystemExit(f"ABORT: input size {size} differs from the training size {done['size']}")
    model.load_state_dict(ck["model"], strict=True)
    model = model.to(device).eval()
    template = {k == "True": v for k, v in done["template"].items()}
    lm_source = CONFIGS[done["model"]].get("landmarks", "measured") if done["model"] in CONFIGS else "measured"
    return done, model, size, mean, std, template, lm_source


def predict_rows(cell, rows, device="cuda", batch=16, workers=8):
    import torch
    from torch.utils.data import DataLoader
    from j3x import data as D
    from j3x.train import predict
    done, model, size, mean, std, template, lm_source = load_cell(cell, device)
    if lm_source != "measured":
        raise SystemExit("ABORT: only measured-landmark configurations are applied to external sets")
    ds = D.FundusLandmarkDataset([[r] for r in rows], {}, size=size, template=template, root=ROOT, mean=mean, std=std,
                                 lm_source=lm_source)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, collate_fn=D.collate)
    amp = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else None
    return done, predict(model, dl, device, "dme", amp)


def main(argv=None):
    from j3x import data as D
    from j3x.train import write_pred
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--items", default=os.path.join(ROOT, "data", "external", "j3x_items_a4.csv"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--check-against", default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cell = os.path.join(ROOT, a.cell) if not os.path.isabs(a.cell) else a.cell
    if a.check_against:
        with open(a.check_against, newline="", encoding="utf-8") as f:
            ref = {r["item_id"]: np.array([float(r["p0"]), float(r["p1"]), float(r["p2"])]) for r in csv.DictReader(f)}
        rows = [r for r in D.read_items(a.items) if r["item_id"] in ref]
        _, preds = predict_rows(cell, rows, a.device)
        d = max(float(np.abs(np.array(p[5]) - ref[p[0]]).max()) for p in preds)
        print(json.dumps(dict(cell=a.cell, items=len(preds), max_abs_diff=d)))
        return 0 if d < 2e-3 else 1
    out = a.out or os.path.join(ROOT, "outputs_a4", "pred", os.path.relpath(cell, os.path.join(ROOT, "outputs")))
    if os.path.exists(os.path.join(out, "DONE")):
        raise SystemExit(f"ABORT: {out}/DONE exists")
    rows = [r for r in D.read_items(a.items) if r["rep"] < 0]
    t0 = time.time()
    done, preds = predict_rows(cell, rows, a.device)
    os.makedirs(out, exist_ok=True)
    write_pred(os.path.join(out, "pred.csv"), preds, "dme")
    rec = dict(cell=os.path.relpath(cell, ROOT).replace("\\", "/"), model=done["model"], backbone=done["backbone"], seed=done["seed"],
               last_pt_sha256=sha(os.path.join(cell, "last.pt")), items_sha256=sha(a.items), n_items=len(preds),
               pred_sha256=sha(os.path.join(out, "pred.csv")), seconds=round(time.time() - t0, 1))
    json.dump(rec, open(os.path.join(out, "DONE"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
