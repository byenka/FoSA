import csv
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "scripts"), os.path.join(HERE, "..", "src")]
import audit_dups_pool as P
import audit_dups_a4 as A4

ROOT = P.ROOT


def load(path, size=448):
    im = Image.open(os.path.join(ROOT, path)).convert("RGB")
    s = size / max(im.size)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    x = torch.from_numpy(np.asarray(canvas, np.float32) / 255.0).permute(2, 0, 1)
    mean, std = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (x - mean) / std


@torch.no_grad()
def embed(paths, model, device, batch=8):
    out, out_m = [], []
    for k in range(0, len(paths), batch):
        x = torch.stack([load(p) for p in paths[k:k + batch]]).to(device)
        for xx, acc in ((x, out), (torch.flip(x, dims=[3]), out_m)):
            f = model.forward_head(model.forward_features(xx), pre_logits=True).float()
            acc.append(torch.nn.functional.normalize(f, dim=1).cpu())
    return torch.cat(out).numpy(), torch.cat(out_m).numpy()


def main():
    from j3x.fosa import create_backbone
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_backbone("dinov3", pretrained=True, size=448).to(device).eval()
    imgs = [m for m in A4.image_sets() if m["set"] == "dme"]
    roles = P.pool_roles()
    F, Fm = embed([m["path"] for m in imgs], model, device)
    ctrl_dir = os.path.join(ROOT, "data", "audit", "pool_ctrl")
    ctrl = sorted(f for f in os.listdir(ctrl_dir) if f.startswith("deg_"))
    if len(ctrl) != 20:
        raise SystemExit(f"ABORT: expected the 20 AUD-5 controls, found {len(ctrl)}")
    C, _ = embed([os.path.relpath(os.path.join(ctrl_dir, f), ROOT) for f in ctrl], model, device)
    idx = {m["id"]: i for i, m in enumerate(imgs)}
    csim = [float(max(C[k] @ F[idx[f[4:-4]]], C[k] @ Fm[idx[f[4:-4]]])) for k, f in enumerate(ctrl)]
    T = min(csim)
    S = np.maximum(F @ F.T, F @ Fm.T)
    np.fill_diagonal(S, -1.0)
    nn = S.max(1)
    frac = float((nn >= T).mean())
    usable = frac <= 0.10
    pairs = []
    for i, j in zip(*np.nonzero(np.triu(S, 1) >= T)):
        pairs.append(dict(a=imgs[i]["id"], b=imgs[j]["id"], sim=round(float(S[i, j]), 5), **{"class": P.classify(imgs[i]["id"], imgs[j]["id"], roles)}))
    with open(os.path.join(ROOT, "outputs_audit", "embed_pool_pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["a", "b", "class", "sim"], lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(pairs, key=lambda p: -p["sim"]))
    from collections import Counter
    rep = dict(images=len(imgs), control_similarity=csim, T=T, fraction_with_neighbour_ge_T=frac, usable=usable,
               flagged_pairs=len(pairs), by_class=dict(Counter(p["class"] for p in pairs)),
               nearest_neighbour_quantiles={q: float(np.percentile(nn, q)) for q in (50, 90, 99)})
    json.dump(rep, open(os.path.join(ROOT, "outputs_audit", "embed_pool.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
