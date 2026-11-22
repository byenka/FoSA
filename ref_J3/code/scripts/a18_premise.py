import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), HERE]

IMG, GRID = 1024, 16
CELL = IMG / GRID
MIN_AREA = 5
RATIO_LO, RATIO_HI = 1.8, 3.6
GATE_MIN = 0.03
SEEDS, PRIMARY = (2026, 2027, 2028), 2026
N_BOOT, C_GRID = 2000, (0.01, 0.1, 1.0)
TARGETS = ("t_loc", "t_quad", "t_pres")
REPS = ("r0", "r1", "r2", "r3")
LIST = os.path.join(ROOT, "data", "a18", "images.csv")
REAL_OUT = os.path.normpath(os.path.join(ROOT, "..", "results", "a18"))


def landmark_valid(lm):
    d_of = float(np.hypot(lm["od_xy"][0] - lm["fovea_xy"][0], lm["od_xy"][1] - lm["fovea_xy"][1]))
    return RATIO_LO <= d_of / (2.0 * lm["od_radius"]) <= RATIO_HI


def frame_of(lm):
    from zovnet.frame import Landmarks, frame_from_landmarks
    return frame_from_landmarks(Landmarks(tuple(lm["od_xy"]), float(lm["od_radius"]), tuple(lm["fovea_xy"])))


def mask_targets(ex, he, lm):

    fx, fy = lm["fovea_xy"]
    out = dict(ex_present=bool(ex.sum() >= MIN_AREA), he_present=bool(he.sum() >= MIN_AREA))
    yx = np.argwhere(ex)
    near = np.hypot(yx[:, 1] - fx, yx[:, 0] - fy) <= 2.0 * lm["od_radius"] if len(yx) else np.zeros(0, bool)
    out["ex_near"] = bool(near.sum() >= MIN_AREA)
    yx = np.argwhere(he)
    if len(yx):
        q = frame_of(lm).apply(yx[:, ::-1].astype(np.float64))
        quad = (q[:, 0] >= 0).astype(int) * 2 + (q[:, 1] >= 0).astype(int)
        counts = np.bincount(quad, minlength=4)
    else:
        counts = np.zeros(4, int)
    out["he_quads"] = [int(c) for c in counts]
    out["he_all4"] = bool((counts >= MIN_AREA).all())
    return out


def target_sets(facts):

    ids = sorted(facts)
    sets = {"t_loc": [(i, facts[i]["ex_near"]) for i in ids if facts[i]["ex_present"]],
            "t_quad": [(i, facts[i]["he_all4"]) for i in ids if facts[i]["he_present"]],
            "t_pres": [(i, facts[i]["ex_present"]) for i in ids]}
    return {t: ([i for i, _ in v], np.array([int(b) for _, b in v])) for t, v in sets.items()}


def cell_centres():

    r, c = np.divmod(np.arange(GRID * GRID), GRID)
    return np.stack([(c + 0.5) * CELL, (r + 0.5) * CELL], 1).astype(np.float64)


def zone_weights(lm):

    from zovnet.frame import zone_membership
    fr = frame_of(lm)
    return zone_membership(fr.apply(cell_centres()), fr.apply(np.asarray(lm["od_xy"], float)), float(lm["od_radius"]) / fr.d_of)


def disc_left(lm):
    return lm["od_xy"][0] < lm["fovea_xy"][0]


def templates(lms):

    out = {}
    for side in (False, True):
        g = [lm for lm in lms if disc_left(lm) == side]
        if g:
            out[side] = dict(od_xy=list(np.mean([l["od_xy"] for l in g], 0)), fovea_xy=list(np.mean([l["fovea_xy"] for l in g], 0)),
                             od_radius=float(np.mean([l["od_radius"] for l in g])))
    for side in (False, True):
        if side not in out:
            o = out[not side]
            out[side] = dict(od_xy=[IMG - o["od_xy"][0], o["od_xy"][1]], fovea_xy=[IMG - o["fovea_xy"][0], o["fovea_xy"][1]],
                             od_radius=o["od_radius"])
    return out


def l_vector(lm):
    return np.array([lm["fovea_xy"][0], lm["fovea_xy"][1], lm["od_xy"][0], lm["od_xy"][1], lm["od_radius"]], np.float64) / IMG


def pool(tokens, W):

    tokens = np.asarray(tokens, np.float32)
    g = tokens.mean(1)
    W = np.asarray(W, np.float32)
    z = np.matmul(W.transpose(0, 2, 1), tokens) / (W.sum(1)[:, :, None] + 1e-6)
    return np.concatenate([g, z.reshape(len(tokens), -1)], 1)


def polar_desc(lm):

    o, f = np.asarray(lm["od_xy"], float), np.asarray(lm["fovea_xy"], float)
    a = (f - o) / max(np.hypot(*(f - o)), 1e-6)
    d = cell_centres() - o
    r = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
    cos = (d @ a) / r
    sin = (d[:, 0] * a[1] - d[:, 1] * a[0]) / r
    return np.stack([r / (2.0 * lm["od_radius"]), sin, cos], 1).astype(np.float32)


def auc(y, s):

    y, s = np.asarray(y).astype(bool), np.asarray(s, np.float64)
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_diff(y, sa, sb, n_boot=N_BOOT, seed=0):

    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    d = []
    while len(d) < n_boot:
        j = rng.integers(0, len(y), len(y))
        if y[j].min() == y[j].max():
            continue
        d.append(auc(y[j], sa[j]) - auc(y[j], sb[j]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(diff=round(auc(y, sa) - auc(y, sb), 4), ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4))


def gate(comp):

    pos = sum(comp[s]["diff"] > 0 for s in SEEDS)
    p = comp[PRIMARY]
    go = bool(p["diff"] >= GATE_MIN and p["ci_lo"] > 0 and pos >= 2)
    return dict(primary=dict(p), seeds_positive=int(pos), threshold=GATE_MIN, verdict="GO" if go else "STOP")


def fit_logistic(Xtr, ytr, Xte, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    def fit(X, y, C):
        sc = StandardScaler().fit(X)
        m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X), y)
        return lambda Z: m.decision_function(sc.transform(Z))

    best, best_c = -1.0, C_GRID[0]
    for C in C_GRID:
        a = np.mean([auc(ytr[v], fit(Xtr[t], ytr[t], C)(Xtr[v]))
                     for t, v in StratifiedKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr)])
        if a > best + 1e-12:
            best, best_c = a, C
    return fit(Xtr, ytr, best_c)(Xte), best_c


def cell_labels(mask):

    k = IMG // GRID
    return (np.asarray(mask, bool).reshape(GRID, k, GRID, k).sum((1, 3)) >= MIN_AREA).reshape(-1).astype(np.float32)


def zone_mean(p, W):

    return np.einsum("nt,ntk->nk", p, W) / (W.sum(1) + 1e-6)


def fit_probe(tok, cl, tr, seed, device):


    import torch

    torch.manual_seed(seed)
    C = tok.shape[2]
    X = tok[tr].astype(np.float32).reshape(-1, C)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, device=device)
    Yt = torch.tensor(cl[tr].reshape(-1), device=device)
    del X
    lin = torch.nn.Linear(C, 1).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    for _ in range(20):
        perm = torch.randperm(len(Xt), generator=g).to(device)
        for k in range(0, len(Xt), 4096):
            b = perm[k:k + 4096]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Xt[b]).squeeze(-1), Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    del Xt, Yt
    out = []
    with torch.no_grad():
        for k in range(0, len(tok), 32):
            Z = torch.tensor((tok[k:k + 32].astype(np.float32) - mu) / sd, device=device)
            out.append(torch.sigmoid(lin(Z)).squeeze(-1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def evidence(tok, cl, tr, te, seed, device):


    from sklearn.model_selection import KFold

    p = np.zeros((len(tok), tok.shape[1]))
    for j, (a, b) in enumerate(KFold(3, shuffle=True, random_state=seed).split(tr)):
        p[tr[b]] = fit_probe(tok, cl, tr[a], seed * 10 + j, device)[tr[b]]
    p[te] = fit_probe(tok, cl, tr, seed, device)[te]
    return p


def fit_r3(p, pol, L, y, tr, te, seed, device):

    import torch
    import torch.nn as nn
    from sklearn.model_selection import train_test_split

    torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 32))
            self.att = nn.Linear(32, 1)
            self.head = nn.Sequential(nn.Linear(32 + 32 + 5, 32), nn.GELU(), nn.Linear(32, 1))

        def forward(self, x, l):
            h = self.cell(x)
            w = torch.softmax(self.att(h).squeeze(-1), 1)
            return self.head(torch.cat([(w[..., None] * h).sum(1), h.mean(1), l], 1)).squeeze(-1)

    fit_i, val_i = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=seed)
    X = torch.tensor(np.concatenate([p[..., None], pol], 2), dtype=torch.float32, device=device)
    Lt = torch.tensor(L, dtype=torch.float32, device=device)
    Y = torch.tensor(y, dtype=torch.float32, device=device)
    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)

    def pred(idx):
        net.eval()
        with torch.no_grad():
            return net(X[idx], Lt[idx]).cpu().numpy()

    best, best_state, bad = -1.0, None, 0
    for _ in range(300):
        net.train()
        perm = fit_i[torch.randperm(len(fit_i), generator=g).numpy()]
        for k in range(0, len(perm), 64):
            b = perm[k:k + 64]
            loss = nn.functional.binary_cross_entropy_with_logits(net(X[b], Lt[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        a = auc(y[val_i], pred(val_i))
        if a > best + 1e-6:
            best, bad = a, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 30:
                break
    net.load_state_dict(best_state)
    return pred(te)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_rows():
    rows = list(csv.DictReader(open(LIST, encoding="utf-8")))
    if any("grade" in k.lower() for k in rows[0]):
        raise SystemExit("ABORT: the image list carries a grade column")
    return rows


def load_facts(rows):
    from PIL import Image

    lms, facts, invalid = {}, {}, []
    for r in rows:
        lm = json.load(open(os.path.join(ROOT, r["landmarks"]), encoding="utf-8"))
        if not landmark_valid(lm):
            invalid.append(r["image_id"])
            continue
        lms[r["image_id"]] = lm
        ex = np.array(Image.open(os.path.join(ROOT, r["ex_mask"]))) > 0
        he = np.array(Image.open(os.path.join(ROOT, r["he_mask"]))) > 0
        facts[r["image_id"]] = mask_targets(ex, he, lm)
    return lms, facts, invalid


def synthetic_tokens(rows, mode, seed=7):

    from PIL import Image

    rng = np.random.default_rng(seed)
    tok = rng.standard_normal((len(rows), GRID * GRID, 64)).astype(np.float32)
    if mode == "oracle":
        for n, r in enumerate(rows):
            for ch, key in ((0, "ex_mask"), (1, "he_mask")):
                m = (np.array(Image.open(os.path.join(ROOT, r[key]))) > 0).astype(np.float32)
                tok[n, :, ch] = 8.0 * m.reshape(GRID, IMG // GRID, GRID, IMG // GRID).mean((1, 3)).reshape(-1)
    return tok.astype(np.float16)


def run(a):
    import torch
    from sklearn.model_selection import StratifiedKFold

    out = os.path.abspath(a.out)
    if a.mode == "real":
        if os.path.normpath(out) != REAL_OUT:
            raise SystemExit(f"ABORT: the real run writes only to {REAL_OUT}")
        if os.path.exists(os.path.join(out, "summary.json")):
            raise SystemExit("ABORT: A18 was analysed already (it runs once)")
    elif os.path.normpath(out) == REAL_OUT:
        raise SystemExit("ABORT: a dry run never writes to results/a18")
    seeds = tuple(int(s) for s in a.seeds.split(",")) if a.seeds else SEEDS
    rows = load_rows()
    ids_all = [r["image_id"] for r in rows]
    lms, facts, invalid = load_facts(rows)
    if a.mode == "real":
        F = np.load(os.path.join(ROOT, a.features))
        if [str(x) for x in F["image_ids"]] != ids_all:
            raise SystemExit("ABORT: the feature file does not hold the image list in order")
        tok_all, inputs = F["tokens"], {"features": sha(os.path.join(ROOT, a.features)), "list": sha(LIST)}
    else:
        tok_all, inputs = synthetic_tokens(rows, a.mode), {"list": sha(LIST), "dry_run": a.mode}
    pos_of = {i: k for k, i in enumerate(ids_all)}
    sets = target_sets(facts)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from PIL import Image
    rowd = {r["image_id"]: r for r in rows}
    oof_rows, res = [], {}
    for t in TARGETS:
        ids, y = sets[t]
        key = "he_mask" if t == "t_quad" else "ex_mask"
        cl = np.stack([cell_labels(np.array(Image.open(os.path.join(ROOT, rowd[i][key]))) > 0) for i in ids])
        tok = tok_all[np.array([pos_of[i] for i in ids])]
        L = np.stack([l_vector(lms[i]) for i in ids])
        ones = np.ones((len(ids), GRID * GRID, 1))
        W2 = np.concatenate([ones, np.stack([zone_weights(lms[i]) for i in ids])], 2)
        pol = np.stack([polar_desc(lms[i]) for i in ids])
        res[t] = {}
        for s in seeds:
            S = {r: np.zeros(len(ids)) for r in REPS}
            for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y)), y)):
                p = evidence(tok, cl, tr, te, s + k, device)
                tpl = templates([lms[ids[i]] for i in tr])
                W1 = np.concatenate([ones, np.stack([zone_weights(tpl[disc_left(lms[i])]) for i in ids])], 2)
                X = {"r0": np.concatenate([zone_mean(p, ones), L], 1), "r1": np.concatenate([zone_mean(p, W1), L], 1),
                     "r2": np.concatenate([zone_mean(p, W2), L], 1)}
                cs = {}
                for r in ("r0", "r1", "r2"):
                    S[r][te], cs[r] = fit_logistic(X[r][tr], y[tr], X[r][te], s)
                S["r3"][te] = fit_r3(p, pol, L, y, tr, te, s + k, device)
                probe_auc = auc(cl[te].reshape(-1), p[te].reshape(-1)) if 0 < cl[te].mean() < 1 else float("nan")
                print(f"{t} seed {s} fold {k}: probe cell AUC (held-out photographs) {probe_auc:.4f}; C {cs}", flush=True)
            aucs = {r: round(auc(y, S[r]), 4) for r in REPS}
            comp = {f"r2-{b}": boot_diff(y, S["r2"], S[b]) for b in ("r1", "r0", "r3")}
            res[t][str(s)] = dict(auc=aucs, **comp)
            print(f"{t} seed {s}: AUC {aucs}; r2-r1 {comp['r2-r1']}", flush=True)
            oof_rows += [dict(target=t, seed=s, image_id=i, y=int(y[n]), **{r: f"{S[r][n]:.6f}" for r in REPS}) for n, i in enumerate(ids)]
    if all(str(s) in res["t_loc"] for s in SEEDS):
        g = gate({s: res["t_loc"][str(s)]["r2-r1"] for s in SEEDS})
    else:
        g = dict(verdict="n/a (dry run without all seeds)")
    summary = dict(stage="a18_premise_zov_x", mode=a.mode, gate=g, results=res,
                   n=dict(images=len(rows), invalid_landmarks=len(invalid), **{t: dict(n=len(sets[t][0]), positive=int(sets[t][1].sum())) for t in TARGETS}),
                   invalid_landmarks=invalid, settings=dict(min_area=MIN_AREA, ratio=[RATIO_LO, RATIO_HI], gate_min=GATE_MIN, seeds=list(seeds),
                                                            n_boot=N_BOOT, c_grid=list(C_GRID), grid=GRID),
                   inputs=inputs, script_sha256=sha(os.path.abspath(__file__)), device=device, torch=torch.__version__)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "oof_scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(oof_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(oof_rows)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(dict(gate=g, n=summary["n"]), indent=1))


def main():
    ap = argparse.ArgumentParser(description="A18 premise ZOV-X")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mode", choices=["real", "noise", "oracle"], default="real")
    r.add_argument("--features", default="outputs_a18/features/fgadr812.npz")
    r.add_argument("--out", required=True)
    r.add_argument("--seeds", default="")
    a = ap.parse_args()
    if a.mode == "real" and a.seeds:
        raise SystemExit("ABORT: the real run uses the locked seeds")
    run(a)


if __name__ == "__main__":
    from zovnet.runlog import run_main

    run_main(main, "a18_premise")
