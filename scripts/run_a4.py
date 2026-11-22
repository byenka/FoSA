import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))


def plan():
    return yaml.safe_load(open(os.path.join(ROOT, "configs", "run_plan_a4.yaml"), encoding="utf-8"))


def grid():
    return yaml.safe_load(open(os.path.join(ROOT, "configs", "j3x.yaml"), encoding="utf-8"))["recipe"]["lr_grid"]


def cell_dir(P, mode, m, lr, tag):
    return os.path.join(ROOT, P["out_root"], "train", mode, "dme", m, f"lr{lr:g}", tag)


def train_cell(P, mode, m, lr, extra, tag, dry, run=subprocess.run):

    from collapse_j3x import collapsed
    d = cell_dir(P, mode, m, lr, tag)
    if os.path.exists(os.path.join(d, "DONE")):
        return d
    base = int(extra[extra.index("--seed") + 1]) if "--seed" in extra else 2026
    args = [mode, "--model", m, "--lr", repr(lr)] + extra
    print(("dry " if dry else "train ") + " ".join(args), flush=True)
    if dry:
        return d
    for k in range(3):
        a = [x for x in args]
        if k:
            a = a[:a.index("--seed")] + a[a.index("--seed") + 2:] if "--seed" in a else a
            a += ["--seed", str(base + 1000 * k)]
        root = os.path.join(ROOT, P["out_root"], "train") if k == 0 else os.path.join(ROOT, P["out_root"], "rerun", f"a{k}")
        r = run([sys.executable, os.path.join(ROOT, "scripts", "train_j3x.py")] + a + ["--out-root", root], cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"ABORT: A4 cell crashed: {' '.join(a)}")
        new_tag = f"seed{base + 1000 * k}" if mode == "final" else tag
        made = d if k == 0 else os.path.join(root, mode, "dme", m, f"lr{lr:g}", new_tag)
        bad, why = collapsed(json.load(open(os.path.join(made, "DONE"), encoding="utf-8")), 15)
        if k:
            arch = os.path.join(ROOT, P["out_root"], "failed", os.path.relpath(d, ROOT), f"attempt{k}")
            os.makedirs(os.path.dirname(arch), exist_ok=True)
            shutil.move(d, arch)
            shutil.move(made, d)
            json.dump(dict(rule="J3X-A1.2 on an A4 cell", attempt=k, seed=base + 1000 * k), open(os.path.join(d, "RERUN.json"), "w"))
        if not bad:
            break
        print(f"A1.2 collapse ({why}): rerun {k + 1}", flush=True)
    return d


def select_lr(P, labels_path):
    from select_lr import inner_auc
    with open(labels_path, newline="", encoding="utf-8") as f:
        import csv
        labels = {r["image_id"]: int(r["dme"]) for r in csv.DictReader(f)}
    tag = f"fold{P['inner']['train_folds_exclude'][0]}_inner{P['inner']['fold']}"
    out, prov = {}, {}
    for m in P["new_comparators"]:
        aucs = {lr: inner_auc(os.path.join(cell_dir(P, "inner", m, lr, tag), "pred.csv"), labels) for lr in grid()}
        best = max(aucs.values())
        out[m] = min(lr for lr, a in aucs.items() if abs(a - best) < 1e-12)
        prov[m] = {f"lr{k:g}": v for k, v in aucs.items()}
    p = os.path.join(ROOT, P["out_root"], "lr_selected_a4.yaml")
    if not os.path.exists(p):
        yaml.safe_dump(out, open(p, "w", encoding="utf-8"))
        json.dump(dict(lr=out, inner_auc_tpres=prov, rule="A1 §3 rule applied to the A4 comparators"),
                  open(p.replace(".yaml", "_provenance.json"), "w", encoding="utf-8"), indent=1)
    return yaml.safe_load(open(p, encoding="utf-8"))


def stage_train(P, dry):
    ex = P["inner"]["train_folds_exclude"][0]
    for m in P["new_comparators"]:
        for lr in grid():
            train_cell(P, "inner", m, lr, ["--fold", str(ex), "--inner", str(P["inner"]["fold"])], f"fold{ex}_inner{P['inner']['fold']}", dry)
    if dry:
        lrs = {m: 1e-4 for m in P["new_comparators"]}
    else:
        lrs = select_lr(P, os.path.join(ROOT, "data", "dme", "dme_labels_pool.csv"))
    for m in P["new_comparators"]:
        for k in P["folds"]:
            train_cell(P, "cv", m, lrs[m], ["--fold", str(k)], f"fold{k}", dry)
        for s in P["final_seeds"]:
            train_cell(P, "final", m, lrs[m], ["--seed", str(s), "--save-final"], f"seed{s}", dry)


def final_cells(P):
    cells = []
    lrs1 = yaml.safe_load(open(os.path.join(ROOT, "configs", "lr_selected.yaml"), encoding="utf-8"))
    for t in P["apply_finals"]:
        for s in P["final_seeds"]:
            cells.append(os.path.join(ROOT, "outputs", "final", "dme", t, f"lr{lrs1[t]:g}", f"seed{s}"))
    lp = os.path.join(ROOT, P["out_root"], "lr_selected_a4.yaml")
    lrs4 = yaml.safe_load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
    for m in P["new_comparators"]:
        for s in P["final_seeds"]:
            cells.append(cell_dir(P, "final", m, lrs4.get(m, 1e-4), f"seed{s}"))
    return cells


def stage_apply(P, dry, run=subprocess.run):
    for c in final_cells(P):
        tag = os.path.relpath(c, ROOT).replace("\\", "/").split("/dme/")[1]
        out = os.path.join(ROOT, P["out_root"], "pred", tag)
        if os.path.exists(os.path.join(out, "DONE")):
            continue
        print(("dry " if dry else "apply ") + tag, flush=True)
        if dry:
            continue
        if not os.path.exists(os.path.join(c, "last.pt")):
            raise SystemExit(f"ABORT: no last.pt in {c}")
        r = run([sys.executable, os.path.join(ROOT, "scripts", "predict_j3x.py"), "--cell", c, "--items", os.path.join(ROOT, P["items"]),
                 "--out", out], cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"ABORT: apply failed for {tag}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "apply"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not a.dry_run and not os.path.exists(os.path.join(ROOT, "prereg", "LOCKED_A4")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_A4 missing: addendum J3X-A4 must be locked first")
    P = plan()
    {"train": stage_train, "apply": stage_apply}[a.stage](P, a.dry_run)
    print(f"A4 {a.stage} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
