import argparse
import hashlib
import json
import os
import subprocess
import sys

import yaml

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LOCK = os.path.join(ROOT, "prereg", "LOCKED")
GATE = os.path.join(ROOT, "prereg", "GATE_B1_PASSED")
CONFIGS = ("M0", "M0-z", "M1", "M12", "M12-z", "M12-r", "M12-l", "FoSA", "FoSA-tmpl", "FoSA-perm")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tag(model, bb):
    return f"{model}_{bb}" if model in CONFIGS else model


def cell_dir(args):

    g = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    mode, task = args[0], g("--task", "dme")
    model, bb = g("--model"), g("--backbone", "dinov3")
    lr = float(g("--lr"))
    t = {"cv": f"fold{g('--fold')}", "inner": f"fold{g('--fold')}_inner{g('--inner')}", "final": f"seed{g('--seed', '2026')}",
         "null": f"rep{g('--rep')}", "rfval": f"seed{g('--seed', '2026')}"}[mode]
    return os.path.join(ROOT, "outputs", mode, task, tag(model, bb), f"lr{lr:g}", t)


def b1_cells(plan, grid, lrs):
    inner, prem, nul = [], [], []
    for fam, (model, bb) in plan["lr_families"].items():
        for lr in grid:
            inner.append(["inner", "--model", model, "--backbone", bb, "--fold", str(plan["inner"]["train_folds_exclude"][0]),
                          "--inner", str(plan["inner"]["fold"]), "--lr", str(lr)])
    if lrs is not None:
        bb = plan["premise"]["backbone"]
        for f in plan["premise"]["folds"]:
            for m in plan["premise"]["models"]:
                prem.append(["cv", "--model", m, "--backbone", bb, "--fold", str(f), "--lr", str(lrs[tag(m, bb)])])
        bb = plan["null_runs"]["backbone"]
        for r in plan["null_runs"]["reps"]:
            for m in plan["null_runs"]["models"]:
                nul.append(["null", "--model", m, "--backbone", bb, "--rep", str(r), "--lr", str(lrs[tag(m, bb)])])
    return inner, prem, nul


def b2_cells(plan, lrs):
    cv, fin, rf = [], [], []
    rows = [(m, "dinov3") for m in plan["cv"]["dinov3"]] + [(m, "eva02") for m in plan["cv"]["eva02"]] +\
           [(s, "dinov3") for s in plan["cv"]["sota"]]
    for f in plan["cv"]["folds"]:
        for m, bb in rows:
            cv.append(["cv", "--model", m, "--backbone", bb, "--fold", str(f), "--lr", str(lrs[tag(m, bb)])])
    for s in plan["final"]["seeds"]:
        for m in plan["final"]["models"]:
            fin.append(["final", "--model", m, "--backbone", "dinov3", "--seed", str(s), "--save-final",
                        "--lr", str(lrs[tag(m, "dinov3")])])
    for s in plan["rfmid"]["seeds"]:
        for m in plan["rfmid"]["models"]:
            rf.append(["final", "--task", "rfmid", "--model", m, "--backbone", "dinov3", "--seed", str(s), "--save-final",
                       "--lr", str(lrs[tag(m, "dinov3")])])
    return cv, fin, rf


def smoke_cells(plan):
    rows = [(m, "dinov3") for m in plan["cv"]["dinov3"]] + [(m, "eva02") for m in CONFIGS] + [(s, "dinov3") for s in plan["cv"]["sota"]]
    return [["smoke", "--model", m, "--backbone", bb] for m, bb in rows]


def gate_ok():
    if not os.path.exists(GATE):
        return False, "prereg/GATE_B1_PASSED missing (run read_j3x.py gate on the laptop and upload it)"
    g = json.load(open(GATE, encoding="utf-8"))
    if g.get("verdict") != "PASS":
        return False, f"gate verdict {g.get('verdict')}"
    bad = [p for p, h in g["pred_sha256"].items() if not os.path.exists(os.path.join(ROOT, p)) or sha(os.path.join(ROOT, p)) != h]
    return (not bad), (f"{len(bad)} B1 predictions differ from the gate record, e.g. {bad[:2]}" if bad else "ok")


def run_cells(cells, a, stage):
    print(f"stage {stage}: {len(cells)} cells", flush=True)
    for c in cells:
        if stage != "smoke" and os.path.exists(os.path.join(cell_dir(c), "DONE")):
            print(f"  skip (DONE) {' '.join(c)}", flush=True)
            continue
        m = c[c.index("--model") + 1]
        if stage == "smoke" and m in a.cpu_models:
            c = c + ["--device", "cpu"]
        if stage == "smoke" and m in a.no_pretrained_models:
            c = c + ["--no-pretrained"]
        if a.dry_run:
            print("  " + " ".join(c))
            continue
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_j3x.py")] + c, cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"ABORT: cell failed ({r.returncode}): {' '.join(c)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("smoke", "b1", "b2"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cpu-models", nargs="*", default=[])
    ap.add_argument("--no-pretrained-models", nargs="*", default=[])
    a = ap.parse_args()
    plan = yaml.safe_load(open(os.path.join(ROOT, "configs", "run_plan.yaml"), encoding="utf-8"))
    grid = yaml.safe_load(open(os.path.join(ROOT, "configs", "j3x.yaml"), encoding="utf-8"))["recipe"]["lr_grid"]
    if a.stage == "smoke":
        return run_cells(smoke_cells(plan), a, "smoke")
    if not os.path.exists(LOCK) and not a.dry_run and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED missing: only `smoke` may run before the addendum is locked (kontrak §12 G7)")
    lr_path = os.path.join(ROOT, plan["lr_selected"])
    lrs = yaml.safe_load(open(lr_path, encoding="utf-8")) if os.path.exists(lr_path) else None
    if a.stage == "b1":
        inner, _, _ = b1_cells(plan, grid, None)
        run_cells(inner, a, "b1-inner")
        if lrs is None and not a.dry_run:
            r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "select_lr.py")], cwd=ROOT)
            if r.returncode != 0:
                raise SystemExit("ABORT: select_lr.py failed")
            lrs = yaml.safe_load(open(lr_path, encoding="utf-8"))
        if lrs is None:
            lrs = {k: 1e-4 for k in [tag(m, b) for m in CONFIGS for b in ("dinov3", "eva02")] + list(plan["cv"]["sota"])}
            print("(dry run: placeholder lr 1e-4 until select_lr.py has run)")
        _, prem, nul = b1_cells(plan, grid, lrs)
        run_cells(prem, a, "b1-premise")
        run_cells(nul, a, "b1-null")
        print("B1 done: copy outputs/ back to the laptop and run `python scripts/read_j3x.py gate` there (run_server.md §6)")
        return 0
    ok, why = gate_ok()
    if not ok and not a.dry_run:
        raise SystemExit(f"ABORT: B1 gate not passed: {why}")
    if lrs is None:
        if not a.dry_run:
            raise SystemExit("ABORT: configs/lr_selected.yaml missing")
        lrs = {k: 1e-4 for k in [tag(m, b) for m in CONFIGS for b in ("dinov3", "eva02")] + list(plan["cv"]["sota"])}
    cv, fin, rf = b2_cells(plan, lrs)
    run_cells(cv, a, "b2-cv")
    run_cells(fin, a, "b2-final")
    run_cells(rf, a, "b2-rfmid")
    print("B2 done: copy outputs/ back to the laptop; `python scripts/read_j3x.py run` (once)")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
