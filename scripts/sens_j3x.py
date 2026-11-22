import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import collapse_j3x as C

SENS, FAILED, TMP = "outputs_sens", "outputs_sens_failed", "outputs_sens_rerun"


def cells():
    out = [["cv", "--model", "M0", "--backbone", "dinov3", "--fold", "4", "--lr", "3e-05", "--seed", "3026"]]
    for m in ("M0", "FoSA"):
        for f in range(5):
            out.append(["cv", "--model", m, "--backbone", "dinov3", "--fold", str(f), "--lr", "1e-05", "--seed", "2026"])
    return out


def cell_dir(args, root):
    g = lambda k: args[args.index(k) + 1]
    t = f"{g('--model')}_dinov3"
    return os.path.join(ROOT, root, "cv", "dme", t, f"lr{float(g('--lr')):g}", f"fold{g('--fold')}")


def train(args, root, run):
    r = run([sys.executable, os.path.join(ROOT, "scripts", "train_j3x.py")] + args + ["--out-root", os.path.join(ROOT, root)], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"ABORT: sensitivity cell failed: {' '.join(args)}")


def main(argv=None, run=subprocess.run, epochs=15):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    log = []
    for c in cells():
        d = cell_dir(c, SENS)
        if not os.path.exists(os.path.join(d, "DONE")):
            print("train", " ".join(c), flush=True)
            if a.dry_run:
                continue
            train(c, SENS, run)
        base = int(c[c.index("--seed") + 1])
        for k in (1, 2):
            bad, why = C.collapsed(json.load(open(os.path.join(d, "DONE"), encoding="utf-8")), epochs)
            if not bad:
                break
            arch = os.path.join(ROOT, FAILED, os.path.relpath(d, os.path.join(ROOT, SENS)), f"attempt{k}")
            if os.path.exists(arch):
                continue
            print(f"A1.2 on a sensitivity cell ({why}): rerun {k} seed {base + 1000 * k}", flush=True)
            os.makedirs(os.path.dirname(arch), exist_ok=True)
            shutil.move(d, arch)
            c2 = C.with_seed(c, base + 1000 * k)
            train(c2, TMP, run)
            shutil.move(cell_dir(c2, TMP), d)
            json.dump(dict(rule="J3X-A1.2 on an A1.3 cell", attempt=k, seed=base + 1000 * k), open(os.path.join(d, "RERUN.json"), "w"))
            log.append(dict(cell=os.path.relpath(d, ROOT).replace("\\", "/"), attempt=k, why=why))
    print("A1.3 sensitivity cells done:", json.dumps(log), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
