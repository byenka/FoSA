import argparse
import json
import os
import shutil
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]


def plan():
    return yaml.safe_load(open(os.path.join(ROOT, "configs", "run_plan_a5.yaml"), encoding="utf-8"))


def tag_of(P):
    return f"{P['model']}_{P['backbone']}"


def cell_dir(P, mode, tag, root=None):
    return os.path.join(root or os.path.join(ROOT, P["out_root"], "train"), mode, "dme", tag_of(P), f"lr{float(P['lr']):g}", tag)


def collapsed_ce(done, epochs=15):

    from collapse_j3x import collapsed
    h = done.get("history", [])
    if any("ce_loss" not in x for x in h):
        return True, "ce_loss missing from the history"
    return collapsed(dict(history=[dict(train_loss=x["ce_loss"]) for x in h]), epochs)


def train_cell(P, mode, extra, tag, dry, run=subprocess.run):
    d = cell_dir(P, mode, tag)
    if os.path.exists(os.path.join(d, "DONE")):
        return d
    base = int(extra[extra.index("--seed") + 1]) if "--seed" in extra else 2026
    print(("dry " if dry else "train ") + f"{mode} {tag}", flush=True)
    if dry:
        return d
    for k in range(3):
        a = [x for x in extra if x]
        if "--seed" in a:
            a = a[:a.index("--seed")] + a[a.index("--seed") + 2:]
        a += ["--seed", str(base + 1000 * k)]
        root = os.path.join(ROOT, P["out_root"], "train") if k == 0 else os.path.join(ROOT, P["out_root"], "rerun", f"a{k}")
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "train_j3x.py"), mode, "--model", P["model"], "--backbone", P["backbone"],
               "--lr", repr(float(P["lr"]))] + a + ["--out-root", root]
        r = run(cmd, cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"ABORT: A5 cell crashed: {' '.join(cmd[2:])}")
        made = d if k == 0 else cell_dir(P, mode, f"seed{base + 1000 * k}" if mode == "final" else tag, root)
        bad, why = collapsed_ce(json.load(open(os.path.join(made, "DONE"), encoding="utf-8")))
        if k:
            arch = os.path.join(ROOT, P["out_root"], "failed", os.path.relpath(d, ROOT), f"attempt{k}")
            os.makedirs(os.path.dirname(arch), exist_ok=True)
            shutil.move(d, arch)
            shutil.move(made, d)
            json.dump(dict(rule="J3X-A1.2 on ce_loss (A5)", attempt=k, seed=base + 1000 * k), open(os.path.join(d, "RERUN.json"), "w"))
        if not bad:
            break
        print(f"A1.2 collapse ({why}): rerun {k + 1}", flush=True)
    return d


def stage_train(P, dry):
    for k in P["folds"]:
        train_cell(P, "cv", ["--fold", str(k)], f"fold{k}", dry)
    for s in P["final_seeds"]:
        train_cell(P, "final", ["--seed", str(s), "--save-final"], f"seed{s}", dry)


def stage_apply(P, dry, run=subprocess.run):
    for s in P["final_seeds"]:
        c = cell_dir(P, "final", f"seed{s}")
        out = os.path.join(ROOT, P["out_root"], "pred", tag_of(P), f"lr{float(P['lr']):g}", f"seed{s}")
        if os.path.exists(os.path.join(out, "DONE")):
            continue
        print(("dry " if dry else "apply ") + os.path.relpath(out, ROOT), flush=True)
        if dry:
            continue
        if not os.path.exists(os.path.join(c, "last.pt")):
            raise SystemExit(f"ABORT: no last.pt in {c}")
        r = run([sys.executable, os.path.join(ROOT, "scripts", "predict_j3x.py"), "--cell", c, "--items",
                 os.path.join(ROOT, P["apply_items"]), "--out", out], cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"ABORT: apply failed for seed {s}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "apply"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not a.dry_run and not os.path.exists(os.path.join(ROOT, "prereg", "LOCKED_A5")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_A5 missing: addendum J3X-A5 must be locked first")
    P = plan()
    {"train": stage_train, "apply": stage_apply}[a.stage](P, a.dry_run)
    print(f"A5 {a.stage} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
