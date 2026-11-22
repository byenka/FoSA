import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import run_j3x as RJ

RATIO, MAX_RERUNS, SEED_STEP = 0.7, 2, 1000
FAILED = os.path.join(ROOT, "outputs_failed")
RERUN_ROOT = os.path.join(ROOT, "outputs_rerun")


def collapsed(done: dict, epochs: int) -> tuple[bool, str]:

    h = [float(x["train_loss"]) for x in done.get("history", [])]
    if len(h) < epochs:
        return True, f"{len(h)} of {epochs} epochs"
    if not all(math.isfinite(x) for x in h):
        return True, "non-finite training loss"
    r = h[-1] / h[0]
    return (r > RATIO), f"last/first training loss {h[-1]:.4f}/{h[0]:.4f} = {r:.3f}"


def b2_cells():
    plan = yaml.safe_load(open(os.path.join(ROOT, "configs", "run_plan.yaml"), encoding="utf-8"))
    lrs = yaml.safe_load(open(os.path.join(ROOT, plan["lr_selected"]), encoding="utf-8"))
    cv, fin, rf = RJ.b2_cells(plan, lrs)
    return cv + fin + rf


def epochs():
    return int(yaml.safe_load(open(os.path.join(ROOT, "configs", "j3x.yaml"), encoding="utf-8"))["recipe"]["epochs"])


def attempts(cdir):
    a = os.path.join(FAILED, os.path.relpath(cdir, ROOT))
    return sorted(d for d in os.listdir(a) if d.startswith("attempt")) if os.path.isdir(a) else []


def scan(write=True):
    ep, out = epochs(), []
    for c in b2_cells():
        d = RJ.cell_dir(c)
        p = os.path.join(d, "DONE")
        if not os.path.exists(p):
            out.append(dict(cell=os.path.relpath(d, ROOT).replace("\\", "/"), args=c, status="missing"))
            continue
        bad, why = collapsed(json.load(open(p, encoding="utf-8")), ep)
        out.append(dict(cell=os.path.relpath(d, ROOT).replace("\\", "/"), args=c, status="FAILED" if bad else "ok", why=why,
                        archived_attempts=len(attempts(d))))
    if write:
        os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
        json.dump(dict(rule=f"J3X-A1.2: last/first training loss > {RATIO}", cells=out,
                       time=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(ROOT, "logs", "collapse_scan.json"), "w"), indent=1)
    return out


def with_seed(args, seed):
    a = list(args)
    if "--seed" in a:
        a[a.index("--seed") + 1] = str(seed)
    else:
        a += ["--seed", str(seed)]
    return a


def base_seed(args):
    return int(args[args.index("--seed") + 1]) if "--seed" in args else 2026


def rerun_one(c, k, dry):
    d = RJ.cell_dir(c)
    seed = base_seed(c) + SEED_STEP * k
    new_args = with_seed(c, seed) + ["--out-root", os.path.join(RERUN_ROOT, f"a{k}")]
    arch = os.path.join(FAILED, os.path.relpath(d, ROOT), f"attempt{k}")
    print(f"  rerun {k}/{MAX_RERUNS} seed {seed}: {os.path.relpath(d, ROOT)}", flush=True)
    if dry:
        return
    os.makedirs(os.path.dirname(arch), exist_ok=True)
    shutil.move(d, arch)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_j3x.py")] + new_args, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"ABORT: rerun failed ({r.returncode}): {' '.join(new_args)}")
    rel = os.path.relpath(RJ.cell_dir(with_seed(c, seed)), os.path.join(ROOT, "outputs"))
    shutil.move(os.path.join(RERUN_ROOT, f"a{k}", rel), d)
    json.dump(dict(rule="J3X-A1.2", attempt=k, seed=seed, archived=os.path.relpath(arch, ROOT).replace("\\", "/"),
                   time=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(d, "RERUN.json"), "w"), indent=1)


def rerun(dry=False):
    while True:
        todo = [x for x in scan() if x["status"] == "FAILED" and x["archived_attempts"] < MAX_RERUNS]
        print(f"A1.2 scan: {len(todo)} cell(s) to rerun", flush=True)
        if not todo:
            break
        for x in todo:
            rerun_one(x["args"], x["archived_attempts"] + 1, dry)
        if dry:
            break
    left = [x for x in scan() if x["status"] != "ok"]
    for x in left:
        print(f"  remaining {x['status']}: {x['cell']} ({x.get('why', '')}; reruns exhausted)", flush=True)
    print("A1.2 done: copy outputs/ and outputs_failed/ back to the laptop", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("scan", "rerun"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "scan":
        for x in scan():
            if x["status"] != "ok":
                print(x["status"], x["cell"], x.get("why", ""))
        return 0
    return rerun(a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
