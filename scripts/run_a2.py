import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from j3x import a2 as A


def command(plan, m, lr, s, k):
    return [sys.executable, os.path.join(ROOT, "scripts", "train_j3x.py"), "cv", "--model", m, "--backbone", plan["backbone"],
            "--fold", str(k), "--lr", repr(lr), "--seed", str(s), "--out-root", os.path.join(ROOT, plan["out_root"], f"s{s}")]


def main(argv=None, popen=subprocess.Popen):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args(argv)
    plan = A.load_plan(ROOT)
    if not a.dry_run and not os.path.exists(os.path.join(ROOT, "prereg", "LOCKED_A2")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_A2 missing: the A2 addendum must be locked before any A2 cell runs")
    todo = [c for c in A.cells(plan) if not os.path.exists(os.path.join(A.cell_dir(ROOT, plan, c[1], c[2], c[3], c[4]), "DONE"))]
    print(f"A2: {len(A.cells(plan))} cells, {len(todo)} to run, jobs {a.jobs}", flush=True)
    if a.dry_run:
        for c in todo:
            print("  ", " ".join(command(plan, *c[1:])[2:]))
        return 0
    running, failed = [], []
    while todo or running:
        while todo and len(running) < a.jobs and not failed:
            c = todo.pop(0)
            log = open(os.path.join(ROOT, "logs", f"a2_{c[1]}_{c[2]:g}_s{c[3]}.log"), "w", encoding="utf-8")
            running.append((c, popen(command(plan, *c[1:]), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log))
            print(f"start {c[1]} lr {c[2]:g} seed {c[3]} fold {c[4]}", flush=True)
        for item in list(running):
            c, p, log = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                print(f"end {c[1]} lr {c[2]:g} seed {c[3]} rc {p.returncode}", flush=True)
                if p.returncode != 0:
                    failed.append(c)
        if failed and not running:
            break
        time.sleep(5)
    if failed:
        raise SystemExit(f"ABORT: {len(failed)} A2 cell(s) crashed, e.g. {failed[0]}")
    print("A2 done: copy outputs_a2/ back to the laptop; `python scripts/read_a2.py` (once)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
