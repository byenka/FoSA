import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
import run_a4 as RA4

ITEMS = os.path.join(ROOT, "data", "external", "j3x_items_a6.csv")


def cells():
    return RA4.final_cells(RA4.plan())


def main(argv=None, run=subprocess.run):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not a.dry_run and not os.path.exists(os.path.join(ROOT, "prereg", "LOCKED_A6")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_A6 missing: addendum J3X-A6 must be locked first")
    cs = cells()
    if len(cs) != 27:
        raise SystemExit(f"ABORT: {len(cs)} final cells, expected 27 (9 models x 3 seeds)")
    for c in cs:
        tag = os.path.relpath(c, ROOT).replace("\\", "/").split("/dme/")[1]
        out = os.path.join(ROOT, "outputs_a6", "pred", tag)
        if os.path.exists(os.path.join(out, "DONE")):
            continue
        print(("dry " if a.dry_run else "apply ") + tag, flush=True)
        if a.dry_run:
            continue
        if not os.path.exists(os.path.join(c, "last.pt")):
            raise SystemExit(f"ABORT: no last.pt in {c}")
        r = run([sys.executable, os.path.join(ROOT, "scripts", "predict_j3x.py"), "--cell", c, "--items", ITEMS, "--out", out], cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"ABORT: apply failed for {tag}")
    print("A6 apply done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
