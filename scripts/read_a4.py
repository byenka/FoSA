import hashlib
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from j3x import a4 as A

assert os.path.normcase(os.path.dirname(A.__file__)) == os.path.normcase(os.path.join(ROOT, "src", "j3x"))


def verify_lock(aid):
    if os.environ.get("FOSA_REPRODUCE") == "1":
        return
    lock = os.path.join(ROOT, "prereg", f"LOCK_J3X-{aid}.txt")
    if not os.path.exists(lock):
        raise SystemExit(f"ABORT: {lock} missing")
    bad = []
    for line in open(lock, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        h, p = line.rstrip("\n").split(" *", 1)
        f = os.path.join(ROOT, p)
        if not os.path.exists(f) or hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
            bad.append(p)
    if bad:
        raise SystemExit(f"ABORT: {len(bad)} locked files changed since the {aid} lock, e.g. {bad[:3]}")


if __name__ == "__main__":
    verify_lock("A4")
    out = A.read_a4()
    fg, oe = out["fgadr"], out["oefi"]["gradable"]
    print("FGADR E-FG1", fg["E_FG1_loc_rf_vs_m0"], "\nOEFI E-OE1", oe["E_OE1_ref_rf_vs_m0"], "\n", out["generalisation"])
