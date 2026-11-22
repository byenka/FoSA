import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from j3x import a4 as A
from read_a4 import verify_lock

assert os.path.normcase(os.path.dirname(A.__file__)) == os.path.normcase(os.path.join(ROOT, "src", "j3x"))

if __name__ == "__main__":
    verify_lock("A3")
    out = A.read_a3()
    print("FGADR fusion", out["fgadr_loc_primary"]["auc"], "GO_fusion", out["fgadr_loc_primary"]["GO_fusion"])
