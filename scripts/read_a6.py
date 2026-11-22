import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
from j3x import a6 as A6
from read_a4 import verify_lock

assert os.path.normcase(os.path.dirname(A6.__file__)) == os.path.normcase(os.path.join(ROOT, "src", "j3x"))

if __name__ == "__main__":
    verify_lock("A6")
    out = A6.read_a6()
    pr = out["primary_T_ref"]
    print(json.dumps(dict(decision=out["decision"], population=out["population"], n=pr["n"], positives=pr["positives"],
                          auc={k: round(v, 4) for k, v in pr["auc"].items()}), indent=1))
