import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
from j3x import a5 as A5
from read_a4 import verify_lock

assert os.path.normcase(os.path.dirname(A5.__file__)) == os.path.normcase(os.path.join(ROOT, "src", "j3x"))

if __name__ == "__main__":
    verify_lock("A5")
    out = A5.read_dev()
    print(json.dumps(dict(decision=out["decision"], fgadr_v2_minus_rf=out["fgadr"]["v2_minus_rf_loc"],
                          oefi_v2_minus_rf=out["oefi_gradable"]["v2_minus_rf_ref"], pool_v2_minus_rf=out["pool"]["v2_minus_rf_loc_shift"]), indent=1))
