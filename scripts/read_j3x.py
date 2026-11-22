import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "src"))
sys.path.insert(0, SRC)
import j3x

if os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(j3x.__file__)))) != os.path.normcase(SRC):
    raise ImportError(f"j3x shadowed: {j3x.__file__}")
from j3x import reader


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("gate", "run"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "gate":
        rec = reader.gate()
        print(json.dumps(dict(verdict=rec["verdict"], premise=rec["premise"], null={k: v for k, v in rec["null"].items() if k != "reps"}),
                         indent=1, default=float))
        return 0 if rec["verdict"] == "PASS" else 1
    out = reader.run()
    print(json.dumps(dict(primary=out["primary"]["decision"], sota={s: (v["diff"], v["p_holm"]) for s, v in out["sota"].items()},
                          messidor2_E1=out["external"]["messidor2"]["E1"]), indent=1, default=float))
    return 0


if __name__ == "__main__":
    from zovnet.runlog import run_main
    run_main(lambda: sys.exit(main()), "read_j3x")
