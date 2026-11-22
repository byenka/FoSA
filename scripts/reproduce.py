import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description="Run a fresh FoSA replication with historical protocol locks disabled.")
    ap.add_argument("script", help="Python entry point relative to this repository")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    target = (ROOT / a.script).resolve()
    if ROOT not in target.parents or not target.is_file() or target.suffix != ".py":
        ap.error("script must be a Python file inside this repository")
    for name in ("logs", "prereg", "results"):
        (ROOT / name).mkdir(exist_ok=True)
    env = os.environ.copy()
    env["FOSA_REPRODUCE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    print("Fresh replication: historical protocol locks are not asserted; data checks and statistical gates remain active.", flush=True)
    return subprocess.call([sys.executable, str(target), *a.args], cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
