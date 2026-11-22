import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
TESTS = ("test_frame.py", "test_rope.py", "test_heads.py", "test_fosa.py")


def main():
    ap = argparse.ArgumentParser(description="Check the released FoSA architecture using its executable tests.")
    ap.parse_args()
    paths = [ROOT / "tests" / name for name in TESTS]
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"Missing architecture tests: {missing}")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    print("Checking frame geometry, rotary embeddings, pooling heads, and FoSA model invariants.", flush=True)
    return subprocess.call([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *map(str, paths)],
                           cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
