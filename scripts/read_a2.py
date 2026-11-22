import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from j3x import a2 as A

assert os.path.normcase(os.path.dirname(A.__file__)) == os.path.normcase(os.path.join(ROOT, "src", "j3x"))

if __name__ == "__main__":
    out = A.run()
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=1))
