import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "src"))
sys.path.insert(0, SRC)

import j3x

if os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(j3x.__file__)))) != os.path.normcase(SRC):
    raise ImportError(f"j3x shadowed: {j3x.__file__}")

from j3x.train import main

if __name__ == "__main__":
    from zovnet.runlog import run_main
    run_main(main)
