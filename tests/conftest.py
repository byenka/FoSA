"""Test path setup. J3X_SRC points at the j3x source under test (a mutated copy during mutation testing, kontrak §11).
zovnet (J3 copy, read-only) and third_party always come from this Code folder."""
import os
import sys

CODE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.normpath(os.environ.get("J3X_SRC", os.path.join(CODE, "src")))
for p in (os.path.join(CODE, "src"), SRC):
    if p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, os.path.join(CODE, "src"))
sys.path.insert(0, SRC)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
