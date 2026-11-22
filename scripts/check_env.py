import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FORBIDDEN = ("dme_raw", "dme_images.csv", "messidor_data.csv", "c. RFMiD_Testing_Labels.csv", "Annotation_Base",
             "IDRiD_Disease Grading_Testing", "token-huggingface")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", action="store_true", help="also require HF_HUB_OFFLINE=1 and no forbidden label file")
    ap.add_argument("--skip-weights", action="store_true")
    a = ap.parse_args()
    fails = []
    import platform

    import numpy
    import timm
    import torch
    print(f"python {platform.python_version()}  torch {torch.__version__}  timm {timm.__version__}  numpy {numpy.__version__}")
    print(f"cuda {torch.cuda.is_available()}  device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}  "
          f"bf16 {torch.cuda.is_available() and torch.cuda.is_bf16_supported()}")
    ref = json.load(open(os.path.join(ROOT, "configs", "timm_hashes.json"), encoding="utf-8"))
    if timm.__version__ != ref["timm"]:
        fails.append(f"timm {timm.__version__} != {ref['timm']}")
    for rel, h in ref["files"].items():
        if sha(os.path.join(os.path.dirname(timm.__file__), rel)) != h:
            fails.append(f"timm file changed: {rel}")
    if not a.skip_weights:
        man = os.path.join(ROOT, "data", "models", "pretrained", "MANIFEST_SHA256_pretrained.tsv")
        if not os.path.exists(man):
            fails.append("pretrained manifest missing (gate W0)")
        else:
            rows = [l.rstrip("\n").split("\t") for l in open(man, encoding="utf-8")][1:]
            for path, nbytes, h, *_ in rows:
                p = os.path.join(ROOT, path)
                if not os.path.exists(p) or os.path.getsize(p) != int(nbytes) or sha(p) != h:
                    fails.append(f"weight missing or changed: {path}")
            print(f"pretrained files checked: {len(rows)}")
        st = os.path.join(ROOT, "data", "models", "pretrained", "STATUS_W0.json")
        if os.path.exists(st):
            missing = [k for k, v in json.load(open(st, encoding="utf-8")).items() if not v.get("ok")]
            if missing:
                print(f"WARNING: W0 incomplete for {missing} (comparator unavailable until access is granted, kontrak F5)")
    if a.server:
        if os.environ.get("HF_HUB_OFFLINE") != "1":
            fails.append("HF_HUB_OFFLINE is not 1")
        for dp, dn, fn in os.walk(os.path.join(ROOT, "data")):
            for n in dn + fn:
                if any(f in n for f in FORBIDDEN):
                    fails.append(f"forbidden file on the server: {os.path.join(dp, n)}")
    for f in fails:
        print("FAIL", f)
    print("ENV OK" if not fails else f"ENV FAILED ({len(fails)})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
