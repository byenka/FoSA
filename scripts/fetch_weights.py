from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys


WEIGHTS = {
    "dinov3_vitb16": (["timm/vit_base_patch16_dinov3.lvd1689m"], ("model.safetensors", "config.json")),
    "eva02_b14_448": (["timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"], ("model.safetensors", "config.json")),
    "swin_b_384": (["timm/swin_base_patch4_window12_384.ms_in22k_ft_in1k"], ("model.safetensors", "config.json")),
    "retfound_mae": (["YukunZhou/RETFound_mae_natureCFP", "open-eye/RETFound_MAE"], (".pth", ".safetensors", ".bin", "config.json")),
    "retfound_dinov2": (["YukunZhou/RETFound_dinov2_meh"], (".pth", ".safetensors", ".bin", "config.json")),


    "flair_resnet": (["jusiro2/FLAIR"], ("model.safetensors", "config.json")),
    "effnet_b0": (["timm/efficientnet_b0.ra_in1k"], ("model.safetensors", "config.json")),
}
DOC_PATTERNS = ("README", "LICENSE", "license")


VASCX = dict(repo="Eyened/vascx", files=["quality/quality.pt", "artery_vein/av_wsoft_patches_02_finetune.pt",
                                         "vessels/vessels_may26.pt", "disc/disc_may26.pt", "fovea/fovea_may26.pt", "README.md"])


def fetch_vascx(out: str, token: str) -> list[dict]:
    from huggingface_hub import HfApi, hf_hub_download
    rev = HfApi().model_info(VASCX["repo"], token=token).sha
    rows = []
    for rel in VASCX["files"]:
        dst = os.path.join(out, "vascx", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            shutil.copyfile(hf_hub_download(VASCX["repo"], rel, revision=rev, token=token), dst)
        rows.append(dict(path=os.path.relpath(dst).replace("\\", "/"), bytes=os.path.getsize(dst), sha256=sha256(dst),
                         repo=VASCX["repo"], revision=rev))
    return rows
TORCHVISION_RESNET50 = "resnet50-0676ba61.pth"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_token(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        tok = f.read().strip()
    if not tok:
        raise SystemExit("token file is empty")
    return tok


def fetch_repo(api, hf_hub_download, repo: str, patterns, out_dir: str, token: str) -> list[dict]:
    info = api.model_info(repo, token=token, files_metadata=True)
    rev = info.sha
    files = [s for s in info.siblings if any(p in s.rfilename for p in patterns + DOC_PATTERNS)]
    if not any(any(s.rfilename.endswith(p) for p in (".pth", ".safetensors", ".bin")) for s in files):
        raise RuntimeError(f"no weight file in {repo}")
    rows = []
    for s in files:
        dst = os.path.join(out_dir, os.path.basename(s.rfilename))
        if not (os.path.exists(dst) and s.size is not None and os.path.getsize(dst) == s.size):
            src = hf_hub_download(repo, s.rfilename, revision=rev, token=token)
            shutil.copyfile(src, dst)
        rows.append(dict(path=os.path.relpath(dst).replace("\\", "/"), bytes=os.path.getsize(dst), sha256=sha256(dst),
                         repo=repo, revision=rev))
    return rows


def register_local(out: str, wid: str, note: str) -> int:

    d = os.path.join(out, wid)
    files = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))
    if not any(f.endswith((".pth", ".safetensors", ".bin")) for f in files):
        raise SystemExit(f"ABORT: no weight file in {d}")
    man = os.path.join(out, "MANIFEST_SHA256_pretrained.tsv")
    old = {}
    if os.path.exists(man):
        with open(man, encoding="utf-8") as f:
            next(f)
            for line in f:
                p = line.rstrip("\n").split("\t")
                old[p[0]] = p
    for fn in files:
        p = os.path.join(d, fn)
        rel = os.path.relpath(p).replace("\\", "/")
        old[rel] = [rel, str(os.path.getsize(p)), sha256(p), note, "manual"]
    with open(man, "w", encoding="utf-8", newline="\n") as f:
        f.write("path\tbytes\tsha256\trepo\trevision\n")
        for k in sorted(old):
            f.write("\t".join(old[k]) + "\n")
    st = os.path.join(out, "STATUS_W0.json")
    prev = json.load(open(st, encoding="utf-8")) if os.path.exists(st) else {}
    prev[wid] = dict(ok=True, repo=note, files=files)
    with open(st, "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=1)
    print(f"{wid}: registered {len(files)} files")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--out", default="data/models/pretrained")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--register-local", nargs=2, metavar=("ID", "SOURCE_NOTE"), default=None,
                    help="register weights the user downloaded by hand into <out>/<ID>/ (hash -> manifest, STATUS ok)")
    a = ap.parse_args(argv)
    if a.register_local:
        return register_local(a.out, *a.register_local)
    from huggingface_hub import HfApi, hf_hub_download

    token = read_token(a.token_file)
    api = HfApi()
    os.makedirs(a.out, exist_ok=True)
    status, rows = {}, []
    for wid, (repos, patterns) in WEIGHTS.items():
        if a.only and wid not in a.only:
            continue
        out_dir = os.path.join(a.out, wid)
        os.makedirs(out_dir, exist_ok=True)
        errors = []
        for repo in repos:
            try:
                r = fetch_repo(api, hf_hub_download, repo, patterns, out_dir, token)
                rows += r
                status[wid] = dict(ok=True, repo=repo, files=[x["path"] for x in r])
                break
            except Exception as e:
                msg = str(e).replace(token, "<token>")
                errors.append(f"{repo}: {type(e).__name__}: {msg[:300]}")
        else:
            status[wid] = dict(ok=False, errors=errors)
        print(f"{wid}: {'OK ' + status[wid]['repo'] if status[wid]['ok'] else 'FAILED'}", flush=True)
    if a.only and "vascx" in a.only:
        try:
            rows += fetch_vascx(a.out, token)
            status["vascx"] = dict(ok=True, repo=VASCX["repo"], revision=rows[-1]["revision"])
        except Exception as e:
            status["vascx"] = dict(ok=False, errors=[f"{type(e).__name__}: {str(e).replace(token, '<token>')[:300]}"])
        print(f"vascx: {'OK' if status['vascx']['ok'] else 'FAILED'}", flush=True)

    if not a.only or "resnet50" in a.only:
        out_dir = os.path.join(a.out, "resnet50_tv")
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, TORCHVISION_RESNET50)
        try:
            if not os.path.exists(dst):
                import torch
                cache = os.path.join(torch.hub.get_dir(), "checkpoints", TORCHVISION_RESNET50)
                if not os.path.exists(cache):
                    torch.hub.load_state_dict_from_url("https://download.pytorch.org/models/" + TORCHVISION_RESNET50,
                                                       progress=False)
                shutil.copyfile(cache, dst)
            rows.append(dict(path=os.path.relpath(dst).replace("\\", "/"), bytes=os.path.getsize(dst), sha256=sha256(dst),
                             repo="torchvision ResNet50_Weights.IMAGENET1K_V1", revision=TORCHVISION_RESNET50))
            status["resnet50_tv"] = dict(ok=True)
        except Exception as e:
            status["resnet50_tv"] = dict(ok=False, errors=[f"{type(e).__name__}: {str(e)[:300]}"])
        print(f"resnet50_tv: {'OK' if status['resnet50_tv']['ok'] else 'FAILED'}", flush=True)

    man = os.path.join(a.out, "MANIFEST_SHA256_pretrained.tsv")
    old = {}
    if os.path.exists(man):
        with open(man, encoding="utf-8") as f:
            next(f)
            for line in f:
                p = line.rstrip("\n").split("\t")
                old[p[0]] = p
    for r in rows:
        old[r["path"]] = [r["path"], str(r["bytes"]), r["sha256"], r["repo"], r["revision"]]
    with open(man, "w", encoding="utf-8", newline="\n") as f:
        f.write("path\tbytes\tsha256\trepo\trevision\n")
        for k in sorted(old):
            f.write("\t".join(old[k]) + "\n")
    st = os.path.join(a.out, "STATUS_W0.json")
    prev = json.load(open(st, encoding="utf-8")) if os.path.exists(st) else {}
    prev.update(status)
    with open(st, "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=1)
    return 0 if all(v["ok"] for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
