"""SOTA comparators (kontrak §8). Kontrak: S1, S2, S3, S4, C1, F2, F3.

Every comparator is the published model, unchanged inside; only the task head is attached (F2). Weights come from
local files under data/models/pretrained (F3). Every model takes (x, fovea, od) like FoSA so that one training loop
serves all arms; models that ignore landmarks simply do not read them (S1, S2, S3, C1, S4-g).

S1 RETFound-MAE ViT-L/16 (Zhou et al., Nature 2023): timm VisionTransformer, global average pooling + fc_norm (the
   RETFound fine-tuning head), position embedding resampled to the input grid by timm.
S2 RETFound-DINOv2 ViT-L/14 (Zhou et al. 2025): timm vit_large_patch14_dinov2 with the official checkpoint.
S3 EVA02-B/14 448: timm model with its own classifier (avg pool + fc_norm + Linear), grid RoPE unchanged.
S4 Swin-B/4 w12 384: the J3 A22F SwinZone (heads g and z), unchanged code in third_party/a22f.
C1 CANet (Li et al., IEEE TMI 2020): official code third_party/canet (commit 5a070e3), ResNet-50, crossCBAM, choice
   "both", DR head (2 classes, referable) + DME head (3 classes), loss l1 + l2 + lambda (l3 + l4), lambda = 0.25.
"""
from __future__ import annotations

import importlib
import os
import sys

import numpy as np
import torch
import torch.nn as nn

from .frame import frame_coords, patch_centres
from .heads import zone_weights_torch
from .fosa import PRETRAINED, ROOT, weights_file

THIRD = os.path.join(ROOT, "third_party")
SOTA = ("S1", "S2", "S3", "S4-g", "S4-z", "C1", "S5", "S6")
SIZES = {"S1": 448, "S2": 448, "S3": 448, "S4-g": 384, "S4-z": 384, "C1": 448, "S5": 512, "S6": 448}
# contract v0.6 (addendum J3X-A4): S5 FLAIR (Silva-Rodriguez et al., MedIA 2024/25; ResNet-50 vision encoder of the authors'
# checkpoint jusiro2/FLAIR, official preprocessing: 512 px, [0, 1] intensities, no mean/std), S6 EfficientNet-B0 (timm
# efficientnet_b0.ra_in1k, ImageNet statistics, 448 px as the shared protocol F1)
CANET_COMMIT = "5a070e3f3bede967358c5d34d85e7b1e2eb63d43"


def _prefix_matcher(m: dict, prefix: str) -> dict:
    def pre(p):
        return p.replace("^", f"^{prefix}\\.", 1) if p.startswith("^") else f"^{prefix}\\." + p
    return {k: (pre(v) if isinstance(v, str) else [(pre(p), idx) for p, idx in v]) for k, v in m.items()}


def _find_ckpt(wid: str) -> str:
    d = os.path.join(PRETRAINED, wid)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"{d} missing (gate W0)")
    c = [f for f in os.listdir(d) if f.endswith((".pth", ".pt", ".bin", ".safetensors"))]
    if len(c) != 1:
        raise FileNotFoundError(f"expected one checkpoint in {d}, found {c}")
    return os.path.join(d, c[0])


def _load_state(path: str) -> dict:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("model", "teacher", "state_dict", "model_state"):
        if isinstance(ck, dict) and k in ck and isinstance(ck[k], dict):
            ck = ck[k]
            break
    # key hygiene of the official RETFound main_finetune.py (third_party/retfound_official): strip backbone., map the
    # SwiGLU names of DINOv2 to timm's fc1 / fc2
    out = {}
    for k, v in ck.items():
        k = k.replace("module.", "", 1).replace("backbone.", "").replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2.")
        out[k] = v
    return out


# pretraining-only tensors of the released checkpoints (MAE decoder, DINO/iBOT heads, mask token): never loaded
PRETRAIN_ONLY = ("decoder", "mask_token", "dino_head", "ibot_head", "head.")


class TimmClassifier(nn.Module):
    """S1, S2, S3: a timm model with its own classifier head (num_classes = n_out)."""

    def __init__(self, sid: str, n_out: int, pretrained: bool = True, size: int = 448):
        super().__init__()
        import timm
        from timm.layers import resample_abs_pos_embed
        self.sid, self.load_report = sid, {}
        if sid == "S3":
            kw = dict(pretrained_cfg_overlay=dict(file=weights_file("eva02_b14_448"))) if pretrained else {}
            self.net = timm.create_model("eva02_base_patch14_448", pretrained=pretrained, num_classes=n_out, img_size=size, **kw)
            return
        name = {"S1": "vit_large_patch16_224", "S2": "vit_large_patch14_dinov2"}[sid]
        extra = dict(global_pool="avg") if sid == "S1" else {}
        self.net = timm.create_model(name, pretrained=False, num_classes=n_out, img_size=size, **extra)
        if not pretrained:
            return
        sd = _load_state(_find_ckpt({"S1": "retfound_mae", "S2": "retfound_dinov2"}[sid]))
        dropped = sorted(k for k in sd if k.startswith(PRETRAIN_ONLY))
        sd = {k: v for k, v in sd.items() if not k.startswith(PRETRAIN_ONLY)}
        if "pos_embed" in sd and sd["pos_embed"].shape != self.net.pos_embed.shape:
            npt = 0 if getattr(self.net, "no_embed_class", False) else self.net.num_prefix_tokens
            sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=self.net.patch_embed.grid_size,
                                                     num_prefix_tokens=npt)
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        allowed_missing = {"head.weight", "head.bias", "fc_norm.weight", "fc_norm.bias"}
        allowed_unexpected = {"norm.weight", "norm.bias", "fc_norm.weight", "fc_norm.bias"}
        bad_m = sorted(set(missing) - allowed_missing)
        bad_u = sorted(set(unexpected) - allowed_unexpected)
        if bad_m or bad_u:
            raise RuntimeError(f"{sid}: checkpoint does not match the architecture: missing {bad_m[:5]}, unexpected {bad_u[:5]}")
        self.load_report = dict(missing=sorted(missing), unexpected=sorted(unexpected), n_loaded=len(sd) - len(unexpected),
                                n_dropped_pretrain_only=len(dropped))

    def group_matcher(self, coarse=False):
        return _prefix_matcher(self.net.group_matcher(coarse=coarse), "net")

    def no_weight_decay(self):
        return {f"net.{n}" for n in self.net.no_weight_decay()}

    def set_grad_checkpointing(self, enable=True):
        self.net.set_grad_checkpointing(enable)

    def forward(self, x, fovea=None, od=None):
        return self.net(x)


class SwinZoneAdapter(nn.Module):
    """S4-g / S4-z: the J3 A22F SwinZone, unchanged; zone weights from the item's landmarks (A22F definition)."""

    def __init__(self, head: str, n_out: int = 3, pretrained: bool = True):
        super().__init__()
        import timm
        sys.path.insert(0, os.path.join(THIRD, "a22f"))
        try:
            mod = importlib.import_module("a22f_model")
        finally:
            sys.path.pop(0)
        if os.path.normcase(os.path.dirname(os.path.abspath(mod.__file__))) != os.path.normcase(os.path.join(THIRD, "a22f")):
            raise ImportError(f"a22f_model shadowed: {mod.__file__}")
        if n_out != mod.N_CLASSES:
            raise ValueError("SwinZone is a 3-class DME model")
        self.net = mod.SwinZone(head, pretrained=False)
        if pretrained:
            bb = timm.create_model(mod.TIMM_NAME, pretrained=True, num_classes=0,
                                   pretrained_cfg_overlay=dict(file=weights_file("swin_b_384")))
            self.net.backbone.load_state_dict(bb.state_dict(), strict=True)
        self.head = head
        self.register_buffer("centres", patch_centres(mod.GRID, mod.SIZE // mod.GRID), persistent=False)

    def zone_W(self, fovea, od):
        q, valid = frame_coords(self.centres, fovea.detach().double(), od.detach().double())
        if not bool(valid.all()):
            raise ValueError("invalid landmarks reached the model")
        return zone_weights_torch(q)

    def group_matcher(self, coarse=False):
        return _prefix_matcher(self.net.group_matcher(coarse=coarse), "net")

    def no_weight_decay(self):
        return {f"net.backbone.{n}" for n in self.net.backbone.no_weight_decay()}

    def set_grad_checkpointing(self, enable=True):
        self.net.set_grad_checkpointing(enable)

    def forward(self, x, fovea, od):
        W = self.zone_W(fovea, od) if self.head == "z" else None
        return self.net(x, W)


def import_canet():
    """The official CANet modules, imported from third_party/canet only (no shadowing; T-LIB-3)."""
    root = os.path.join(THIRD, "canet")
    for k in [k for k in sys.modules if k == "models" or k.startswith("models.")]:
        del sys.modules[k]
    sys.path.insert(0, root)
    try:
        mod = importlib.import_module("models.resnet50")
    finally:
        sys.path.pop(0)
    if os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(mod.__file__)))) != os.path.normcase(root):
        raise ImportError(f"CANet shadowed: {mod.__file__}")
    return mod


class CANetAdapter(nn.Module):
    """C1: official CANet (crossCBAM, choice both). forward -> (dr, dme, dr_specific, dme_specific) logits."""

    def __init__(self, pretrained: bool = True, lam: float = 0.25):
        super().__init__()
        mod = import_canet()
        self.net = mod.resnet50(num_classes=2, multitask=True, crossCBAM=True, choice="both")
        self.lam = lam
        if pretrained:                                    # as baseline.py: keep the keys the model has, drop fc
            sd = torch.load(_find_ckpt("resnet50_tv"), map_location="cpu", weights_only=True)
            md = self.net.state_dict()
            keep = {k: v for k, v in sd.items() if k in md and not k.startswith("fc.")}
            md.update(keep)
            self.net.load_state_dict(md)
            self.load_report = dict(n_loaded=len(keep))

    def group_matcher(self, coarse=False):
        return dict(stem=r"^net\.conv1|^net\.bn1", blocks=[(r"^net\.layer(\d+)", None)])

    def no_weight_decay(self):
        return set()

    def set_grad_checkpointing(self, enable=True):
        pass

    def forward(self, x, fovea=None, od=None):
        return self.net(x)

    def loss(self, out, y_dme, y_dr, ce):
        dr, dme, dr_s, dme_s = out
        return ce(dr, y_dr) + ce(dme, y_dme) + self.lam * (ce(dr_s, y_dr) + ce(dme_s, y_dme))

    @staticmethod
    def dme_logits(out):
        return out[1]


class FLAIRAdapter(nn.Module):
    """S5: the FLAIR vision encoder (torchvision ResNet-50, fc = Identity, 2048-d pooled feature, as the official
    VisionModel) loaded from the authors' checkpoint; the projection head and the text encoder are not used; task head =
    Linear(2048, n_out). Official preprocessing: intensities in [0, 1], no mean/std (pretrained_cfg below)."""

    PREFIX = "vision_model.model."

    def __init__(self, n_out: int = 3, pretrained: bool = True):
        super().__init__()
        import torchvision
        self.net = torchvision.models.resnet50(weights=None)
        self.net.fc = nn.Identity()
        self.net.pretrained_cfg = dict(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
        self.head = nn.Linear(2048, n_out)
        self.load_report = {}
        if pretrained:
            sd = _load_state(_find_ckpt("flair_resnet"))
            vis = {k[len(self.PREFIX):]: v for k, v in sd.items() if k.startswith(self.PREFIX)}
            missing, unexpected = self.net.load_state_dict(vis, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"S5: FLAIR vision weights do not match ResNet-50: missing {missing[:5]}, unexpected {unexpected[:5]}")
            self.load_report = dict(n_loaded=len(vis), n_ignored=len(sd) - len(vis))

    def group_matcher(self, coarse=False):
        return dict(stem=r"^net\.conv1|^net\.bn1", blocks=[(r"^net\.layer(\d+)", None)])

    def no_weight_decay(self):
        return set()

    def set_grad_checkpointing(self, enable=True):
        pass

    def forward(self, x, fovea=None, od=None):
        return self.head(self.net(x))


class EffNetClassifier(TimmClassifier):
    """S6: timm efficientnet_b0.ra_in1k with its own classifier (num_classes = n_out), weights from the local file."""

    def __init__(self, n_out: int = 3, pretrained: bool = True, size: int = 448):
        nn.Module.__init__(self)
        import timm
        self.sid, self.load_report = "S6", {}
        kw = dict(pretrained_cfg_overlay=dict(file=weights_file("effnet_b0"))) if pretrained else {}
        self.net = timm.create_model("efficientnet_b0.ra_in1k", pretrained=pretrained, num_classes=n_out, **kw)

    def no_weight_decay(self):
        return set()               # timm EfficientNet defines none; 1-D parameters are excluded by timm's layer-decay groups

    def set_grad_checkpointing(self, enable=True):
        pass


def build_sota(sid: str, n_out: int = 3, pretrained: bool = True):
    if sid not in SOTA:
        raise ValueError(f"unknown comparator {sid}")
    if sid in ("S1", "S2", "S3"):
        return TimmClassifier(sid, n_out, pretrained, SIZES[sid])
    if sid in ("S4-g", "S4-z"):
        return SwinZoneAdapter(sid[-1], n_out, pretrained)
    if sid == "S5":
        return FLAIRAdapter(n_out, pretrained)
    if sid == "S6":
        return EffNetClassifier(n_out, pretrained, SIZES[sid])
    return CANetAdapter(pretrained)
