"""FoSA: a timm Eva backbone (DINOv3 or EVA02) with retinal-frame RoPE (M1), landmark tokens (M2) and an anatomical
head (M3). Kontrak: E1, E2, E3, A1, A5, A6, A7, A8, I-1..I-10.

E1 (revised in kontrak v0.2): the library model is created by `timm.create_model` and loaded strictly from the local
pretrained file; FoSA WRAPS it (composition) instead of subclassing, so the pretrained object stays the unchanged
library class. `forward_features` follows the library flow (patch_embed -> _pos_embed -> norm_pre -> blocks -> norm)
and only (a) replaces the grid RoPE by the frame RoPE (M1) and (b) appends two landmark tokens after the patches (M2).
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .frame import eye_sign, frame_coords, landmark_rope_coords, patch_centres, rope_coords
from .heads import Head
from .rope_frame import cat_embed_from_coords, dinov3_embed

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PRETRAINED = os.path.join(ROOT, "data", "models", "pretrained")

BACKBONES = {
    "dinov3": dict(timm="vit_base_patch16_dinov3", weights="dinov3_vitb16", patch=16, rope="dinov3", size=448),
    "eva02": dict(timm="eva02_base_patch14_448", weights="eva02_b14_448", patch=14, rope="cat", size=448),
}

# Kontrak §4, "Konfigurasi yang diizinkan". The landmark SOURCE of -tmpl / -perm is a data-layer choice (data.py).
CONFIGS = {
    "M0": dict(frame=False, tokens=False, head="g"),
    "M0-z": dict(frame=False, tokens=False, head="z"),
    "M1": dict(frame=True, tokens=False, head="g"),
    "M12": dict(frame=True, tokens=True, head="g"),
    "M12-z": dict(frame=True, tokens=True, head="z"),
    "M12-r": dict(frame=True, tokens=True, head="r"),
    "M12-l": dict(frame=True, tokens=True, head="l"),
    "FoSA": dict(frame=True, tokens=True, head="r"),
    "FoSA-tmpl": dict(frame=True, tokens=True, head="r", landmarks="template"),
    "FoSA-perm": dict(frame=True, tokens=True, head="r", landmarks="perm"),
    # contract v0.6 (addendum J3X-A2, stability mechanism arms): M1 with template / permuted landmarks
    "M1-tmpl": dict(frame=True, tokens=False, head="g", landmarks="template"),
    "M1-perm": dict(frame=True, tokens=False, head="g", landmarks="perm"),
    # contract v0.7 (addendum J3X-A5): FoSA with the R0 radial lesion profile as an auxiliary TRAINING target
    "FoSA-D": dict(frame=True, tokens=True, head="r", distill=True),
}


def weights_file(wid: str) -> str:
    d = os.path.join(PRETRAINED, wid)
    for name in ("model.safetensors", "pytorch_model.bin"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"pretrained weights for {wid} not found under {d} (gate W0: scripts/fetch_weights.py)")


def create_backbone(name: str, pretrained: bool = True, size: int | None = None):
    """The unchanged library model, without classifier, loaded strictly from the local file (kontrak I-8, F3)."""
    import timm
    spec = BACKBONES[name]
    kw = dict(num_classes=0, img_size=size or spec["size"])
    if pretrained:
        kw["pretrained_cfg_overlay"] = dict(file=weights_file(spec["weights"]))
    vit = timm.create_model(spec["timm"], pretrained=pretrained, **kw)
    if vit.patch_drop is not None:
        raise ValueError("patch dropout must be off (kontrak §5)")
    if getattr(vit, "rope_mixed", False) or vit.rope is None:
        raise ValueError("backbone must use a single (non-mixed) RoPE")
    return vit


class FoSA(nn.Module):
    """forward(x (B,3,S,S), fovea (B,2), od (B,2)) -> logits. Landmarks are pixels of x (x = column, y = row)."""

    def __init__(self, config: str, backbone: str = "dinov3", n_out: int = 3, s0: float = 1.0, pretrained: bool = True,
                 size: int | None = None, head_kw: dict | None = None):
        super().__init__()
        if config not in CONFIGS:
            raise ValueError(f"config {config} is not allowed by the contract (§4)")
        cfg = CONFIGS[config]
        if cfg["tokens"] and not cfg["frame"]:
            raise ValueError("landmark tokens need the frame RoPE (kontrak §4)")
        self.config, self.backbone_name, self.s0 = config, backbone, float(s0)
        self.frame, self.tokens, self.landmark_source = cfg["frame"], cfg["tokens"], cfg.get("landmarks", "measured")
        self.size = size or BACKBONES[backbone]["size"]
        self.vit = create_backbone(backbone, pretrained, self.size)
        self.patch = BACKBONES[backbone]["patch"]
        self.grid = self.size // self.patch
        self.rope_kind = BACKBONES[backbone]["rope"]
        D = self.vit.embed_dim
        self.register_buffer("centres", patch_centres(self.grid, self.patch), persistent=False)          # A2 (float64)
        if self.tokens:                                                                                   # E2 / A6
            self.lm_tokens = nn.Parameter(torch.zeros(1, 2, D))
            nn.init.trunc_normal_(self.lm_tokens, std=0.02)
        self.head = Head(cfg["head"], D, n_out, **(head_kw or {}))                                       # E3 / A9
        self.distill = bool(cfg.get("distill", False))
        if self.distill:                                                                                  # v0.7 (A5)
            if cfg["head"] != "r":
                raise ValueError("distillation needs head r (kontrak v0.7)")
            self.teacher = nn.Linear(D, 1)

    # ---- layer decay / weight decay groups (the backbone's own map, prefixed) ----
    def group_matcher(self, coarse: bool = False):
        m = self.vit.group_matcher(coarse=coarse)

        def pre(p):
            return p.replace("^", "^vit\\.", 1) if p.startswith("^") else "^vit\\." + p

        return {k: (pre(v) if isinstance(v, str) else [(pre(p), idx) for p, idx in v]) for k, v in m.items()}

    def no_weight_decay(self):
        return {f"vit.{n}" for n in self.vit.no_weight_decay()} | ({"lm_tokens"} if self.tokens else set())

    def set_grad_checkpointing(self, enable: bool = True):
        self.vit.set_grad_checkpointing(enable)

    # ---- A5: RoPE embedding from frame coordinates ----
    def frame_embed(self, u: torch.Tensor) -> torch.Tensor:
        if self.rope_kind == "dinov3":
            return dinov3_embed(self.vit.rope, u)
        return cat_embed_from_coords(self.vit.rope, u, self.grid)

    def frame_q(self, fovea: torch.Tensor, od: torch.Tensor) -> torch.Tensor:
        """A3 per sample; landmarks are inputs (no gradient, kontrak I-9)."""
        q, valid = frame_coords(self.centres, fovea.detach().double(), od.detach().double())
        if not bool(valid.all()):
            raise ValueError("landmarks with d_OF < 1e-6 reached the model; the data layer must use the template (A3)")
        return q

    def forward_features(self, x: torch.Tensor, fovea: torch.Tensor, od: torch.Tensor):
        """-> T (B, N, D) patch tokens, q (B, N, 2) frame coordinates, landmark token outputs (B, 2, D) or None."""
        v, B = self.vit, x.shape[0]
        q = self.frame_q(fovea, od)
        t = v.patch_embed(x)                                                    # A1 (library)
        t, rope = v._pos_embed(t)                                               # prefix tokens, abs pos embed (library)
        N = t.shape[1] - v.num_prefix_tokens
        if N != self.grid * self.grid:
            raise ValueError(f"token count {N} != grid {self.grid}^2")
        if self.frame:                                                          # E1: frame RoPE replaces the grid RoPE
            sign = eye_sign(fovea.detach().double(), od.detach().double())      # A4: RoPE keeps the image handedness
            u = rope_coords(q, self.s0, sign)
            if self.tokens:
                u = torch.cat([u, landmark_rope_coords(self.s0, sign).to(u.dtype)], 1)
            rope = self.frame_embed(u)
        if self.tokens:                                                         # E2: landmark tokens after the patches
            t = torch.cat([t, self.lm_tokens.expand(B, -1, -1).to(t.dtype)], 1)
        t = v.norm_pre(t)
        for blk in v.blocks:                                                    # A7: library blocks, unchanged
            if v.grad_checkpointing and self.training and not torch.jit.is_scripting():
                t = checkpoint(blk, t, rope=rope, use_reentrant=False)
            else:
                t = blk(t, rope=rope)
        t = v.norm(t)
        npt = v.num_prefix_tokens                                               # A8
        T = t[:, npt:npt + N]
        lm_out = t[:, npt + N:] if self.tokens else None
        return T, q.float(), lm_out

    def forward(self, x, fovea, od):
        T, q, lm_out = self.forward_features(x, fovea, od)
        return self.head(T, q, lm_out)

    def forward_with_aux(self, x, fovea, od):
        """Kontrak v0.7 (training only): (DME logits identical to forward, teacher logits (B, K))."""
        if not self.distill:
            raise ValueError(f"{self.config} has no teacher read-out")
        T, q, _ = self.forward_features(x, fovea, od)
        logits, R = self.head.forward_aux(T, q)
        return logits, self.teacher(R).squeeze(-1)
