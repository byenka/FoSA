"""Image models of Tables 2-3 (prereg K1; hypotheses H3, H4): 5-class DR classifiers on the J1 images.
Each model only has to deliver per-image class probabilities; the stacking (scripts/stack_h3.py) does the rest.

name          timm backbone                                    input  weights
j1_convnext   convnext_base.fb_in22k                           512    J1 student checkpoint (I1; inference only)
swin_b        swin_base_patch4_window12_384.ms_in22k_ft_in1k   384    timm / Hugging Face (I2)
dinov2_b      vit_base_patch14_dinov2.lvd142m                  392    timm / Hugging Face (I3)
retfound      vit_large_patch16_224, MAE weights, avg pool     224    RETFound_mae_natureCFP.pth (I4; gated HF, CC BY-NC)
retclip       vit_base_patch16_clip_quickgelu_224              224    ret-clip.pt (V1; Chinese-CLIP format, module.visual.*)
eyeclip       vit_base_patch32_clip_quickgelu_224              224    eyeclip_visual.pt (V2 candidate, REJECTED by A3 probe)
vilref        vit_base_patch16_clip_quickgelu_224              224    vilref_vit.pt (V2 per addendum A4; Chinese-CLIP format)
tiny_test     resnet10t                                         64    random (unit tests only)
V1 / V2: only the VISUAL encoder of the CLIP checkpoint is loaded (OpenAI-CLIP layout, converted by timm's
_convert_openai_clip); the CLIP projection, the text tower and EyeCLIP's reconstruction decoder are dropped; a new
5-class head sits on the class token, as for the other models.
"""

from __future__ import annotations

import torch

SPECS = {
    "j1_convnext": dict(timm="convnext_base.fb_in22k", size=512, pretrained=False),
    "swin_b": dict(timm="swin_base_patch4_window12_384.ms_in22k_ft_in1k", size=384, pretrained=True),
    "dinov2_b": dict(timm="vit_base_patch14_dinov2.lvd142m", size=392, pretrained=True, kw=dict(img_size=392)),
    "retfound": dict(timm="vit_large_patch16_224", size=224, pretrained=False,
                     kw=dict(global_pool="avg", drop_path_rate=0.2)),
    "retclip": dict(timm="vit_base_patch16_clip_quickgelu_224", size=224, pretrained=False, clip_prefix="module.visual."),
    "eyeclip": dict(timm="vit_base_patch32_clip_quickgelu_224", size=224, pretrained=False, clip_prefix="visual."),
    "vilref": dict(timm="vit_base_patch16_clip_quickgelu_224", size=224, pretrained=False, clip_prefix="module.visual."),
    "tiny_test": dict(timm="resnet10t", size=64, pretrained=False),
}
CLIP_VISUAL = ("class_embedding", "positional_embedding", "conv1.", "ln_pre.", "transformer.resblocks.", "ln_post.")


def build_image_model(name: str, weights: str | None = None, num_classes: int = 5):
    """-> (model, input size). `weights`: a local checkpoint (J1 student, RETFound); otherwise timm pretrained."""
    import timm

    spec = SPECS[name]
    model = timm.create_model(spec["timm"], pretrained=spec["pretrained"] and not weights, num_classes=num_classes,
                              **spec.get("kw", {}))
    if weights and "clip_prefix" in spec:
        load_clip_visual(model, weights, spec["clip_prefix"])
    elif weights:
        load_weights(model, weights, keep_head=(name == "j1_convnext"))
    return model, spec["size"]


def load_clip_visual(model, path: str, prefix: str):
    """Visual tower of a CLIP checkpoint (OpenAI layout under `prefix`) -> timm ViT; everything else dropped."""
    from timm.models.vision_transformer import _convert_openai_clip

    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ck and isinstance(ck[key], dict):
                ck = ck[key]
                break
    vis = {"visual." + k[len(prefix):]: v.float() for k, v in ck.items()
           if k.startswith(prefix) and k[len(prefix):].startswith(CLIP_VISUAL)}
    if not vis:
        raise RuntimeError(f"{path}: no CLIP visual weights under prefix {prefix!r}")
    res = model.load_state_dict(_convert_openai_clip(vis, model), strict=False)
    bad = [k for k in res.missing_keys if not k.startswith("head")] + list(res.unexpected_keys)
    if bad:
        raise RuntimeError(f"{path}: visual tower does not match {type(model).__name__}: {bad[:6]}")
    return res


def load_weights(model, path: str, keep_head: bool):
    """Load a checkpoint; stops if anything but the classification head (or the MAE leftovers) does not match."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ck and isinstance(ck[key], dict):
                ck = ck[key]
                break
    sd = {k.replace("module.", "", 1): v for k, v in ck.items()}
    if not keep_head:
        sd = {k: v for k, v in sd.items() if not k.startswith(("head.", "fc.", "classifier."))}
    sd = {k: v for k, v in sd.items() if not k.startswith(("decoder", "mask_token"))}   # MAE pre-training parts
    res = model.load_state_dict(sd, strict=False)
    allowed_missing = set() if keep_head else {k for k in res.missing_keys if k.startswith(("head", "fc_norm"))}
    bad_missing = [k for k in res.missing_keys if k not in allowed_missing]
    bad_unexpected = [k for k in res.unexpected_keys if not k.startswith("norm.")]   # MAE norm unused with avg pool
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"{path}: missing {bad_missing[:5]} unexpected {bad_unexpected[:5]}")
    return res
