"""Kontrak: §8 S1, S2, F3, I-8 (comparators load their released checkpoints exactly). Skipped where W0 is not done."""
import os

import pytest
import torch

from j3x.fosa import PRETRAINED


@pytest.mark.parametrize("sid,wid,fname,key,n_loaded", [
    ("S1", "retfound_mae", "RETFound_mae_natureCFP.pth", ("model", "blocks.5.attn.qkv.weight"), 292),
    ("S2", "retfound_dinov2", "RETFound_dinov2_meh.pth", ("teacher", "backbone.blocks.5.attn.qkv.weight"), 342),
])
def test_released_checkpoint_loads_into_the_comparator(sid, wid, fname, key, n_loaded):
    p = os.path.join(PRETRAINED, wid, fname)
    if not os.path.exists(p):
        pytest.skip(f"{wid} not on this machine (gate W0)")
    from j3x.sota import TimmClassifier
    m = TimmClassifier(sid, 3, pretrained=True, size=448)
    rep = m.load_report
    assert set(rep["missing"]) <= {"head.weight", "head.bias", "fc_norm.weight", "fc_norm.bias"}
    assert rep["n_loaded"] == n_loaded
    ck = torch.load(p, map_location="cpu", weights_only=False)[key[0]]
    assert torch.equal(m.net.blocks[5].attn.qkv.weight, ck[key[1]])
    grid = 448 // m.net.patch_embed.patch_size[0]
    assert m.net.pos_embed.shape[1] == grid * grid + 1


def test_s5_flair_vision_encoder_loads_exactly_and_uses_the_official_preprocessing():
    """Contract v0.6 (A4): every ResNet-50 tensor of the FLAIR checkpoint (vision_model.model.*) is loaded; the projection
    head and the text encoder are not; intensities in [0, 1] without mean/std (official FLAIR preprocess_image)."""
    p = os.path.join(PRETRAINED, "flair_resnet", "model.safetensors")
    if not os.path.exists(p):
        pytest.skip("FLAIR weights not on this machine")
    from safetensors.torch import load_file
    from j3x.sota import SIZES, FLAIRAdapter
    from j3x.train import build
    m = FLAIRAdapter(3, pretrained=True)
    sd = load_file(p)
    vis = {k: v for k, v in sd.items() if k.startswith("vision_model.model.")}
    assert m.load_report["n_loaded"] == len(vis) == len(m.net.state_dict())
    assert torch.equal(m.net.layer3[2].conv2.weight, sd["vision_model.model.layer3.2.conv2.weight"])
    assert torch.equal(m.net.bn1.running_mean, sd["vision_model.model.bn1.running_mean"])
    _, size, mean, std = build("S5", "dinov3", 3, True, 1.38)
    assert (size, mean, std) == (SIZES["S5"], (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)) and size == 512
    m.eval()
    assert m(torch.zeros(1, 3, 64, 64)).shape == (1, 3)


def test_s6_effnet_b0_loads_the_local_timm_weights():
    p = os.path.join(PRETRAINED, "effnet_b0", "model.safetensors")
    if not os.path.exists(p):
        pytest.skip("EfficientNet-B0 weights not on this machine")
    from safetensors.torch import load_file
    from j3x.sota import EffNetClassifier
    m = EffNetClassifier(3, pretrained=True)
    sd = load_file(p)
    assert torch.equal(m.net.conv_stem.weight, sd["conv_stem.weight"])
    assert torch.equal(m.net.blocks[3][1].conv_pw.weight, sd["blocks.3.1.conv_pw.weight"])
    assert m.net.classifier.out_features == 3
    assert m.group_matcher()                                              # layer decay groups exist
