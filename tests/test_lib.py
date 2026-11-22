"""Kontrak: T-LIB-1, T-LIB-2, T-LIB-3, I-8."""
import hashlib
import json
import os

import pytest
import torch

from conftest import CODE, SRC


def test_tlib3_modules_come_from_the_source_under_test():
    import j3x
    import j3x.data
    import j3x.frame
    import j3x.heads
    import j3x.fosa
    import j3x.rope_frame
    import j3x.train
    import zovnet.frame
    for m in (j3x, j3x.frame, j3x.rope_frame, j3x.fosa, j3x.heads, j3x.data, j3x.train):
        assert os.path.normcase(os.path.abspath(m.__file__)).startswith(os.path.normcase(os.path.join(SRC, "j3x")))
    assert os.path.normcase(zovnet.frame.__file__).startswith(os.path.normcase(os.path.join(CODE, "src", "zovnet")))


def test_tlib1_timm_version_and_file_hashes():
    import timm
    ref = json.load(open(os.path.join(CODE, "configs", "timm_hashes.json"), encoding="utf-8"))
    assert timm.__version__ == ref["timm"] == "1.0.24"
    base = os.path.dirname(timm.__file__)
    for rel, h in ref["files"].items():
        assert hashlib.sha256(open(os.path.join(base, rel), "rb").read()).hexdigest() == h, rel


@pytest.mark.parametrize("bb", ["dinov3", "eva02"])
def test_tlib2_no_coordinate_augmentation_and_no_patch_dropout(bb):
    from j3x.fosa import create_backbone
    v = create_backbone(bb, pretrained=False, size=224)
    assert v.patch_drop is None
    assert not getattr(v.rope, "aug_active", False)


def test_tlib2_negative_control_augmented_rope_is_refused():
    from j3x.fosa import create_backbone
    from j3x.rope_frame import dinov3_embed
    v = create_backbone("dinov3", pretrained=False, size=224)
    v.rope.aug_active = True
    with pytest.raises(ValueError):
        dinov3_embed(v.rope, torch.zeros(1, 3, 2))


def test_i8_pretrained_backbone_loads_strictly_and_parameter_count():
    from j3x.fosa import PRETRAINED, FoSA
    if not os.path.exists(os.path.join(PRETRAINED, "dinov3_vitb16", "model.safetensors")):
        pytest.skip("gate W0 not done on this machine")
    m = FoSA("FoSA", "dinov3", pretrained=True, s0=1.38)       # strict load inside timm.create_model
    base = sum(p.numel() for p in m.vit.parameters())
    D = m.vit.embed_dim
    head = sum(p.numel() for p in m.head.parameters())
    assert sum(p.numel() for p in m.parameters()) == base + 2 * D + head
    assert head == (1 + 12) * D * 3 + 3
