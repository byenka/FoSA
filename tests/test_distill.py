"""FoSA-D (kontrak v0.7, addendum J3X-A5): teacher profile (differential vs a naive loop, invariance to the training
augmentation with a negative control), shared pooling of the auxiliary read-out, gradient routing, data-layer target, and the
teacher points against the R0 scores."""
import math
import os

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import CODE, SRC
from j3x import data as D
from j3x import heads as H
from j3x import teacher as TE
from j3x.fosa import CONFIGS, FoSA

assert os.path.normcase(os.path.dirname(TE.__file__)) == os.path.normcase(os.path.join(SRC, "j3x"))   # the source under test


def naive(points, scores, fovea, od):
    d = math.hypot(od[0] - fovea[0], od[1] - fovea[1])
    out = []
    for k in range(H.RADIAL_K):
        mu, best = k * H.RADIAL_DELTA, 0.0
        for (x, y), s in zip(points, scores):
            r = math.hypot(x - fovea[0], y - fovea[1]) / d
            best = max(best, min(max(s, 0.0), 1.0) * math.exp(-(r - mu) ** 2 / (2 * H.RADIAL_SIGMA ** 2)))
        out.append(best)
    return np.array(out)


def test_profile_equals_naive_and_edge_cases():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(1, 30))
        p, s = rng.uniform(0, 1024, (n, 2)), rng.uniform(0, 1, n)
        f, o = rng.uniform(300, 700, 2), rng.uniform(100, 900, 2)
        assert np.allclose(TE.radial_profile(p, s, f, o), naive(p, s, f, o), atol=1e-6)
    assert not TE.radial_profile(np.zeros((0, 2)), np.zeros(0), [500, 500], [800, 500]).any()
    with pytest.raises(ValueError):
        TE.radial_profile([[1, 1]], [0.5], [500, 500], [500, 500])
    # a lesion at the fovea peaks in bin 0; one at 1 d_OF peaks in bin 8 (= 1 / 0.125)
    f, o = [500.0, 500.0], [800.0, 500.0]
    assert int(np.argmax(TE.radial_profile([[500, 500]], [0.9], f, o))) == 0
    assert int(np.argmax(TE.radial_profile([[800, 500]], [0.9], f, o))) == 8


def test_profile_is_invariant_to_the_augmentation_and_not_to_a_broken_one():
    rng = np.random.default_rng(1)
    p, s = rng.uniform(200, 800, (12, 2)), rng.uniform(0, 1, 12)
    lm = dict(fovea_xy=[520.0, 510.0], od_xy=[790.0, 470.0])
    ref = TE.radial_profile(p, s, lm["fovea_xy"], lm["od_xy"])
    for flip, ang in ((True, 0.0), (False, 6.5), (True, -7.0)):
        q = np.array([D.transform_point(x, flip, ang) for x in p])
        lt = D.transform_lm(lm, flip, ang)
        assert np.allclose(TE.radial_profile(q, s, lt["fovea_xy"], lt["od_xy"]), ref, atol=1e-5)
        # negative control: moving the lesions but not the landmarks must change the profile
        if ang:
            assert not np.allclose(TE.radial_profile(q, s, lm["fovea_xy"], lm["od_xy"]), ref, atol=1e-3)


def test_head_forward_aux_shares_the_pooling():
    torch.manual_seed(0)
    h = H.Head("r", 16, 3)
    T, q = torch.randn(2, 25, 16), torch.randn(2, 25, 2)
    logits, R = h.forward_aux(T, q)
    assert torch.allclose(logits, h(T, q), atol=1e-6) and R.shape == (2, H.RADIAL_K, 16)
    with pytest.raises(ValueError):
        H.Head("g", 16, 3).forward_aux(T, q)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return FoSA("FoSA-D", "dinov3", 3, s0=1.38, pretrained=False, size=64).eval()


def batch(B=2, S=64):
    torch.manual_seed(1)
    return torch.randn(B, 3, S, S), torch.tensor([[30.0, 33.0], [34.0, 30.0]]), torch.tensor([[50.0, 30.0], [12.0, 31.0]])


def test_forward_with_aux_logits_equal_forward(model):
    x, f, o = batch()
    with torch.no_grad():
        lg, aux = model.forward_with_aux(x, f, o)
        assert torch.allclose(lg, model(x, f, o), atol=1e-5) and aux.shape == (2, H.RADIAL_K)


def test_aux_loss_reaches_the_backbone_and_only_distill_has_a_teacher(model):
    x, f, o = batch()
    model.zero_grad()
    _, aux = model.forward_with_aux(x, f, o)
    torch.nn.functional.binary_cross_entropy_with_logits(aux, torch.rand_like(aux)).backward()
    assert model.teacher.weight.grad.abs().sum() > 0
    assert model.vit.blocks[0].attn.qkv.weight.grad.abs().sum() > 0          # the target shapes the image features
    assert model.head.fc.weight.grad is None or model.head.fc.weight.grad.abs().sum() == 0   # DME read-out untouched
    plain = FoSA("FoSA", "dinov3", 3, s0=1.38, pretrained=False, size=64)
    assert not hasattr(plain, "teacher") and not any(k.startswith("teacher") for k in plain.state_dict())
    with pytest.raises(ValueError):
        plain.forward_with_aux(x, f, o)
    assert CONFIGS["FoSA-D"] == dict(frame=True, tokens=True, head="r", distill=True)


def test_dataset_returns_the_profile_of_the_landmarks_the_model_reads(tmp_path):
    Image.fromarray(np.full((1024, 1024, 3), 90, np.uint8)).save(tmp_path / "a.png")
    row = dict(item_id="a_s0", image_id="a", rep=0, image_rel="a.png", mask_rel="", lm_ok=1,
               lm=dict(fovea_xy=[500.0, 520.0], od_xy=[780.0, 500.0]))
    bad = dict(row, item_id="b_s0", image_id="b", lm_ok=0)                     # failed reading -> template
    tmpl = {False: dict(fovea_xy=[480.0, 500.0], od_xy=[760.0, 480.0]), True: dict(fovea_xy=[540.0, 500.0], od_xy=[260.0, 480.0])}
    pts = (np.array([[560.0, 540.0], [900.0, 100.0]]), np.array([0.8, 0.4]))
    ds = D.FundusLandmarkDataset([[row], [bad]], {"a": 2, "b": 0}, size=64, template=tmpl, root=str(tmp_path), train=True,
                                 teacher={"a_s0": pts, "b_s0": pts})
    for _ in range(3):                                                          # random flips / rotations
        b = D.collate([ds[0], ds[1]])
        assert torch.allclose(b["aux"][0], torch.from_numpy(TE.radial_profile(*pts, row["lm"]["fovea_xy"], row["lm"]["od_xy"])), atol=1e-5)
        t = tmpl[False]
        assert torch.allclose(b["aux"][1], torch.from_numpy(TE.radial_profile(*pts, t["fovea_xy"], t["od_xy"])), atol=1e-5)
    plain = D.FundusLandmarkDataset([[row]], {"a": 2}, size=64, template=tmpl, root=str(tmp_path))
    assert "aux" not in plain[0] and "aux" not in D.collate([plain[0]])
    with pytest.raises(KeyError):
        D.FundusLandmarkDataset([[row]], {"a": 2}, size=64, template=tmpl, root=str(tmp_path), teacher={})[0]


def test_training_loss_is_ce_plus_lambda_teacher(tmp_path):
    """One real smoke cell (CPU, random weights, synthetic labels, 8 pool photographs): the logged total equals
    CE + LAMBDA * teacher BCE, and both parts are recorded."""
    import json
    import subprocess
    import sys
    if not os.path.exists(os.path.join(CODE, "outputs_r0", "teacher_pool.npz")) or not os.path.isdir(os.path.join(CODE, "data", "DME_1024")):
        pytest.skip("pool images / teacher points not on this machine")
    src = os.environ.get("J3X_SRC", os.path.join(CODE, "src"))           # the j3x under test (mutant copy), zovnet from Code
    code = ("import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; import j3x; "
            "assert j3x.__file__.startswith(sys.argv[1]), j3x.__file__; from j3x.train import main; main(sys.argv[3:])")
    r = subprocess.run([sys.executable, "-c", code, src, os.path.join(CODE, "src"), "smoke", "--model", "FoSA-D", "--device", "cpu",
                        "--no-pretrained", "--synthetic-labels", "--out-root", str(tmp_path)], cwd=CODE, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    import glob
    done = json.load(open(glob.glob(str(tmp_path / "smoke" / "dme" / "FoSA-D_dinov3" / "*" / "smoke" / "DONE"))[0]))
    h = done["history"][0]
    assert abs(h["train_loss"] - (h["ce_loss"] + TE.LAMBDA * h["aux_loss"])) < 1e-4 and h["aux_loss"] > 0
    assert done["distill"]["lambda_"] == TE.LAMBDA


def test_teacher_points_reproduce_r0():
    p = os.path.join(CODE, "outputs_r0", "teacher_pool.npz")
    if not os.path.exists(p):
        pytest.skip("teacher points not built on this machine")
    import subprocess
    import sys
    r = subprocess.run([sys.executable, os.path.join(CODE, "scripts", "teacher_points.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0 and ", 0 differ" in r.stdout, r.stdout + r.stderr
