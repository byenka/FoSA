"""Kontrak: §3, D-6, T-FB-1, T-FB-2, T-IO-2."""
import math
import os
import sys

import numpy as np
import pytest
import torch

from conftest import CODE
from j3x import data as D


def a22f_data():
    sys.path.insert(0, os.path.join(CODE, "third_party", "a22f"))
    try:
        import a22f_data as m
    finally:
        sys.path.pop(0)
    return m


def row(iid, rep=-1, lm_ok=1, f=(500.0, 520.0), o=(880.0, 500.0), rel="x.png"):
    return dict(item_id=f"{iid}_{rep}", image_id=iid, rep=rep, lm_ok=lm_ok, image_rel=rel, mask_rel="",
                lm=dict(fovea_xy=list(f), od_xy=list(o)))


def test_d6_landmark_transform_is_the_tested_j3_function():
    ref = a22f_data()
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = rng.uniform(0, 1024, 2).tolist()
        flip, ang = bool(rng.integers(0, 2)), float(rng.uniform(-7, 7))
        assert np.allclose(D.transform_point(p, flip, ang), ref.transform_point(p, flip, ang), atol=1e-12)


@pytest.mark.parametrize("flip,angle", [(True, 0.0), (False, 6.0), (True, -5.0)])
def test_d6_rendered_dot_follows_the_landmark_through_the_dataset(tmp_path, flip, angle, monkeypatch):
    from PIL import Image
    img = np.zeros((1024, 1024, 3), np.uint8)
    fx, fy = 300.0, 640.0
    yy, xx = np.mgrid[0:1024, 0:1024]
    img[(xx - fx) ** 2 + (yy - fy) ** 2 <= 36] = 255
    Image.fromarray(img).save(tmp_path / "dot.png")
    r = row("a", f=(fx, fy), o=(700.0, 600.0), rel="dot.png")
    tmpl = D.template_of([r])
    ds = D.FundusLandmarkDataset([[r]], {"a": 1}, size=1024, template=tmpl, root=str(tmp_path), train=True,
                                 hflip=1.0 if flip else 0.0, rot_deg=0.0, mean=(0, 0, 0), std=(1, 1, 1))
    monkeypatch.setattr(D.random, "uniform", lambda a, b: angle)
    s = ds[0]
    x = s["x"][0].numpy()
    ys, xs = np.nonzero(x > 0.5)
    cx, cy = xs.mean(), ys.mean()
    assert math.hypot(cx - float(s["fovea"][0]), cy - float(s["fovea"][1])) < 1.5, (cx, cy, s["fovea"])


def test_tfb1_landmark_choice_policy():
    good, failed = row("a"), row("b", lm_ok=0)
    outside = row("c", f=(1100.0, 500.0))
    degenerate = row("d", f=(500.0, 500.0), o=(500.0, 500.0))
    tmpl = {False: dict(fovea_xy=[1.0, 2.0], od_xy=[3.0, 4.0]), True: dict(fovea_xy=[5.0, 6.0], od_xy=[7.0, 8.0])}
    assert D.choose_lm(good, "measured", tmpl) is good["lm"]
    for r in (failed, outside, degenerate):
        assert D.choose_lm(r, "measured", tmpl) == tmpl[D.side(r["lm"])]
    assert D.choose_lm(good, "template", tmpl) == tmpl[False]
    idx = {("a", -1): good, ("b", -1): failed}
    assert D.choose_lm(good, "perm", tmpl, idx, {"a": "b"}) == tmpl[False]      # donor failed -> template


def test_tfb2_fold_template_uses_training_originals_only():
    from j3x.train import training_template
    tr = [[row("a", f=(400.0, 500.0)), row("a", rep=0, f=(10.0, 10.0))], [row("b", f=(600.0, 500.0))]]
    t = training_template(tr)
    assert np.allclose(t[False]["fovea_xy"], [500.0, 500.0])
    held = [[row("z", f=(100.0, 100.0))]]
    assert not np.allclose(training_template(tr + held)[False]["fovea_xy"], t[False]["fovea_xy"])


def test_perm_index_is_a_derangement():
    rows = [row(f"p{i}") for i in range(20)]
    d = D.permutation_index(rows, 7)
    assert sorted(d) == sorted(d.values()) and all(k != v for k, v in d.items())
    assert d == D.permutation_index(rows, 7)


def test_tio2_unlabelled_items_get_minus_one(tmp_path):
    from PIL import Image
    Image.fromarray(np.zeros((1024, 1024, 3), np.uint8)).save(tmp_path / "e.png")
    r = row("ext", rel="e.png")
    ds = D.FundusLandmarkDataset([[r]], {}, size=64, template=D.template_of([r]), root=str(tmp_path))
    assert ds[0]["y"] == -1
    ds2 = D.FundusLandmarkDataset([[r]], {}, size=64, template=D.template_of([r]), root=str(tmp_path), n_targets=3)
    assert np.all(ds2[0]["y"] == -1)


def test_real_item_table_is_label_free_and_complete():
    p = os.path.join(CODE, "data", "dme", "j3x_items.csv")
    if not os.path.exists(p):
        pytest.skip("j3x_items.csv not built")
    import csv
    header = next(csv.reader(open(p, encoding="utf-8")))
    assert not any(h in ("dme", "dr", "label", "y") for h in header)
    rows = D.read_items(p)
    assert len(rows) == 6064 and sum(r["rep"] < 0 for r in rows) == 1516


def test_tfb2_template_ignores_failed_readings():
    """A placeholder of a failed reading (lm_ok = 0, e.g. VascX no_disc on RFMiD) must not shift the template."""
    ok = [row("a", f=(400.0, 500.0)), row("b", f=(600.0, 500.0))]
    bad = row("c", lm_ok=0, f=(512.0, 512.0), o=(512.0, 512.0))
    assert np.allclose(D.template_of(ok + [bad])[False]["fovea_xy"], D.template_of(ok)[False]["fovea_xy"])
