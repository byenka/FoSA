"""Kontrak: §7, D-7, T-IO-1, §8 (comparators build and run through the same loop)."""
import csv
import os

import numpy as np
import pytest
import torch


def test_d7_layer_decay_reaches_the_effective_learning_rate():
    from j3x.fosa import FoSA
    from j3x.train import make_optimizer, optimizer_report
    m = FoSA("FoSA", "dinov3", pretrained=False, size=224, s0=1.38)
    rec = dict(lr=1e-4, weight_decay=0.05, layer_decay=0.75, epochs=2, warmup_epochs=0)
    opt, sched = make_optimizer(m, rec, steps_per_epoch=10)
    sched.step_update(5)
    rep = optimizer_report(opt)
    assert rep["distinct_scale"] > 10 and rep["distinct_lr"] == rep["distinct_scale"]
    factor = None
    for g in opt.param_groups:
        f = g["lr"] / g["lr_scale"]
        factor = f if factor is None else factor
        assert abs(f - factor) < 1e-12                                   # lr = schedule(t) * lr_scale for every group
    head = [g for g in opt.param_groups if any(p is m.head.fc.weight for p in g["params"])][0]
    assert head["lr_scale"] == 1.0
    tok = [g for g in opt.param_groups if any(p is m.lm_tokens for p in g["params"])][0]
    assert tok["weight_decay"] == 0.0                                  # learned tokens are not decayed


def test_d7_negative_control_torch_lambdalr_ignores_lr_scale():
    from timm.optim import create_optimizer_v2
    from j3x.fosa import FoSA
    m = FoSA("M0", "dinov3", pretrained=False, size=224, s0=1.38)
    opt = create_optimizer_v2(m, opt="adamw", lr=1e-4, weight_decay=0.05, layer_decay=0.75)
    torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0).step()
    assert len({g["lr"] for g in opt.param_groups}) == 1                # the J3 bug: one lr for every group


def test_tio1_scores_round_trip_exactly(tmp_path):
    from j3x.train import write_pred
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1, 1, 1], 50)
    preds = [(f"i{k}", f"i{k}", -1, "orig", -1, p[k].tolist()) for k in range(50)]
    path = tmp_path / "pred.csv"
    write_pred(path, preds, "dme")
    back = np.array([[float(r[c]) for c in ("p0", "p1", "p2")] for r in csv.DictReader(open(path))])
    assert np.array_equal(back, p)
    ys = [int(r["y"]) for r in csv.DictReader(open(path))]
    assert set(ys) == {-1}


def test_split_dme_cv_inner_and_final_are_disjoint():
    from j3x.train import split_dme
    rows = []
    for k in range(5):
        for i in range(6):
            iid = f"f{k}_{i}"
            rows += [dict(image_id=iid, rep=-1, role=f"fold{k}", fold=k), dict(image_id=iid, rep=0, role=f"fold{k}", fold=k)]
    rows += [dict(image_id="ext", rep=-1, role="external_test", fold=-1)]
    tr, held = split_dme("cv", rows, 2)
    assert {r["fold"] for r in tr} == {0, 1, 3, 4} and {r["fold"] for r in held} == {2} and len(held) == 12
    tr, held = split_dme("inner", rows, 2, inner=4)
    assert {r["fold"] for r in tr} == {0, 1, 3} and {r["fold"] for r in held} == {4}
    tr, held = split_dme("final", rows, 0)
    assert len(tr) == 30 and [r["image_id"] for r in held] == ["ext"]
    with pytest.raises(SystemExit):
        split_dme("inner", rows, 2, inner=2)


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(3, 3)

    def group_matcher(self, coarse=False):
        return dict(stem=r"^nothing", blocks=[(r"^lin", None)])

    def no_weight_decay(self):
        return set()

    def set_grad_checkpointing(self, enable=True):
        pass

    def forward(self, x, fovea, od):
        return self.lin(x.mean((2, 3)))


def test_tfb2_run_end_to_end_uses_the_training_template(tmp_path, monkeypatch):
    """The real run() on the real item table (smoke split, tiny model): the DONE template equals the template of the
    training originals only (MUT-15), predictions are written for every held item, labels never in the eval of y."""
    import json
    from j3x import train as T
    from j3x import data as D
    if not os.path.exists(T.ITEMS) or not os.path.exists(T.LABELS):
        pytest.skip("item table or labels not on this machine")
    monkeypatch.setattr(T, "build", lambda *a, **k: (_Tiny(), 64, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)))
    out = T.main(["smoke", "--model", "M0", "--out-root", str(tmp_path), "--device", "cpu"])
    done = json.load(open(os.path.join(out, "DONE"), encoding="utf-8"))
    rows = D.read_items(T.ITEMS)
    photos = D.by_photo(rows)
    tr, _ = T.split_dme("cv", rows, 0, None, True)
    have = lambda r: os.path.exists(os.path.join(T.ROOT, r["image_rel"]))  # noqa: E731
    groups = [[r for r in photos[p["image_id"]] if have(r)] for p in tr]
    ref = D.template_of([r for g in groups for r in g])
    for side in ("False", "True"):
        assert np.allclose(done["template"][side]["fovea_xy"], ref[side == "True"]["fovea_xy"])
    pred = list(csv.DictReader(open(os.path.join(out, "pred.csv"))))
    assert len(pred) == done["n_eval_items"] > 0
    assert done["optimizer"]["distinct_lr"] >= 1


@pytest.mark.parametrize("sid", ["S3", "S4-g", "S4-z", "C1"])
def test_comparators_build_and_forward(sid):
    from j3x.sota import SIZES, build_sota
    m = build_sota(sid, 3, pretrained=False).eval()
    S = SIZES[sid]
    f = torch.tensor([[S * 0.45, S * 0.5]] * 2, dtype=torch.float64)
    o = f + torch.tensor([S * 0.33, 0.0], dtype=torch.float64)
    with torch.no_grad():
        out = m(torch.randn(2, 3, S, S), f, o)
    logits = m.dme_logits(out) if hasattr(m, "dme_logits") else out
    assert logits.shape == (2, 3)


def test_smoke_runs_label_free_like_server_session_a(tmp_path, monkeypatch):
    import json
    from PIL import Image
    from j3x import train as T
    image = tmp_path / "synthetic.png"
    Image.new("RGB", (1024, 1024), (80, 60, 40)).save(image)
    rows = [dict(item_id=f"i{k}", image_id=f"i{k}", rep=-1, cond="orig", image_rel=str(image), mask_rel="",
                 role=f"fold{k % 5}", fold=k % 5, group=f"i{k}", source="synthetic", set="dme", lm_ok=1,
                 lm_src="orig", fovea_x=500, fovea_y=500, od_x=800, od_y=500) for k in range(10)]
    items = tmp_path / "items.csv"
    with items.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(T, "build", lambda *a, **k: (_Tiny(), 64, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)))
    out = T.main(["smoke", "--model", "M0", "--out-root", str(tmp_path), "--device", "cpu",
                  "--items", str(items), "--items-ext", str(tmp_path / "absent_items.csv"),
                  "--labels", str(tmp_path / "absent.csv")])
    done = json.load(open(os.path.join(out, "DONE"), encoding="utf-8"))
    assert done["synthetic_labels"] is True and done["labels_sha256"] is None
