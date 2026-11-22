"""Addendum J3X-A5 development gate (src/j3x/a5.py): decision boundaries, calibration of the gate by simulation (null:
GO <= 0.05; planted gain on FGADR with no harm elsewhere: GO >= 0.8), the readers on synthetic worlds, and the guards."""
import csv
import os
import shutil

import numpy as np
import pytest

from j3x import a5 as A5
from j3x import stats as S

import test_a4 as T4


def d(diff, lo):
    return dict(diff=diff, lo=lo, hi=diff + 0.1)


def test_decide_boundaries():
    ok = A5.decide(d(0.03, 0.001), d(-0.02, -0.05), d(-0.019, -0.06))
    assert ok["DEV_GO"] and ok["G1"] and ok["G2"] and ok["G3"]
    assert not A5.decide(d(0.019, 0.001), d(0, 0), d(0, 0))["DEV_GO"]          # gain below the minimum
    assert not A5.decide(d(0.05, -0.001), d(0, 0), d(0, 0))["DEV_GO"]          # CI touches 0
    assert not A5.decide(d(0.05, 0.01), d(-0.021, -0.05), d(0, 0))["DEV_GO"]   # OEFI clearly harmed
    assert not A5.decide(d(0.05, 0.01), d(0, 0), d(-0.021, -0.05))["DEV_GO"]   # pool clearly harmed


def _scores(y, strength, rng, shared=None, rho=0.7):
    """Scores of strength `strength`; `shared` noise makes paired arms correlated as real paired models are."""
    e = rng.normal(0, 1, len(y))
    e = rho * shared + np.sqrt(1 - rho ** 2) * e if shared is not None else e
    return strength * (2 * y - 1) + e


def _arm(n, prev, rng, gain, n_boot):
    y = (rng.random(n) < prev).astype(int)
    sh = rng.normal(0, 1, n)
    return S.boot_diff(y, _scores(y, 1.0 + gain, rng, sh), _scores(y, 1.0, rng, sh), np.arange(n), n_boot=n_boot)


def _gate_rate(gain_fg, reps, rng, n_boot=200):
    return np.mean([A5.decide(_arm(1273, 0.75, rng, gain_fg, n_boot), _arm(867, 0.46, rng, 0.0, n_boot),
                              _arm(1400, 0.6, rng, 0.0, n_boot))["DEV_GO"] for _ in range(reps)])


def test_gate_calibration():
    rng = np.random.default_rng(0)
    null = _gate_rate(0.0, 60, rng)
    plant = _gate_rate(0.45, 40, rng)                     # about +0.05 AUC on FGADR, nothing elsewhere
    assert null <= 0.05, null
    assert plant >= 0.8, plant


def _write_v2(root, src="FoSA_dinov3", boost=None, seed=1):
    """FoSA-D predictions: a copy of FoSA's, optionally sharpened on the FGADR grade-2 photographs."""
    rng = np.random.default_rng(seed)
    T = {r["image_id"]: r for r in csv.DictReader(open(os.path.join(root, "data", "external", "FGADR", "fgadr_targets.csv")))}
    for s in (2026, 2027, 2028):
        a = os.path.join(root, "outputs_a4", "pred", src, "lr3e-05", f"seed{s}", "pred.csv")
        b = os.path.join(root, "outputs_a5", "pred", A5.V2, "lr3e-05", f"seed{s}")
        os.makedirs(b)
        with open(a) as f, open(os.path.join(b, "pred.csv"), "w", newline="") as g:
            rd, w = csv.DictReader(f), csv.writer(g)
            w.writerow(rd.fieldnames)
            for r in rd:
                p = np.array([float(r["p0"]), float(r["p1"]), float(r["p2"])])
                if boost and r["image_id"] in T and T[r["image_id"]]["grade"] in ("1", "2"):
                    tgt = 1.0 if T[r["image_id"]]["grade"] == "2" else 0.0
                    q = p[2] / (p[1] + p[2])
                    q = (1 - boost) * q + boost * (0.8 * tgt + 0.2 * rng.random())
                    p = np.array([p[0], (p[1] + p[2]) * (1 - q), (p[1] + p[2]) * q])
                w.writerow([r[k] for k in rd.fieldnames[:5]] + [repr(float(v)) for v in p])


def test_external_detects_a_planted_fgadr_gain_and_is_zero_for_a_copy(tmp_path):
    root = str(tmp_path / "a")
    T4.world(root, rf_loc=0.5, m0_loc=0.4)                                     # headroom below AUC 1
    _write_v2(root, boost=0.6)
    fg, oe = A5.external(root, n_boot=200)
    assert fg["v2_minus_rf_loc"]["diff"] > 0.02 and fg["v2_minus_rf_loc"]["lo"] > 0
    assert abs(oe["v2_minus_rf_ref"]["diff"]) < 1e-12                          # OEFI untouched
    root2 = str(tmp_path / "b")
    T4.world(root2, rf_loc=0.5, m0_loc=0.4)
    _write_v2(root2)
    fg2, oe2 = A5.external(root2, n_boot=100)
    assert abs(fg2["v2_minus_rf_loc"]["diff"]) < 1e-12 and abs(fg2["loc"]["auc"][A5.V2] - fg2["loc"]["auc"][A5.REF]) < 1e-12


def _pool_world(root, gain, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, "data", "dme"))
    n = 400
    ids = [f"P{k:04d}" for k in range(n)]
    lab = rng.choice([0, 1, 2], n, p=[0.3, 0.3, 0.4])
    with open(os.path.join(root, "data", "dme", "j3x_items.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "image_id", "rep", "cond", "group", "role", "fold"])
        for k, i in enumerate(ids):
            w.writerow([i, i, -1, "orig", f"g{k // 2}", f"fold{k % 5}", k % 5])
            w.writerow([f"{i}_s0", i, 0, "shift", f"g{k // 2}", f"fold{k % 5}", k % 5])
    with open(os.path.join(root, "data", "dme", "dme_labels_pool.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["image_id", "dme"]] + [[i, int(l)] for i, l in zip(ids, lab)])
    y2 = (lab == 2).astype(float)
    for arm, root_out, st in ((A5.REF, "outputs", 1.0), (A5.M0, "outputs", 0.7), (A5.V2, os.path.join("outputs_a5", "train"), 1.0 + gain)):
        for k in range(5):
            dd = os.path.join(root, root_out, "cv", "dme", arm, "lr3e-05", f"fold{k}")
            os.makedirs(dd)
            with open(os.path.join(dd, "pred.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["item_id", "image_id", "rep", "cond", "y", "p0", "p1", "p2"])
                for j, i in enumerate(ids):
                    if j % 5 != k:
                        continue
                    for item, rep, cond in ((i, -1, "orig"), (f"{i}_s0", 0, "shift")):
                        q = 1 / (1 + np.exp(-(st * (2 * y2[j] - 1) + rng.normal(0, 1))))
                        w.writerow([item, i, rep, cond, -1, 0.2, repr(0.8 * (1 - q)), repr(0.8 * q)])


def test_pool_contrast_recovers_a_planted_gain_and_no_gain(tmp_path):
    root = str(tmp_path / "p")
    _pool_world(root, gain=1.5)
    pl = A5.pool(root, n_boot=200)
    assert pl["v2_minus_rf_loc_shift"]["diff"] > 0.05 and pl["v2_minus_rf_loc_shift"]["lo"] > 0
    root2 = str(tmp_path / "q")
    _pool_world(root2, gain=0.0)
    assert A5.pool(root2, n_boot=200)["v2_minus_rf_loc_shift"]["lo"] < 0


def test_read_dev_guards_and_reads_once(tmp_path):
    root = str(tmp_path)
    T4.world(root, rf_loc=0.5, m0_loc=0.4)
    _write_v2(root, boost=0.6)
    _pool_world(root, gain=0.5)
    with pytest.raises(SystemExit, match="LOCKED_A5"):
        A5.read_dev(root, n_boot=50)
    open(os.path.join(root, "prereg", "LOCKED_A5"), "w").write("synthetic")
    out = A5.read_dev(root, n_boot=50)
    assert set(out["decision"]) >= {"G1", "G2", "G3", "DEV_GO"}
    with pytest.raises(SystemExit, match="once"):
        A5.read_dev(root, n_boot=50)
    root2 = str(tmp_path / "missing")
    shutil.copytree(root, root2)
    os.remove(os.path.join(root2, "results", "j3x_a5dev", "summary.json"))
    shutil.rmtree(os.path.join(root2, "outputs_a5", "pred", A5.V2, "lr3e-05", "seed2027"))
    with pytest.raises(SystemExit, match="of 3"):
        A5.read_dev(root2, n_boot=50)
