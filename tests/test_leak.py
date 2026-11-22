"""Addendum J3X-L1 (pool leakage sensitivity): src/j3x/leak.py and the independent audit/audit_leak.py on a synthetic A1
world with a PLANTED cross-fold leak."""
import csv
import json
import os
import shutil
import sys

import numpy as np
import pytest

from conftest import CODE
from j3x import leak as LK
from j3x import reader as R
from test_read_j3x import add_externals, make_world, point

sys.path.insert(0, os.path.join(CODE, "audit"))


def leak_world(root, monkeypatch, plant=True):
    make_world(root, eff_loc=2.0)
    add_externals(root)
    point(monkeypatch, root)
    shutil.copy(os.path.join(CODE, "configs", "run_plan.yaml"), os.path.join(root, "configs", "run_plan.yaml"))
    json.dump(dict(verdict="PASS"), open(os.path.join(root, "prereg", "GATE_B1_PASSED"), "w"))
    grid = __import__("yaml").safe_load(open(os.path.join(root, "configs", "j3x.yaml")))["recipe"]["lr_grid"]
    for t in ("M0_dinov3", "M0_eva02", "S1", "S2", "S3", "S4-g", "C1"):                      # inner cells = fold-1 cells
        src = R.cell("cv", "dme", t if t != "M0_eva02" else "M0_eva02", 1e-4, "fold1", os.path.join(root, "outputs"))
        for lr in grid:
            dst = R.cell("inner", "dme", t, lr, "fold0_inner1", os.path.join(root, "outputs"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(src, dst)
    lab = R.read_csv_map(os.path.join(root, "data", "dme", "dme_labels_pool.csv"), "image_id", "dme")
    # the planted leak: P000 (fold 0) and P001 (fold 1) are "the same photograph"; FoSA memorised them (perfect on all
    # their items), so excluding them must lower FoSA's advantage
    if plant:
        for k, pid in ((0, "P000"), (1, "P001")):
            p = R.cell("cv", "dme", "FoSA_dinov3", 1e-4, f"fold{k}", os.path.join(root, "outputs"))
            rows = list(csv.reader(open(p, newline="")))
            for r in rows[1:]:
                if r[1] == pid:
                    y = lab[pid]
                    r[5:8] = [repr(0.98 if y == c else 0.01) for c in range(3)]
            with open(p, "w", newline="") as f:
                csv.writer(f).writerows(rows)
    R.run(n_boot=60)
    os.makedirs(os.path.join(root, "data", "audit"), exist_ok=True)
    with open(os.path.join(root, "data", "audit", "j3x_dups_pool.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "class", "decision", "exact"])
        w.writerow(["P000", "P001", "CROSS_FOLD", "DUPLICATE", 1])
        w.writerow(["P002", "P007", "SAME_FOLD", "DUPLICATE", 0])                 # same fold: never excluded
    with open(os.path.join(root, "data", "audit", "j3x_dups_pool_candidates.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "class", "decision"])
        w.writerow(["P000", "P001", "CROSS_FOLD", "DUPLICATE"])
        w.writerow(["P010", "P011", "CROSS_FOLD", "DIFFERENT"])                   # reached the vessel check only: E2
        w.writerow(["P002", "P007", "SAME_FOLD", "DUPLICATE"])
    open(os.path.join(root, "prereg", "LOCKED_L1"), "w").write("synthetic")
    os.makedirs(os.path.join(root, "audit"), exist_ok=True)


def test_leak_sensitivity_reproduces_a1_and_removes_a_planted_leak(tmp_path, monkeypatch):
    root = str(tmp_path)
    leak_world(root, monkeypatch)
    res = LK.run(root, n_boot=60)
    a1 = json.load(open(os.path.join(root, "results", "j3x", "summary.json")))
    for k in ("loc_rf_vs_m0", "spec_rf_vs_m0", "loc_rf_vs_perm"):
        for q in ("diff", "lo", "hi"):
            assert abs(res["original"]["primary"][k][q] - a1["primary"][k][q]) < 1e-12        # differential: same code path
    assert res["affected_E1"] == ["P000", "P001"] and res["affected_E2"] == ["P000", "P001", "P010", "P011"]
    assert res["affected_by"]["P000"] == ["candidate", "flagged_exact"] and res["affected_by"]["P010"] == ["candidate"]
    assert res["excluded"]["n_photos"] == res["original"]["n_photos"] - 2
    assert res["excluded_loose"]["n_photos"] == res["original"]["n_photos"] - 4
    assert res["delta_points"]["P1"] < 0                                                     # the memorised pair inflated P1
    assert res["memorisation"]["FoSA_dinov3"]["median_p_true_affected"] > res["memorisation"]["M0_dinov3"]["median_p_true_affected"]
    assert set(res["inner_lr"]) == {"M0_dinov3", "M0_eva02", "S1", "S2", "S3", "S4", "C1"}
    with pytest.raises(SystemExit):
        LK.run(root, n_boot=60)                                                              # read once
def test_leak_requires_both_aud5_tables_and_the_lock(tmp_path, monkeypatch):
    root = str(tmp_path)
    leak_world(root, monkeypatch, plant=False)
    os.remove(os.path.join(root, "data", "audit", "j3x_dups_pool_candidates.csv"))
    with pytest.raises(SystemExit):
        LK.run(root, n_boot=30)
    root2 = str(tmp_path / "b")
    leak_world(root2, monkeypatch, plant=False)
    os.remove(os.path.join(root2, "prereg", "LOCKED_L1"))
    with pytest.raises(SystemExit):
        LK.run(root2, n_boot=30)
