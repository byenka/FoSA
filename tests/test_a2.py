"""Addendum J3X-A2 (stability): plan, statistics (differential and textbook tests), exact operating characteristics of the
decision rule (calibration before the lock), the read-once reader on synthetic worlds, the driver guard and the audit."""
import json
import math
import os
import shutil
import sys

import numpy as np
import pytest
from scipy.stats import binom

from conftest import CODE
from j3x import a2 as A

sys.path.insert(0, os.environ.get("J3X_SCRIPTS", os.path.join(CODE, "scripts")))

PLAN = A.load_plan(CODE)
NORMAL = [0.95, 0.62, 0.50, 0.46, 0.41, 0.37, 0.33, 0.32, 0.29, 0.27, 0.27, 0.26, 0.24, 0.23, 0.22]
COLLAPSE = [0.95, 0.97, 1.01, 0.97, 0.96, 0.98, 0.99, 0.91, 0.89, 0.88, 0.89, 0.89, 0.86, 0.87, 0.88]


def test_plan_cells():
    c = A.cells(PLAN)
    assert len(c) == 140
    count = lambda g, m: sum(1 for x in c if x[0] == g and x[1] == m)  # noqa: E731
    assert (count("primary", "M0"), count("primary", "M1"), count("mechanism", "M1-tmpl"), count("mechanism", "M1-perm"),
            count("stress", "M0"), count("stress", "M1")) == (40, 40, 20, 20, 10, 10)
    assert all(x[4] == x[3] % 5 for x in c) and [x[3] for x in c] == sorted(x[3] for x in c)
    assert {x[3] for x in c if x[0] == "mechanism"} <= {x[3] for x in c if x[0] == "primary"}      # paired seeds


def test_newcombe_textbook_example():
    """Newcombe (1998), method 10, example 56/70 vs 48/80: 0.2000 (0.0524, 0.3339)."""
    d, lo, hi = A.newcombe(56, 70, 48, 80)
    assert abs(d - 0.2) < 1e-12 and abs(lo - 0.0524) < 5e-5 and abs(hi - 0.3339) < 5e-5


def operating(n, p0, p1):
    G = np.array([[A.decide(a, n, b, n)["GO"] for b in range(n + 1)] for a in range(n + 1)], float)
    return float(binom.pmf(np.arange(n + 1), n, p0) @ G @ binom.pmf(np.arange(n + 1), n, p1))


def test_rule_calibration_exact():
    """Calibration before the lock (exact enumeration, n = 40 per arm): false GO <= 0.05 for every equal rate; power at the
    A1-like rates (0.23 vs 0.02) >= 0.80."""
    assert max(operating(40, p, p) for p in np.linspace(0.01, 0.6, 60)) <= 0.05
    assert operating(40, 0.23, 0.02) >= 0.80
    assert operating(40, 0.02, 0.23) < 1e-6                           # the reverse effect never gives GO


def world(tmp_path, k0, k1, mech=(2, 2), drop=None):
    root = str(tmp_path)
    os.makedirs(os.path.join(root, "configs"))
    for f in ("j3x.yaml", "run_plan_a2.yaml"):
        shutil.copy(os.path.join(CODE, "configs", f), os.path.join(root, "configs", f))
    plan = A.load_plan(root)
    left = {("primary", "M0"): k0, ("primary", "M1"): k1, ("mechanism", "M1-tmpl"): mech[0], ("mechanism", "M1-perm"): mech[1],
            ("stress", "M0"): 3, ("stress", "M1"): 0}
    for g, m, lr, s, k in A.cells(plan):
        if drop and (m, s) == drop:
            continue
        d = A.cell_dir(root, plan, m, lr, s, k)
        os.makedirs(d)
        h = COLLAPSE if left[(g, m)] > 0 else NORMAL
        left[(g, m)] -= 1
        json.dump(dict(model=m, seed=s, fold=k, history=[dict(epoch=i, train_loss=v) for i, v in enumerate(h)]), open(os.path.join(d, "DONE"), "w"))
        open(os.path.join(d, "console.log"), "w").write("".join(f"[t] epoch {i + 1:3d}/15 loss {v:.4f} ETA 0m\n" for i, v in enumerate(h)))
    os.makedirs(os.path.join(root, "prereg"))
    open(os.path.join(root, "prereg", "LOCKED_A2"), "w").write("synthetic")
    os.makedirs(os.path.join(root, "audit"))
    return root


def test_reader_go_on_a_planted_effect_and_read_once(tmp_path):
    root = world(tmp_path, 10, 0)
    out = A.run(root)
    P = out["primary"]
    assert (P["collapses_M0"], P["collapses_M1"], P["n_M0"], P["n_M1"]) == (10, 0, 40, 40) and P["GO"]
    assert out["mechanism_descriptive"]["M1-tmpl"]["collapses"] == 2 and out["stress_lr_descriptive"]["arms"]["M0"]["collapses"] == 3
    with pytest.raises(SystemExit):
        A.run(root)                                                       # read once
def test_reader_stop_without_effect_and_reverse(tmp_path):
    assert not A.run(world(tmp_path / "a", 5, 5))["primary"]["GO"]
    assert not A.run(world(tmp_path / "b", 0, 10))["primary"]["GO"]


def test_reader_guards(tmp_path):
    root = world(tmp_path / "m", 10, 0, drop=("M1", 5007))
    with pytest.raises(SystemExit):
        A.run(root)                                                       # a missing cell aborts
    root = world(tmp_path / "l", 10, 0)
    os.remove(os.path.join(root, "prereg", "LOCKED_A2"))
    with pytest.raises(SystemExit):
        A.run(root)                                                       # not locked
    root = world(tmp_path / "w", 10, 0)
    plan = A.load_plan(root)
    d = A.cell_dir(root, plan, "M0", 3e-5, 5003, 3)
    j = json.load(open(os.path.join(d, "DONE")))
    j["seed"] = 2026
    json.dump(j, open(os.path.join(d, "DONE"), "w"))
    with pytest.raises(ValueError):
        A.run(root)                                                       # a DONE from another run cannot stand in


def test_driver_refuses_without_lock_and_lists_140(tmp_path, capsys, monkeypatch):
    import run_a2 as RA
    monkeypatch.setattr(RA, "ROOT", world(tmp_path, 0, 0))
    os.remove(os.path.join(RA.ROOT, "prereg", "LOCKED_A2"))
    shutil.rmtree(os.path.join(RA.ROOT, "outputs_a2"))
    with pytest.raises(SystemExit):
        RA.main([])
    RA.main(["--dry-run"])
    assert "140 cells, 140 to run" in capsys.readouterr().out


def test_decision_needs_the_minimum_difference():
    d = A.decide(60, 1000, 30, 1000)                                      # p tiny, but a 0.03 difference
    assert d["p_fisher"] < 1e-3 and not d["GO"]
    assert A.decide(12, 40, 1, 40)["GO"]


def test_holm():
    h = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert math.isclose(h["a"], 0.03) and math.isclose(h["c"], 0.06) and math.isclose(h["b"], 0.06)
