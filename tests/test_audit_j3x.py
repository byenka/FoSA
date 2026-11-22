import json
import os
import shutil
import sys

import pytest

from conftest import CODE
from j3x import reader as R
from test_read_j3x import add_externals, make_world, point

sys.path.insert(0, os.path.join(CODE, "audit"))
import audit_j3x as A

assert os.path.normcase(os.path.dirname(A.__file__)) == os.path.normcase(os.path.join(CODE, "audit"))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("w"))
    mp = pytest.MonkeyPatch()
    make_world(root, eff_loc=2.0)
    add_externals(root)
    point(mp, root)
    rec = R.gate(n_boot=60)
    assert rec["verdict"] == "PASS"
    for d in [os.path.dirname(p) for p in __import__("glob").glob(os.path.join(root, "outputs", "**", "pred.csv"), recursive=True)]:
        json.dump(dict(pred_sha256=R.sha(os.path.join(d, "pred.csv"))), open(os.path.join(d, "DONE"), "w"))
    R.run(n_boot=60)
    os.makedirs(os.path.join(root, "audit"), exist_ok=True)
    yield root
    mp.undo()


def audit(root):
    return A.Audit(root, n_boot=60).run()


def test_audit_passes_on_the_true_reading(world):
    r = audit(world)
    assert r["verdict"] == "PASS", {k: v["fails"][:2] for k, v in r["checks"].items() if not v["ok"]}


MUTANTS = [

    ("auc", lambda s: s["auc"]["M0_dinov3"]["shift"].__setitem__("pres", s["auc"]["M0_dinov3"]["shift"]["pres"] - 0.05), "A3_auc"),
    ("primary_ci", lambda s: s["primary"]["loc_rf_vs_m0"].__setitem__("lo", s["primary"]["loc_rf_vs_m0"]["lo"] + 0.01), "A4_primary"),
    ("decision", lambda s: s["primary"]["decision"].__setitem__("GO", not s["primary"]["decision"]["GO"]), "A4_primary"),
    ("holm", lambda s: [v.__setitem__("p_holm", (v["p_holm"] + 0.25) % 1.0) for v in s["sota"].values()], "A5_sota"),
    ("m2_exclusion", lambda s: s["external"]["messidor2"].__setitem__("n", s["external"]["messidor2"]["n"] + 1), "A6_messidor2"),
    ("rfmid_R1", lambda s: s["external"]["rfmid"]["R1_macula"].__setitem__("diff", s["external"]["rfmid"]["R1_macula"]["diff"] + 0.01), "A7_rfmid"),
]


@pytest.mark.parametrize("name,mutate,check", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_audit_kills_planted_reader_errors(world, tmp_path, name, mutate, check):
    root = str(tmp_path / "copy")
    shutil.copytree(world, root)
    p = os.path.join(root, "results", "j3x", "summary.json")
    s = json.load(open(p))
    mutate(s)
    json.dump(s, open(p, "w"))
    r = audit(root)
    assert r["verdict"] == "FAIL" and not r["checks"][check]["ok"], name


@pytest.mark.parametrize("name", ["null_dev", "premise"])
def test_audit_kills_planted_gate_errors(world, tmp_path, name):

    root = str(tmp_path / "copy")
    shutil.copytree(world, root)
    p = os.path.join(root, "prereg", "GATE_B1_PASSED")
    g = json.load(open(p))
    if name == "null_dev":
        g["null"]["reps"][3]["dev"]["FoSA"] += 0.01
    else:
        g["premise"]["delta_auc_loc_shift"] += 0.01
    json.dump(g, open(p, "w"))
    r = audit(root)
    assert r["verdict"] == "FAIL" and not r["checks"]["A2_gate"]["ok"], name


def test_audit_a4b_flags_a_sensitivity_cell_the_reader_did_not_report(world, tmp_path):

    root = str(tmp_path / "copy")
    shutil.copytree(world, root)
    src = R.cell("cv", "dme", "M0_dinov3", 1e-4, "fold4", os.path.join(root, "outputs"))
    dst = R.cell("cv", "dme", "M0_dinov3", 1e-4, "fold4", os.path.join(root, "outputs_sens"))
    os.makedirs(os.path.dirname(dst))
    shutil.copy(src, dst)
    r = audit(root)
    assert not r["checks"]["A4b_sensitivity"]["ok"]


def test_audit_detects_a_changed_prediction_file(world, tmp_path):
    root = str(tmp_path / "copy")
    shutil.copytree(world, root)
    f = __import__("glob").glob(os.path.join(root, "outputs", "cv", "dme", "S1", "*", "fold0", "pred.csv"))[0]
    open(f, "a").write("\n")
    r = audit(root)
    assert not r["checks"]["A1_copyback"]["ok"]
