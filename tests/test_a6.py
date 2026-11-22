"""Addendum J3X-A6 reader (src/j3x/a6.py) on synthetic SUSTech worlds: planted effects recovered, null worlds give no
claim (calibration), AUC = sklearn, exclusions never enter, su~su duplicates share a bootstrap group, the hybrid ranks over
the population, S5 outside every Holm family with its contamination flag, lock / read-once / completeness guards."""
import csv
import os
import shutil

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from conftest import CODE, SRC
from j3x import a4 as A4
from j3x import a6 as A6

assert os.path.normcase(os.path.dirname(A6.__file__)) == os.path.normcase(os.path.join(SRC, "j3x"))
N = 700


def world(root, rf=1.0, m0=1.0, sota=1.0, r0=1.0, r0_mode="indep", seed=0):
    """grade 0/1/2; T-ref y = grade 2. Each model's s_ref = p2 carries `strength` about y; R0 independent noise + signal."""
    rng = np.random.default_rng(seed)
    ids = [f"SU_{k:04d}" for k in range(N)]
    grade = rng.choice([0, 1, 2], N, p=[0.5, 0.1, 0.4])
    os.makedirs(os.path.join(root, "data", "external", "SusTech"))
    with open(os.path.join(root, "data", "external", "j3x_items_a6.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "image_id", "rep", "set"])
        w.writerows((i, i, -1, "sustech") for i in ids)
    with open(os.path.join(root, "data", "external", "SusTech", "sustech_targets.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "lm_valid", "grade", "unambiguous", "grade_center"])
        w.writerows((i, int(k % 50 != 7), g, int(k % 6 != 0), g) for k, (i, g) in enumerate(zip(ids, grade)))
    y = (grade == 2).astype(float)
    st = {A6.RF: rf, A6.M0: m0, **{m: sota for m in A6.SOTA6 + ["S5"]}}
    for m in A6.MODELS:
        for s in (2026, 2027, 2028):
            d = os.path.join(root, "outputs_a6", "pred", m, "lr3e-05", f"seed{s}")
            os.makedirs(d)
            q = 1 / (1 + np.exp(-(st[m] * (2 * y - 1) + rng.normal(0, 1, N))))
            pres = 1 / (1 + np.exp(-rng.normal(0, 1, N)))
            p = np.stack([(1 - q) * 0.7, (1 - q) * 0.3, q], 1) * 0.5 + np.stack([1 - pres, pres * 0.5, pres * 0.5], 1) * 0.5
            with open(os.path.join(d, "pred.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["item_id", "image_id", "rep", "cond", "y", "p0", "p1", "p2"])
                w.writerows([i, i, -1, "orig", -1] + [repr(float(v)) for v in pp] for i, pp in zip(ids, p))
    os.makedirs(os.path.join(root, "outputs_r0"))
    r0v = r0 * (2 * y - 1) + rng.normal(0, 1, N) if r0_mode == "indep" else rng.normal(0, 1, N)
    with open(os.path.join(root, "outputs_r0", "r0_scores_a6.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "image_id", "rep", "set", "r0"])
        w.writerows((i, i, -1, "sustech", repr(float(v))) for i, v in zip(ids, r0v))
    os.makedirs(os.path.join(root, "data", "audit"))
    with open(os.path.join(root, "data", "audit", "j3x_exclude_a6.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "set", "duplicate_of", "duplicate_set", "decision"])
        w.writerow([ids[1], "su", "DME_x", "dme", "DUPLICATE"])
    with open(os.path.join(root, "data", "audit", "j3x_dups_a6.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "query_split", "train_id", "train_split", "decision"])
        w.writerow([ids[3], "su", ids[4], "su", "DUPLICATE"])
    os.makedirs(os.path.join(root, "prereg"))
    open(os.path.join(root, "prereg", "LOCKED_A6"), "w").write("synthetic")
    return grade


def test_planted_gains_are_recovered_and_read_once(tmp_path):
    root = str(tmp_path)
    world(root, rf=0.45, m0=0.2, sota=0.2, r0=1.0)      # moderate AUCs (RF 0.83, R0 0.93, hybrid 0.95): complementary noise
    out = A6.read_a6(root, n_boot=200)
    d = out["decision"]
    assert d["F1"] and d["F3"] and all(d["F2"].values()) and all(d["F4"].values())
    pr = out["primary_T_ref"]
    assert "S5" not in pr["F2_rf_minus_sota"] and pr["S5_descriptive"]["contamination"].startswith("FLAIR")
    with pytest.raises(SystemExit, match="once"):
        A6.read_a6(root, n_boot=50)


def test_a_positive_but_non_significant_difference_is_not_a_claim(tmp_path):
    """Equal models: some FoSA - SOTA differences are positive by chance with p_holm >= 0.05; none may be claimed."""
    root = str(tmp_path)
    world(root, rf=0.2, m0=0.2, sota=0.2, r0=0.2, seed=3)
    pr = A6.read_a6(root, n_boot=200, write=False)["primary_T_ref"]
    fam = list(pr["F2_rf_minus_sota"].values()) + list(pr["F4_hybrid_minus_sota"].values())
    assert any(v["diff"] > 0 and v["p_holm"] >= 0.05 for v in fam)              # the case exists in this world
    assert all(v["claim"] == (v["p_holm"] < 0.05 and v["diff"] > 0) for v in fam)
    assert not any(v["claim"] for v in pr["F2_rf_minus_sota"].values())


def test_null_worlds_give_no_claim():
    """Calibration: equal models (and R0 equal to them) -> F1 claims at most the nominal rate over 20 worlds."""
    import tempfile
    f1 = 0
    for seed in range(20):
        root = tempfile.mkdtemp()
        world(root, seed=seed)
        f1 += A6.read_a6(root, n_boot=150, write=False)["decision"]["F1"]
        shutil.rmtree(root, ignore_errors=True)
    assert f1 <= 3, f1


def test_auc_population_exclusion_groups_and_hybrid(tmp_path):
    root = str(tmp_path)
    grade = world(root, rf=1.2)
    items, T = A6.read_items(root), A6.targets(root)
    P, _ = A6.load_preds(root)
    R0 = A6.r0_scores(root)
    pop = A6.population(items, T, A6.exclusions(root))
    assert "SU_0001" not in pop and "SU_0007" not in pop and len(pop) == N - 1 - sum(1 for k in range(N) if k % 50 == 7)
    G = A6.groups(root, pop)
    assert G["SU_0003"] == G["SU_0004"] and len(set(G.values())) == len(pop) - 1
    ids, y, s, keep, kind = A6.table(items, P, T, pop, "ref")
    assert abs(A6.S.auc(y, s[A6.RF]) - roc_auc_score(y, s[A6.RF])) < 1e-12
    idl, yl, sl, keepl, kindl = A6.table(items, P, T, pop, "loc")
    h = A6.hybrid(items, P, R0, pop, kindl, keepl)
    full = A4.fusion_scores([A4.scores(P[A6.RF][i])["loc"] for i in pop], [R0[i] for i in pop])
    assert np.allclose(h, full[keepl]) and len(h) == len(idl)                    # ranks over the population, then restricted
    assert set(np.unique(yl)) <= {0, 1} and (np.array([int(T[i]["grade"]) for i in idl]) >= 1).all()


def test_independent_audit_passes_and_catches_a_changed_number(tmp_path):
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("audit_a6", os.path.join(CODE, "audit", "audit_a6.py"))
    AU = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(AU)
    root = str(tmp_path)
    world(root, rf=0.45, m0=0.2, sota=0.2, r0=1.0)
    os.makedirs(os.path.join(root, "audit"))
    A6.read_a6(root, n_boot=100)
    assert AU.main(["--root", root]) == 0
    p = os.path.join(root, "results", "j3x_a6", "summary.json")
    s = json.load(open(p))
    s["primary_T_ref"]["auc"]["hybrid"] += 1e-6                                  # negative control: one changed number
    json.dump(s, open(p, "w"))
    assert AU.main(["--root", root]) == 1
    s["primary_T_ref"]["auc"]["hybrid"] -= 1e-6
    s["decision"]["F1"] = not s["decision"]["F1"]                                # a claim that does not follow
    json.dump(s, open(p, "w"))
    assert AU.main(["--root", root]) == 1


def test_guards(tmp_path):
    root = str(tmp_path)
    world(root)
    os.remove(os.path.join(root, "prereg", "LOCKED_A6"))
    with pytest.raises(SystemExit, match="LOCKED_A6"):
        A6.read_a6(root, n_boot=50)
    open(os.path.join(root, "prereg", "LOCKED_A6"), "w").write("x")
    shutil.rmtree(os.path.join(root, "outputs_a6", "pred", "S6", "lr3e-05", "seed2027"))
    with pytest.raises(SystemExit, match="of 3"):
        A6.read_a6(root, n_boot=50)
    world_root = str(tmp_path / "b")
    world(world_root)
    os.remove(os.path.join(world_root, "data", "audit", "j3x_exclude_a6.csv"))
    with pytest.raises(SystemExit, match="AUD-6"):
        A6.read_a6(world_root, n_boot=50)
