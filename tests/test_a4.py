"""Addenda J3X-A4 / J3X-A3 readers (src/j3x/a4.py) on synthetic worlds: planted effects are recovered, no effect gives no
claim, read-once and lock guards, the contamination flag, and a simulation calibration of the A3 fusion rule."""
import csv
import json
import os

import numpy as np
import pytest

from j3x import a4 as A
from j3x import stats as S

N_FG, N_OE = 300, 240


def _p(target_lab, rng, strength, kind):
    """DME probability vectors whose s_loc (kind loc) or s_ref (kind ref) carries `strength` about target_lab."""
    n = len(target_lab)
    pres = 1 / (1 + np.exp(-(rng.normal(0, 1, n))))
    z = strength * (2 * target_lab - 1) + rng.normal(0, 1, n)
    q = 1 / (1 + np.exp(-z))
    if kind == "loc":
        return np.stack([1 - pres, pres * (1 - q), pres * q], 1)
    return np.stack([(1 - q) * 0.6, (1 - q) * 0.4, q], 1)


def world(root, rf_loc=2.0, m0_loc=1.0, rf_ref=2.0, m0_ref=1.0, r0_mode="indep", seed=0, r0_strength=1.5):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, "data", "external", "FGADR"))
    os.makedirs(os.path.join(root, "data", "external", "OEFI"))
    fg = [f"FG_{k:04d}_1" for k in range(N_FG)]
    oe = [f"OE_{k // 2:04d}_{'OD' if k % 2 else 'OI'}_f_1" for k in range(N_OE)]
    grade = rng.choice([0, 1, 2], N_FG, p=[0.3, 0.3, 0.4])
    grade[3], grade[4] = 2, 1                                             # the fg~fg duplicate pair is in T-loc
    dme = rng.integers(0, 2, N_OE)
    with open(os.path.join(root, "data", "external", "j3x_items_a4.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "image_id", "rep", "set", "lm_ok"])
        w.writerows([(i, i, -1, "fgadr", 1) for i in fg] + [(i, i, -1, "oefi", 1) for i in oe])
    with open(os.path.join(root, "data", "external", "FGADR", "fgadr_targets.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "lm_valid", "grade", "unambiguous"])
        w.writerows([(i, int(k % 17 != 0), g, int(k % 5 != 0)) for k, (i, g) in enumerate(zip(fg, grade))])
    with open(os.path.join(root, "data", "external", "OEFI", "EYE FUNDUS.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Name", "DME", "DR", "Size", "Format"])
        w.writerows([(i[3:], d, "-", "1000x1000", "jpg") for i, d in zip(oe, dme)])
    y_loc = (grade == 2).astype(int)
    for m in A.MODELS:
        st_loc = rf_loc if m == "FoSA_dinov3" else m0_loc
        st_ref = rf_ref if m == "FoSA_dinov3" else m0_ref
        for s in (2026, 2027, 2028):
            d = os.path.join(root, "outputs_a4", "pred", m, "lr3e-05", f"seed{s}")
            os.makedirs(d)
            P = np.concatenate([_p(y_loc, rng, st_loc, "loc"), _p(dme, rng, st_ref, "ref")])
            with open(os.path.join(d, "pred.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["item_id", "image_id", "rep", "cond", "y", "p0", "p1", "p2"])
                for i, p in zip(fg + oe, P):
                    w.writerow([i, i, -1, "orig", -1] + [repr(float(v)) for v in p])
    os.makedirs(os.path.join(root, "outputs_r0"))
    r0_fg = (r0_strength * (2 * y_loc - 1) + rng.normal(0, 1, N_FG)) if r0_mode == "indep" else rng.normal(0, 1, N_FG)
    r0_oe = (1.5 * (2 * dme - 1) + rng.normal(0, 1, N_OE)) if r0_mode == "indep" else rng.normal(0, 1, N_OE)
    with open(os.path.join(root, "outputs_r0", "r0_scores_a4.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "image_id", "rep", "set", "r0"])
        w.writerows([(i, i, -1, "fgadr", repr(float(v))) for i, v in zip(fg, r0_fg)] + [(i, i, -1, "oefi", repr(float(v))) for i, v in zip(oe, r0_oe)])
    for k, i in enumerate(oe):
        d = os.path.join(root, "data", "provider", "oefi", i)
        os.makedirs(d)
        q = dict(q1=1.0, q2=0.0, q3=-1.0) if k % 4 else dict(q1=-1.0, q2=0.0, q3=2.0)
        json.dump(dict(quality=q), open(os.path.join(d, "provider.json"), "w"))
    os.makedirs(os.path.join(root, "data", "audit"))
    with open(os.path.join(root, "data", "audit", "j3x_exclude_a4.csv"), "w", newline="") as f:      # AUD-4
        w = csv.writer(f)
        w.writerow(["image_id", "set", "duplicate_of", "duplicate_set", "decision"])
        w.writerows([(fg[1], "fg", "DME_x", "dme", "DUPLICATE"), (oe[2], "oe", "DME_y", "dme", "REVIEW")])
    with open(os.path.join(root, "data", "audit", "j3x_dups_a4.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "query_split", "train_id", "train_split", "decision"])
        w.writerow([fg[3], "fg", fg[4], "fg", "DUPLICATE"])
        w.writerow([oe[10], "oe", oe[20], "oe", "REVIEW"])                  # a duplicate across two patient ids
    os.makedirs(os.path.join(root, "prereg"))
    open(os.path.join(root, "prereg", "LOCKED_A4"), "w").write("synthetic")
    open(os.path.join(root, "prereg", "LOCKED_A3"), "w").write("synthetic")
    return dict(grade=grade, dme=dme)


def test_a4_recovers_a_planted_external_gain_and_reads_once(tmp_path):
    root = str(tmp_path)
    world(root)
    out = A.read_a4(root, n_boot=200)
    fg, oe = out["fgadr"], out["oefi"]
    assert fg["E_FG1_loc_rf_vs_m0"]["replicated"] and oe["all"]["E_OE1_ref_rf_vs_m0"]["replicated"]
    assert out["generalisation"]["fgadr"] and out["generalisation"]["oefi"]
    assert fg["landmarks_valid"] == N_FG - len(range(0, N_FG, 17)) and fg["images"] == N_FG
    assert out["excluded_aud4"] == ["FG_0001_1", "OE_0001_OI_f_1"]
    assert oe["all"]["n"] == N_OE - 1 and oe["gradable"]["n"] == N_OE - N_OE // 4 - 1 and oe["all"]["patients"] == N_OE // 2
    assert fg["bootstrap_groups_loc"] == fg["loc"]["n"] - 1                # FG_0003 and FG_0004 share one group
    assert "contamination" in fg["sota_loc"]["S5"] and all("p_holm" in v for v in fg["sota_loc"].values())
    assert fg["sensitivity_unambiguous_loc_rf_vs_m0"]["n"] < fg["loc"]["n"]
    with pytest.raises(SystemExit):
        A.read_a4(root, n_boot=200)


def test_a4_auc_is_the_direct_computation(tmp_path):
    root = str(tmp_path)
    world(root)
    out = A.read_a4(root, n_boot=50, write=False)
    items, (P, _), ex = A.read_items(root), A.load_preds(root), A.exclusions(root)
    ids, y, s, _ = A.fgadr_table(items, P, A.fgadr_targets(root), "loc", excl=ex)
    from sklearn.metrics import roc_auc_score
    assert abs(out["fgadr"]["loc"]["auc"]["FoSA_dinov3"] - roc_auc_score(y, s["FoSA_dinov3"])) < 1e-12
    ids, y, s, g = A.oefi_table(items, P, A.oefi_labels(root), excl=ex)
    assert abs(out["oefi"]["all"]["auc"]["M0_dinov3"] - roc_auc_score(y, s["M0_dinov3"])) < 1e-12


def test_a4_positive_but_uncertain_gain_is_not_replicated(tmp_path):
    root = str(tmp_path)
    world(root, rf_loc=1.05, m0_loc=1.0, rf_ref=1.05, m0_ref=1.0, seed=2)
    out = A.read_a4(root, n_boot=200)
    e = out["fgadr"]["E_FG1_loc_rf_vs_m0"]
    assert e["diff"] > 0 and e["lo"] <= 0                                  # precondition of this world
    assert not e["replicated"] and not out["generalisation"]["fgadr"]


def test_a4_no_effect_no_claim(tmp_path):
    root = str(tmp_path)
    world(root, rf_loc=1.0, m0_loc=1.0, rf_ref=1.0, m0_ref=1.0, seed=4)
    out = A.read_a4(root, n_boot=200)
    assert not out["generalisation"]["fgadr"] and not out["generalisation"]["oefi"]


def test_a4_excluded_photographs_never_enter_and_duplicates_share_a_group(tmp_path):
    root = str(tmp_path)
    world(root)
    items, T = A.read_items(root), A.fgadr_targets(root)
    pop = A.fgadr_population(items, T, A.exclusions(root))
    assert "FG_0001_1" not in pop
    G = A.fg_groups(root, pop)
    assert G["FG_0003_1"] == G["FG_0004_1"] and G["FG_0005_1"] == "FG_0005_1"
    oe = sorted(i for i, r in items.items() if r["set"] == "oefi")
    Go = A.oe_groups(root, oe)
    assert Go["OE_0005_OD_f_1"] == Go["OE_0010_OI_f_1"] == Go["OE_0010_OD_f_1"]      # patient 5 joined with patient 10
    assert Go["OE_0000_OI_f_1"] == Go["OE_0000_OD_f_1"] != Go["OE_0005_OD_f_1"]
    assert len(set(Go.values())) == N_OE // 2 - 1
    os.remove(os.path.join(root, "data", "audit", "j3x_exclude_a4.csv"))
    with pytest.raises(SystemExit):
        A.read_a4(root, n_boot=50)                                         # AUD-4 must have passed


def test_a4_guards(tmp_path):
    root = str(tmp_path)
    world(root)
    os.remove(os.path.join(root, "prereg", "LOCKED_A4"))
    with pytest.raises(SystemExit):
        A.read_a4(root, n_boot=50)
    root2 = str(tmp_path / "b")
    world(root2)
    import shutil
    shutil.rmtree(os.path.join(root2, "outputs_a4", "pred", "S6", "lr3e-05", "seed2027"))
    with pytest.raises(SystemExit):
        A.read_a4(root2, n_boot=50)                                         # an incomplete model aborts


def test_a3_fusion_go_on_complementary_r0_not_on_noise(tmp_path):
    root = str(tmp_path / "c")
    world(root, rf_loc=0.45, r0_mode="indep", r0_strength=0.8)
    out = A.read_a3(root, n_boot=300)
    assert out["fgadr_loc_primary"]["GO_fusion"]
    with pytest.raises(SystemExit):
        A.read_a3(root, n_boot=300)                                         # read once
    root = str(tmp_path / "d")
    world(root, rf_loc=0.45, r0_mode="noise")
    assert not A.read_a3(root, n_boot=300)["fgadr_loc_primary"]["GO_fusion"]


def test_fusion_is_label_free_rank_mean():
    a, b = np.array([0.1, 0.9, 0.5]), np.array([3.0, 1.0, 2.0])
    assert np.allclose(A.fusion_scores(a, b), 0.5 * np.array([1, 3, 2]) / 3 + 0.5 * np.array([3, 1, 2]) / 3)


def test_a3_rule_calibration_redundant_r0():
    """Calibration before the lock (simulation): when R0 carries no information beyond FoSA (a noisier copy of the same
    signal) or no information at all, GO_fusion stays rare (<= 0.05); with complementary information it is frequent."""
    rng = np.random.default_rng(11)

    def go(mode, reps=60, n=250):
        k = 0
        for _ in range(reps):
            y = rng.integers(0, 2, n)
            z = 1.2 * (2 * y - 1)
            rf = z + rng.normal(0, 1, n)
            r0 = {"copy": rf + rng.normal(0, 1.0, n), "noise": rng.normal(0, 1, n), "indep": z + rng.normal(0, 1, n)}[mode]
            f = A.fusion_scores(rf, r0)
            g = np.arange(n)
            a = S.boot_diff(y, f, rf, g, n_boot=150)
            b = S.boot_diff(y, f, r0, g, n_boot=150)
            k += a["lo"] > 0 and b["lo"] > 0
        return k / reps
    assert go("copy") <= 0.05 and go("noise") <= 0.05
    assert go("indep") >= 0.8


