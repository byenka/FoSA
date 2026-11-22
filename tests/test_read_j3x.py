"""The locked reader on SYNTHETIC worlds (addendum J3X-A1 §6-§8). Kontrak §9.
- gate(): passes on a clean null world, fails on a leaking null, stops on futility;
- run(): refuses without the gate / twice; recovers a planted location effect (GO) and stays STOP on a presence-only effect
  and on an effect carried by wrong landmarks (attribution);
- the rule's false-GO rate on null scores (calibration before the lock, §7)."""
import csv
import json
import os
import shutil

import numpy as np
import pytest
import yaml

from conftest import CODE
from j3x import reader as R
from j3x import stats as S

N_PHOTO = 150


def _p(lab, rng, s_loc, s_pres):
    """3-class probabilities whose s_pres / s_loc carry the given signal strengths."""
    z_pres = (lab >= 1) * 2.0 - 1
    z_loc = np.where(lab == 2, 1.0, np.where(lab == 1, -1.0, 0.0))
    pres = 1 / (1 + np.exp(-(s_pres * z_pres + rng.normal(0, 1, len(lab)))))
    loc = 1 / (1 + np.exp(-(s_loc * z_loc + rng.normal(0, 1, len(lab)))))
    return np.stack([1 - pres, pres * (1 - loc), pres * loc], 1)


def make_world(root, eff_loc=0.0, eff_pres=0.0, perm_like_rf=False, seed=0, null_leak=0.0, futile=False, null_leak_both=0.0,
               source_null=0.0):
    """source_null > 0: the two sources differ in prevalence (like IDRiD / Messidor-1), the null labels are permuted WITHIN
    source (as train.permute_labels does) and the null scores know the source only, with that strength (amendment A1.1)."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, "data", "dme"), exist_ok=True)
    os.makedirs(os.path.join(root, "configs"), exist_ok=True)
    shutil.copy(os.path.join(CODE, "configs", "j3x.yaml"), os.path.join(root, "configs", "j3x.yaml"))
    photos = [f"P{i:03d}" for i in range(N_PHOTO)]
    src_of = {p: ("A" if i % 2 else "B") for i, p in enumerate(photos)}
    if source_null:
        lab = np.array([rng.choice([0, 1, 2], p=[0.2, 0.05, 0.75] if src_of[p] == "A" else [0.4, 0.45, 0.15]) for p in photos])
    else:
        lab = rng.choice([0, 1, 2], N_PHOTO, p=[0.4, 0.3, 0.3])
    items = []
    for i, p in enumerate(photos):
        for rep in (-1, 0, 1, 2):
            items.append(dict(item_id=p if rep < 0 else f"{p}_s{rep}", image_id=p, rep=rep, cond="orig" if rep < 0 else "shift",
                              image_rel="x", mask_rel="x", role=f"fold{i % 5}", fold=i % 5, group=p, source="A" if i % 2 else "B",
                              set="dme", lm_ok=1, lm_src="orig", fovea_x=1, fovea_y=1, od_x=2, od_y=1))
    for k in range(4):                                            # external IDRiD test + Messidor-2 items (final predictions)
        items.append(dict(item_id=f"DME_IDRiDte_{k + 1:03d}", image_id=f"DME_IDRiDte_{k + 1:03d}", rep=-1, cond="orig", image_rel="x", mask_rel="x",
                          role="external_test", fold=-1, group=f"DME_IDRiDte_{k + 1:03d}", source="IDRiD", set="dme", lm_ok=1, lm_src="orig",
                          fovea_x=1, fovea_y=1, od_x=2, od_y=1))
    with open(os.path.join(root, "data", "dme", "j3x_items.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
    with open(os.path.join(root, "data", "dme", "dme_labels_pool.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "dme"])
        w.writerows(zip(photos, lab))
    lrs = {R.tag(m): 1e-4 for m in R.CONFIGS} | {R.tag(m, "eva02"): 1e-4 for m in R.CONFIGS} | {s: 1e-4 for s in R.SOTA}
    yaml.safe_dump(lrs, open(os.path.join(root, "configs", "lr_selected.yaml"), "w"))
    lab_of = dict(zip(photos, lab))

    def write(path, rows_lab, s_loc, s_pres, extra=None, labels_perm=None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ids = [it["item_id"] for it in rows_lab]
        P = _p(np.array([lab_of.get(it["image_id"], 0) if labels_perm is None else labels_perm[it["image_id"]] for it in rows_lab]),
               rng, s_loc, s_pres)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "image_id", "rep", "cond", "y", "p0", "p1", "p2"])
            for it, p in zip(rows_lab, P):
                w.writerow([it["item_id"], it["image_id"], it["rep"], it["cond"], -1] + [repr(float(v)) for v in p])
        if labels_perm is not None:
            with open(os.path.join(os.path.dirname(path), "labels_perm.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image_id", "dme"])
                w.writerows(sorted(labels_perm.items()))

    strength = {R.tag(m): (1.0, 1.0) for m in R.CONFIGS} | {s: (1.0, 1.0) for s in R.SOTA}
    strength |= {R.tag(m, "eva02"): (1.0, 1.0) for m in ("M0", "FoSA")}
    strength["FoSA_dinov3"] = (1.0 + eff_loc, 1.0 + eff_pres)
    strength["FoSA_eva02"] = (1.0 + eff_loc, 1.0 + eff_pres)
    if perm_like_rf:
        strength["FoSA-perm_dinov3"] = strength["FoSA_dinov3"]
    if futile:
        strength["FoSA_dinov3"] = (0.3, 1.0)
    pool = [it for it in items if it["role"].startswith("fold")]
    for t, (sl, sp) in strength.items():
        for k in range(5):
            write(R.cell("cv", "dme", t, 1e-4, f"fold{k}", os.path.join(root, "outputs")), [it for it in pool if it["fold"] == k], sl, sp)
    for r in range(8):                                              # null: permuted labels within source strata
        prng = np.random.default_rng(1000 + r)
        if source_null:
            perm = {}
            for s in ("A", "B"):
                ids = [p for p in photos if src_of[p] == s]
                perm.update(zip(ids, prng.permutation([lab_of[p] for p in ids])))
        else:
            perm = dict(zip(photos, prng.permutation(lab)))
        for m in ("M0", "FoSA"):
            # a clean null carries no signal about the permuted held-out labels; a leak does (signal w.r.t. them)
            sl = null_leak_both + (null_leak if m == "FoSA" else 0.0)
            path = R.cell("null", "dme", R.tag(m), 1e-4, f"rep{r}", os.path.join(root, "outputs"))
            rows0 = [it for it in pool if it["fold"] == 0]
            write(path, rows0, sl, 0.0, labels_perm=perm)
            if source_null:                                         # overwrite: scores that know the source and nothing else
                with open(path, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["item_id", "image_id", "rep", "cond", "y", "p0", "p1", "p2"])
                    for it in rows0:
                        a = source_null * (1.0 if src_of[it["image_id"]] == "A" else -1.0)
                        z = a + sl * (1.0 if perm[it["image_id"]] == 2 else -1.0) + rng.normal(0, 1)
                        loc = 1 / (1 + np.exp(-z))
                        pres = 1 / (1 + np.exp(-(a + rng.normal(0, 1))))
                        w.writerow([it["item_id"], it["image_id"], it["rep"], it["cond"], -1,
                                    repr(float(1 - pres)), repr(float(pres * (1 - loc))), repr(float(pres * loc))])
    os.makedirs(os.path.join(root, "prereg"), exist_ok=True)
    open(os.path.join(root, "prereg", "LOCKED"), "w").write("synthetic")
    return lab_of


def add_externals(root, seed=0):
    """Final cells (3 seeds), Messidor-2 / IDRiD / RFMiD labels, R0 scores and the AUD exclusion list of a synthetic world."""
    rng = np.random.default_rng(seed + 7)
    out = os.path.join(root, "outputs")
    m2 = [f"M2_IM{k:04d}" for k in range(60)]
    y_m2 = rng.integers(0, 2, 60)
    idr = [f"DME_IDRiDte_{k + 1:03d}" for k in range(4)]
    y_id = [0, 1, 2, 2]
    for t in ["FoSA_dinov3", "M0_dinov3", "S1", "S2", "S3", "S4-z", "C1"]:
        for s in (2026, 2027, 2028):
            p = os.path.join(out, "final", "dme", t, "lr0.0001", f"seed{s}", "pred.csv")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            lab = np.concatenate([np.array(y_id), y_m2 * 2])
            P = _p(lab, rng, 1.0, 1.0)
            with open(p, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["item_id", "image_id", "rep", "cond", "y", "p0", "p1", "p2"])
                for i, pp in zip(idr + m2, P):
                    w.writerow([i, i, -1, "orig", -1] + [repr(float(v)) for v in pp])
    os.makedirs(os.path.join(root, "data", "external", "Messidor2", "labels"), exist_ok=True)
    with open(os.path.join(root, "data", "external", "Messidor2", "labels", "messidor_data.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id_code", "diagnosis", "adjudicated_dme", "adjudicated_gradable"])
        for i, y in zip(m2, y_m2):
            w.writerow([i[3:] + ".JPG", 0, float(y), 1.0 if i != "M2_IM0059" else 0.0])
    with open(os.path.join(root, "data", "dme", "dme_images.csv"), "w", newline="") as f:   # the real J3 pool table: no test ids
        w = csv.writer(f)
        w.writerow(["image_id", "dme"])
        w.writerows([(f"IDRiD_{k + 1:03d}", 2) for k in range(4)])
    os.makedirs(os.path.join(root, "data", "dme_raw", "idrid"), exist_ok=True)              # the real IDRiD test table layout
    with open(os.path.join(root, R.IDRID_TEST), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Image name", "Retinopathy grade", "Risk of macular edema "])
        w.writerows([(f"IDRiD_{k + 1:03d}", 2, y) for k, y in enumerate(y_id)])
    os.makedirs(os.path.join(root, "data", "audit"), exist_ok=True)
    with open(os.path.join(root, "data", "audit", "j3x_exclude_external.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "set", "duplicate_of", "duplicate_set", "decision"])
        w.writerow(["M2_IM0000", "m2", "P000", "dme", "DUPLICATE"])
        w.writerow(["RFMiD_te_1", "rf_te", "RFMiD_tr_5", "rf_trva", "REVIEW"])
    with open(os.path.join(root, "data", "audit", "j3x_dups.csv"), "w", newline="") as f:   # one within-Messidor-2 duplicate
        w = csv.writer(f)
        w.writerow(["query_id", "query_split", "train_id", "train_split", "decision"])
        w.writerow(["M2_IM0001", "m2", "M2_IM0002", "m2", "DUPLICATE"])
        w.writerow(["M2_IM0003", "m2", "P001", "dme", "DUPLICATE"])
    items = R.read_items(os.path.join(root, "data", "dme", "j3x_items.csv"))
    os.makedirs(os.path.join(root, "outputs_r0"), exist_ok=True)
    with open(os.path.join(root, "outputs_r0", "r0_scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "image_id", "rep", "set", "r0"])
        for i, m in items.items():
            w.writerow([i, m["image_id"], m["rep"], "dme", repr(float(rng.random()))])
        for i in m2:
            w.writerow([i, i, -1, "messidor2", repr(float(rng.random()))])
    conds = yaml.safe_load(open(os.path.join(root, "configs", "j3x.yaml")))["rfmid"]["conditions"]
    rf_ids = list(range(1, 81))
    Y = {c: rng.integers(0, 2, len(rf_ids)) for c in conds}
    for t in ("FoSA_dinov3", "M0_dinov3"):
        for s in (2026, 2027, 2028):
            p = os.path.join(out, "final", "rfmid", t, "lr0.0001", f"seed{s}", "pred.csv")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["item_id", "image_id", "rep", "cond"] + [f"y_{c}" for c in conds] + [f"p_{c}" for c in conds])
                for k, i in enumerate(rf_ids):
                    pr = [1 / (1 + np.exp(-(Y[c][k] * 2 - 1 + rng.normal()))) for c in conds]
                    w.writerow([f"RFMiD_te_{i}", f"RFMiD_te_{i}", -1, "orig"] + [-1.0] * len(conds) + [repr(float(v)) for v in pr])
    gt = os.path.join(root, "data", "external", "RFMiD", "labels", "all_classes")
    os.makedirs(gt, exist_ok=True)
    with open(os.path.join(gt, "c. RFMiD_Testing_Labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Disease_Risk"] + conds)
        for k, i in enumerate(rf_ids):
            w.writerow([i, 1] + [int(Y[c][k]) for c in conds])


def test_run_end_to_end_on_a_full_synthetic_world(tmp_path, monkeypatch):
    """run() must complete on every block (CV decisions, SOTA + Holm, R0, decentering, Messidor-2, IDRiD, RFMiD) and write
    the summary once: a crash after unblinding would endanger the read-once rule."""
    make_world(str(tmp_path), eff_loc=2.0)
    add_externals(str(tmp_path))
    point(monkeypatch, str(tmp_path))
    json.dump(dict(verdict="PASS"), open(tmp_path / "prereg" / "GATE_B1_PASSED", "w"))
    out = R.run(n_boot=60)
    assert out["primary"]["decision"]["GO"]
    assert set(out["sota"]) == set(R.SOTA) and all("p_holm" in v for v in out["sota"].values())
    m2 = out["external"]["messidor2"]
    assert m2["n"] == 58 and m2["excluded_aud1"] == 1 and m2["bootstrap_unit"] == "image"   # 1 excluded, 1 ungradable
    assert m2["bootstrap_groups"] == 57                                                     # the m2~m2 duplicate pair is one group
    assert "R0" in m2["auc"] and 0 <= m2["operating_point"]["sensitivity"] <= 1
    rf = out["external"]["rfmid"]
    assert rf["n"] == 79 and rf["excluded_aud2"] == 1 and "diff" in rf["R1_macula"] and "diff" in rf["R2_disc"]
    assert set(out["external"]["idrid_test_descriptive"]) == {"FoSA_dinov3", "M0_dinov3", "S1", "S2", "S3", "S4-z", "C1"}
    assert all(v["n"] == 4 for v in out["external"]["idrid_test_descriptive"].values())      # read from the real-layout table
    assert R.idrid_test_labels() == {"DME_IDRiDte_001": 0, "DME_IDRiDte_002": 1, "DME_IDRiDte_003": 2, "DME_IDRiDte_004": 2}
    assert (tmp_path / "results" / "j3x" / "summary.json").exists() and (tmp_path / "results" / "j3x" / "cv_pooled.csv").exists()
    with pytest.raises(SystemExit):
        R.run(n_boot=60)


def point(monkeypatch, root):
    monkeypatch.setattr(R, "ROOT", root)
    monkeypatch.setattr(R, "OUT", os.path.join(root, "outputs"))
    monkeypatch.setattr(R, "RES", os.path.join(root, "results", "j3x"))
    monkeypatch.setattr(R, "PRE", os.path.join(root, "prereg"))


def test_gate_passes_on_a_clean_null_world(tmp_path, monkeypatch):
    make_world(str(tmp_path), eff_loc=0.5)
    point(monkeypatch, str(tmp_path))
    rec = R.gate(n_boot=200)
    assert rec["null"]["replicates"] == 8 and rec["verdict"] == "PASS", rec["verdict"]
    assert os.path.exists(tmp_path / "prereg" / "GATE_B1_PASSED")
    assert all(os.path.exists(tmp_path / p) for p in rec["pred_sha256"])


def test_gate_fails_on_a_leaking_null(tmp_path, monkeypatch):
    """Null scores that still separate the PERMUTED labels (leak through landmarks or pipeline) must fail the gate."""
    make_world(str(tmp_path), null_leak=3.0)
    point(monkeypatch, str(tmp_path))
    rec = R.gate(n_boot=200)
    assert rec["verdict"] == "FAIL_null" and not os.path.exists(tmp_path / "prereg" / "GATE_B1_PASSED")


def test_gate_fails_when_both_arms_leak_equally(tmp_path, monkeypatch):
    """Equal leaks give no GO_null (no difference between arms) but AUCs far from 0.5: the median-deviation condition must
    fail the gate on its own (MUT-R7)."""
    make_world(str(tmp_path), null_leak_both=3.0)
    point(monkeypatch, str(tmp_path))
    rec = R.gate(n_boot=200)
    assert rec["null"]["go_null"] == 0 and rec["verdict"] == "FAIL_null"


def test_a11_source_knowing_null_fails_the_pooled_rule_but_passes_the_within_source_rule(tmp_path, monkeypatch):
    """Amendment J3X-A1.1, positive control: labels permuted within sources of different prevalence and null scores that
    know only the source. The pooled A1 rule fails (the defect found on the real null, 2026-11-15); the within-source rule
    passes, because nothing about the permuted labels inside a source is known."""
    make_world(str(tmp_path), eff_loc=0.5, source_null=3.0)
    point(monkeypatch, str(tmp_path))
    rec = R.gate(n_boot=200)
    assert not rec["null"]["passed_pooled_A1_reported_only"], rec["null"]["median_dev_pooled_A1"]
    assert all(v >= R.NULL_DEV for v in rec["null"]["median_dev_pooled_A1"].values())
    assert rec["verdict"] == "PASS", (rec["verdict"], rec["null"]["median_dev"])


def test_a11_leak_inside_sources_still_fails(tmp_path, monkeypatch):
    """Amendment J3X-A1.1, negative control: the same source-structured world, but both arms also separate the permuted
    labels inside each source (a real leak, no GO_null). The within-source rule must fail the gate."""
    make_world(str(tmp_path), eff_loc=0.5, source_null=3.0, null_leak_both=3.0)
    point(monkeypatch, str(tmp_path))
    rec = R.gate(n_boot=200)
    assert rec["null"]["go_null"] == 0 and rec["verdict"] == "FAIL_null", rec["null"]["median_dev"]


def test_auc_within_matches_naive_same_stratum_pair_count():
    """Differential test of stats.auc_within against a naive count over same-stratum positive/negative pairs (ties 1/2)."""
    rng = np.random.default_rng(5)
    for _ in range(30):
        n = int(rng.integers(20, 80))
        y = rng.integers(0, 2, n)
        s = np.round(rng.normal(size=n), 1)                       # rounded: ties occur
        st = rng.choice(["a", "b", "c"], n)
        num = den = 0.0
        for i in range(n):
            for j in range(n):
                if st[i] == st[j] and y[i] == 1 and y[j] == 0:
                    num += 1.0 if s[i] > s[j] else (0.5 if s[i] == s[j] else 0.0)
                    den += 1
        assert abs(S.auc_within(y, s, st) - num / den) < 1e-12
    y, s = rng.integers(0, 2, 50), rng.normal(size=50)
    assert abs(S.auc_within(y, s, np.zeros(50)) - S.auc(y, s)) < 1e-12        # one stratum = the ordinary AUC
    st = np.array(["a"] * 50 + ["b"] * 5)                                      # stratum b has one class: it is skipped
    assert abs(S.auc_within(np.r_[y, np.ones(5)], np.r_[s, np.zeros(5)], st) - S.auc(y, s)) < 1e-12
    with pytest.raises(ValueError):
        S.auc_within([1, 0], [0.1, 0.2], ["a", "b"])                           # no stratum has both classes


def test_a14_incomplete_idrid_test_table_aborts_before_any_summary(tmp_path, monkeypatch):
    """A1.4: a label table that misses a predicted IDRiD test photograph must abort (no summary written)."""
    make_world(str(tmp_path), eff_loc=2.0)
    add_externals(str(tmp_path))
    point(monkeypatch, str(tmp_path))
    json.dump(dict(verdict="PASS"), open(tmp_path / "prereg" / "GATE_B1_PASSED", "w"))
    p = tmp_path / R.IDRID_TEST
    rows = p.read_text(encoding="utf-8-sig").splitlines()
    p.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8-sig")             # drop IDRiD_004
    with pytest.raises(SystemExit):
        R.run(n_boot=60)
    assert not (tmp_path / "results" / "j3x" / "summary.json").exists()


def test_a13_sensitivity_replaces_only_m0_fold4(tmp_path, monkeypatch):
    """Amendment J3X-A1.3 (descriptive): the reader swaps M0 fold 4 for the outputs_sens cell and nothing else; the
    confirmatory primary is unchanged; a missing sensitivity cell is reported, never fatal."""
    make_world(str(tmp_path), eff_loc=2.0)
    add_externals(str(tmp_path))
    point(monkeypatch, str(tmp_path))
    json.dump(dict(verdict="PASS"), open(tmp_path / "prereg" / "GATE_B1_PASSED", "w"))
    lab = R.read_csv_map(str(tmp_path / "data" / "dme" / "dme_labels_pool.csv"), "image_id", "dme")
    items = R.read_items(str(tmp_path / "data" / "dme" / "j3x_items.csv"))
    src = R.cell("cv", "dme", "M0_dinov3", 1e-4, "fold4", str(tmp_path / "outputs"))
    dst = R.cell("cv", "dme", "M0_dinov3", 1e-4, "fold4", str(tmp_path / "outputs_sens"))
    os.makedirs(os.path.dirname(dst))
    with open(src, newline="") as f:                                   # a perfect M0 on fold 4: P(DME 2) = label
        rows = list(csv.DictReader(f))
    with open(dst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "image_id", "rep", "cond", "y", "p0", "p1", "p2"])
        for r in rows:
            y = lab[r["image_id"]]
            p = [0.98 if y == k else 0.01 for k in range(3)]
            w.writerow([r["item_id"], r["image_id"], r["rep"], r["cond"], -1] + [repr(v) for v in p])
    out = R.run(n_boot=60)
    s = out["a13_sensitivity_m0_fold4"]
    assert s["status"] == "ok" and s["descriptive"]
    assert s["auc_m0_loc_shift"] > out["auc"]["M0_dinov3"]["shift"]["loc"]          # the swap is used
    arms = R.cv_preds("M0_dinov3", 1e-4)
    arms.update(R.load_pred(dst))
    pool = [i for i, m in items.items() if m["role"].startswith("fold")]
    assert abs(s["auc_m0_loc_shift"] - S.auc(*R.tables(arms, lab, items, pool)["shift"]["loc"][:2])) < 1e-12
    assert out["primary"]["loc_rf_vs_m0"]["diff"] != s["loc_rf_vs_m0"]["diff"]     # the primary is untouched
    os.remove(tmp_path / "results" / "j3x" / "summary.json")
    shutil.rmtree(tmp_path / "outputs_sens")
    assert R.run(n_boot=60)["a13_sensitivity_m0_fold4"]["status"] == "missing"


def test_a13_lr_robustness_reads_the_1e5_cells(tmp_path, monkeypatch):
    """A1.3 (b): with the lr-1e-5 cells equal to the CV cells, every number equals the primary one (differential); with
    FoSA's 1e-5 cells taken from M0 the gain is 0; a missing cell gives status `missing`."""
    make_world(str(tmp_path), eff_loc=2.0)
    add_externals(str(tmp_path))
    point(monkeypatch, str(tmp_path))
    json.dump(dict(verdict="PASS"), open(tmp_path / "prereg" / "GATE_B1_PASSED", "w"))

    def place(src_tag, dst_tag):
        for k in range(5):
            s = R.cell("cv", "dme", src_tag, 1e-4, f"fold{k}", str(tmp_path / "outputs"))
            d = R.cell("cv", "dme", dst_tag, 1e-5, f"fold{k}", str(tmp_path / "outputs_sens"))
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy(s, d)

    assert R.run(n_boot=60)["a13_lr_robustness_1e-5"]["status"] == "missing"
    os.remove(tmp_path / "results" / "j3x" / "summary.json")
    place("M0_dinov3", "M0_dinov3")
    place("FoSA_dinov3", "FoSA_dinov3")
    out = R.run(n_boot=60)
    lr = out["a13_lr_robustness_1e-5"]
    assert lr["status"] == "ok" and lr["descriptive"]
    for k in ("diff", "lo", "hi"):
        assert abs(lr["loc_rf_vs_m0"][k] - out["primary"]["loc_rf_vs_m0"][k]) < 1e-12
        assert abs(lr["spec_rf_vs_m0"][k] - out["primary"]["spec_rf_vs_m0"][k]) < 1e-12
    assert lr["P1_as_if"] == out["primary"]["decision"]["P1"] and lr["C1b_as_if"] == out["primary"]["decision"]["C1b"]
    os.remove(tmp_path / "results" / "j3x" / "summary.json")
    place("M0_dinov3", "FoSA_dinov3")
    lr = R.run(n_boot=60)["a13_lr_robustness_1e-5"]
    assert lr["loc_rf_vs_m0"]["diff"] == 0 and not lr["P1_as_if"]


def test_a12_record_discloses_reruns_and_remaining_collapses(tmp_path, monkeypatch):
    """Amendment J3X-A1.2: the summary lists every rerun cell and every kept cell that still meets the collapse rule."""
    point(monkeypatch, str(tmp_path))
    out = os.path.join(str(tmp_path), "outputs")

    def cell(path, losses, rerun=False):
        d = os.path.join(out, *path)
        os.makedirs(d, exist_ok=True)
        json.dump(dict(history=[dict(epoch=i, train_loss=v) for i, v in enumerate(losses)]), open(os.path.join(d, "DONE"), "w"))
        if rerun:
            json.dump(dict(rule="J3X-A1.2", attempt=1, seed=3026), open(os.path.join(d, "RERUN.json"), "w"))

    cell(("cv", "dme", "M0_dinov3", "lr3e-05", "fold0"), [0.95, 0.5, 0.22], rerun=True)
    cell(("cv", "dme", "M1_dinov3", "lr3e-05", "fold1"), [0.95, 0.97, 0.88])
    cell(("final", "dme", "S1", "lr0.0001", "seed2027"), [1.0, 0.8, 0.75])
    cell(("null", "dme", "M0_dinov3", "lr3e-05", "rep0"), [1.0, 0.95, 0.9])           # null cells are not B2 cells
    r = R.a12_record()
    assert r["reruns"] == ["outputs/cv/dme/M0_dinov3/lr3e-05/fold0/RERUN.json"]
    assert [x["cell"] for x in r["still_collapsed"]] == ["outputs/cv/dme/M1_dinov3/lr3e-05/fold1",
                                                         "outputs/final/dme/S1/lr0.0001/seed2027"]


def test_gate_stops_on_futility(tmp_path, monkeypatch):
    make_world(str(tmp_path), futile=True)
    point(monkeypatch, str(tmp_path))
    rec = R.gate(n_boot=200)
    assert rec["verdict"] == "STOP_futility" and rec["premise"]["delta_auc_loc_shift"] < R.FUTILITY


def test_run_refuses_without_gate_and_reads_once(tmp_path, monkeypatch):
    make_world(str(tmp_path), eff_loc=0.5)
    point(monkeypatch, str(tmp_path))
    with pytest.raises(SystemExit):
        R.run(n_boot=50)                                            # no gate yet
    os.makedirs(tmp_path / "results" / "j3x")
    open(tmp_path / "results" / "j3x" / "summary.json", "w").write("{}")
    json.dump(dict(verdict="PASS"), open(tmp_path / "prereg" / "GATE_B1_PASSED", "w"))
    with pytest.raises(SystemExit):
        R.run(n_boot=50)                                            # summary exists: read once


def _primary(root, monkeypatch, **kw):
    make_world(root, **kw)
    point(monkeypatch, root)
    items = R.read_items()
    labels = R.read_csv_map(os.path.join(root, "data", "dme", "dme_labels_pool.csv"), "image_id", "dme")
    pool = [i for i, m in items.items() if m["role"].startswith("fold")]
    T = {t: R.tables(R.cv_preds(t, 1e-4), labels, items, pool) for t in ("FoSA_dinov3", "M0_dinov3", "FoSA-perm_dinov3")}
    loc = R.contrast(T["FoSA_dinov3"], T["M0_dinov3"], n_boot=300)
    spec = R.specificity(T["FoSA_dinov3"], T["M0_dinov3"], n_boot=300)
    attr = R.contrast(T["FoSA_dinov3"], T["FoSA-perm_dinov3"], n_boot=300)
    return R.decide_main(loc, spec, attr)


def test_planted_location_effect_is_GO(tmp_path, monkeypatch):
    assert _primary(str(tmp_path), monkeypatch, eff_loc=2.0)["GO"]


def test_presence_only_effect_is_not_GO(tmp_path, monkeypatch):
    d = _primary(str(tmp_path), monkeypatch, eff_loc=0.0, eff_pres=2.0)
    assert not d["GO"] and not d["P1"]


def test_effect_larger_on_presence_fails_specificity(tmp_path, monkeypatch):
    """A gain on T-loc that is smaller (on the logit scale) than the gain on T-pres: P1 holds, C1b must fail (MUT-R3)."""
    d = _primary(str(tmp_path), monkeypatch, eff_loc=0.6, eff_pres=4.0)
    assert d["P1"] and not d["C1b"] and not d["GO"]


def test_effect_with_wrong_landmarks_fails_attribution(tmp_path, monkeypatch):
    d = _primary(str(tmp_path), monkeypatch, eff_loc=2.0, perm_like_rf=True)
    assert d["P1"] and not d["A"] and not d["GO"]


def test_rule_false_go_rate_on_null(tmp_path, monkeypatch):
    """Calibration (addendum §7): with no effect, GO_main must be rare (<= 1 of 20 worlds)."""
    gos = sum(_primary(str(tmp_path / f"w{s}"), monkeypatch, seed=s)["GO"] for s in range(20))
    assert gos <= 1


def test_holm_and_boot_p():
    adj = S.holm(dict(a=0.01, b=0.04, c=0.03))
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12
    assert S.boot_p(np.array([0.1, 0.2, -0.1, 0.3]), 0.1) == 0.5


def test_stats_auc_equals_j3_and_sklearn():
    import sys
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, os.path.join(CODE, "ref_J3", "code", "scripts"))
    try:
        from a18_premise import auc as j3_auc
    except Exception:
        j3_auc = None
    finally:
        sys.path.pop(0)
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 300), np.round(rng.random(300), 2)          # ties on purpose
    assert abs(S.auc(y, s) - roc_auc_score(y, s)) < 1e-12
    if j3_auc is not None:
        assert abs(S.auc(y, s) - j3_auc(y, s)) < 1e-12
