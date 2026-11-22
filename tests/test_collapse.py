"""Amendment J3X-A1.2: the training-collapse rule and its rerun procedure (scripts/collapse_j3x.py)."""
import json
import os
import sys
import types

import pytest

from conftest import CODE

SCR = os.environ.get("J3X_SCRIPTS", os.path.join(CODE, "scripts"))
sys.path.insert(0, SCR)
import collapse_j3x as C  # noqa: E402
import run_j3x as RJ  # noqa: E402

assert os.path.normcase(os.path.dirname(C.__file__)) == os.path.normcase(SCR)


def hist(*v):
    return dict(history=[dict(epoch=i, train_loss=x) for i, x in enumerate(v)])


TMPL_2026 = [0.9458, 0.9738, 1.0091, 0.9714, 0.9645, 0.9787, 0.9929, 0.9149, 0.8893, 0.8769, 0.8904, 0.8943, 0.8614, 0.8685, 0.8842]
FOSA_2026 = [0.9422, 0.6293, 0.4879, 0.4735, 0.4059, 0.4223, 0.3238, 0.3290, 0.2861, 0.2567, 0.2835, 0.2631, 0.2438, 0.2212, 0.2217]


def test_rule_flags_the_observed_collapse_and_not_normal_training():
    assert C.collapsed(hist(*TMPL_2026), 15)[0]                       # the observed collapse (ratio 0.935)
    assert not C.collapsed(hist(*FOSA_2026), 15)[0]                  # normal training (ratio 0.235)
    assert not C.collapsed(hist(1.0825, *[0.8] * 13, 0.5214), 15)[0]  # slowest normal run seen (S1 3e-5, ratio 0.48)
    assert C.collapsed(hist(1.0, *[0.9] * 13, 0.71), 15)[0]           # just above 0.7
    assert not C.collapsed(hist(1.0, *[0.9] * 13, 0.69), 15)[0]       # just below
    assert C.collapsed(hist(1.0, 0.5), 15)[0]                         # incomplete
    assert C.collapsed(hist(1.0, *[0.5] * 13, float("nan")), 15)[0]   # non-finite


def test_real_fold0_cells_if_present():
    """On the copied-back B2 cells: FoSA-tmpl fold 0 (seed 2026) is the only collapse among the DINOv3 fold-0 arms."""
    base = os.path.join(CODE, "outputs", "cv", "dme")
    p = os.path.join(base, "FoSA-tmpl_dinov3", "lr3e-05", "fold0", "DONE")
    if not os.path.exists(p) or os.path.exists(os.path.join(os.path.dirname(p), "RERUN.json")):
        pytest.skip("original B2 fold-0 cells not on this machine")
    assert C.collapsed(json.load(open(p)), 15)[0]
    for m in ("M0", "FoSA", "FoSA-perm", "M1", "M12"):
        q = os.path.join(base, f"{m}_dinov3", "lr3e-05", "fold0", "DONE")
        assert not C.collapsed(json.load(open(q)), 15)[0], m


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """A temporary project root with one cv and one final cell; train_j3x.py is replaced by a fake that writes a DONE whose
    history comes from `world.next_history` and records the arguments."""
    root = str(tmp_path)
    for mod in (C, RJ):
        monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(C, "FAILED", os.path.join(root, "outputs_failed"))
    monkeypatch.setattr(C, "RERUN_ROOT", os.path.join(root, "outputs_rerun"))
    cells = [["cv", "--model", "FoSA-tmpl", "--backbone", "dinov3", "--fold", "0", "--lr", "3e-05"],
             ["final", "--model", "M0", "--backbone", "dinov3", "--seed", "2027", "--save-final", "--lr", "3e-05"]]
    monkeypatch.setattr(C, "b2_cells", lambda: cells)
    monkeypatch.setattr(C, "epochs", lambda: 15)
    world = types.SimpleNamespace(calls=[], next_history=FOSA_2026)

    def write_cell(d, h, seed):
        os.makedirs(d, exist_ok=True)
        json.dump(dict(hist(*h), seed=seed), open(os.path.join(d, "DONE"), "w"))
        open(os.path.join(d, "pred.csv"), "w").write(f"seed {seed}\n")

    def fake_run(cmd, cwd=None):
        args = cmd[2:]
        world.calls.append(args)
        out_root = args[args.index("--out-root") + 1]
        a = args[:args.index("--out-root")]
        rel = os.path.relpath(RJ.cell_dir(a), os.path.join(root, "outputs"))
        write_cell(os.path.join(out_root, rel), world.next_history, int(a[a.index("--seed") + 1]))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(C.subprocess, "run", fake_run)
    write_cell(RJ.cell_dir(cells[0]), TMPL_2026, 2026)                  # collapsed
    write_cell(RJ.cell_dir(cells[1]), TMPL_2026, 2027)                  # collapsed
    world.cells, world.write_cell = cells, write_cell
    return world


def test_rerun_archives_the_collapse_and_installs_the_new_seed(sandbox):
    C.rerun()
    cv_dir, fin_dir = (RJ.cell_dir(c) for c in sandbox.cells)
    assert sorted(int(a[a.index("--seed") + 1]) for a in sandbox.calls) == [3026, 3027]
    for d, base in ((cv_dir, 2026), (fin_dir, 2027)):
        assert json.load(open(os.path.join(d, "DONE")))["seed"] == base + 1000                  # canonical folder = rerun
        assert json.load(open(os.path.join(d, "RERUN.json")))["seed"] == base + 1000
        old = os.path.join(C.FAILED, os.path.relpath(d, RJ.ROOT), "attempt1", "DONE")
        assert json.load(open(old))["seed"] == base                                            # the collapse is archived
    assert not C.collapsed(json.load(open(os.path.join(cv_dir, "DONE"))), 15)[0]
    assert all(x["status"] == "ok" for x in C.scan(write=False))


def test_reruns_stop_after_two(sandbox):
    sandbox.next_history = TMPL_2026                                   # every rerun collapses again
    C.rerun()
    cv_dir = RJ.cell_dir(sandbox.cells[0])
    seeds = sorted(int(a[a.index("--seed") + 1]) for a in sandbox.calls if a[0] == "cv")
    assert seeds == [3026, 4026]                                       # exactly two reruns, seeds +1000 and +2000
    assert C.attempts(cv_dir) == ["attempt1", "attempt2"]
    assert json.load(open(os.path.join(cv_dir, "DONE")))["seed"] == 4026                     # the last attempt stays


def test_healthy_cells_are_never_touched(sandbox):
    for c in sandbox.cells:
        sandbox.write_cell(RJ.cell_dir(c), FOSA_2026, 2026)
    C.rerun()
    assert sandbox.calls == [] and not os.path.exists(C.FAILED)
