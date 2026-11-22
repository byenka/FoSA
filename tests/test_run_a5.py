"""scripts/run_a5.py: cell list, the A1.2 collapse rule read on ce_loss (not on the total loss with the teacher term), and
the archive-and-rerun path with a fake trainer."""
import json
import os
import sys
import types

import pytest
import yaml

from conftest import CODE

SCR = os.environ.get("J3X_SCRIPTS", os.path.join(CODE, "scripts"))
sys.path.insert(0, SCR)
import run_a5 as RA  # noqa: E402

assert os.path.normcase(os.path.dirname(os.path.abspath(RA.__file__))) == os.path.normcase(SCR)
PLAN = yaml.safe_load(open(os.path.join(CODE, "configs", "run_plan_a5.yaml"), encoding="utf-8"))


def hist(ce_first, ce_last, aux=0.6):
    return [dict(epoch=e, train_loss=(ce_first + (ce_last - ce_first) * e / 14) + aux, ce_loss=ce_first + (ce_last - ce_first) * e / 14,
                 aux_loss=aux) for e in range(15)]


def test_collapse_reads_ce_loss_not_the_total():
    # healthy CE (1.0 -> 0.2) with a teacher floor of 0.6: the TOTAL ratio is 0.8/1.6 = 0.5 here, but with aux 2.0 the total
    # ratio would be 2.2/3.0 = 0.73 > 0.7 and flag a healthy model; the CE rule does not
    assert RA.collapsed_ce(dict(history=hist(1.0, 0.2, aux=2.0)))[0] is False
    assert RA.collapsed_ce(dict(history=hist(1.0, 0.9)))[0] is True                 # CE did not fall: collapse
    assert RA.collapsed_ce(dict(history=hist(1.0, 0.2)[:10]))[0] is True            # too few epochs
    assert RA.collapsed_ce(dict(history=[dict(epoch=0, train_loss=1.0)] * 15))[0] is True   # ce_loss missing


def test_dry_run_lists_eight_cells(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(RA, "ROOT", str(tmp_path))       # an empty output tree: independent of finished cells on this machine
    RA.stage_train(PLAN, dry=True)
    RA.stage_apply(PLAN, dry=True)
    out = capsys.readouterr().out
    assert out.count("dry cv") == 5 and out.count("dry final") == 3 and out.count("dry outputs_a5") == 3


def test_rerun_archives_the_collapsed_cell_and_keeps_the_healthy_one(tmp_path, monkeypatch):
    P = dict(PLAN, out_root=str(tmp_path / "o"))
    monkeypatch.setattr(RA, "ROOT", str(tmp_path))
    calls = []

    def fake(cmd, cwd=None):
        root = cmd[cmd.index("--out-root") + 1]
        mode, seed = cmd[2], int(cmd[cmd.index("--seed") + 1])
        tag = f"seed{seed}" if mode == "final" else f"fold{cmd[cmd.index('--fold') + 1]}"
        d = RA.cell_dir(P, mode, tag, root)
        os.makedirs(d, exist_ok=True)
        calls.append(seed)
        json.dump(dict(history=hist(1.0, 0.95 if seed == 2026 else 0.2)), open(os.path.join(d, "DONE"), "w"))
        return types.SimpleNamespace(returncode=0)

    d = RA.train_cell(P, "final", ["--seed", "2026", "--save-final"], "seed2026", False, run=fake)
    assert calls == [2026, 3026]
    assert json.load(open(os.path.join(d, "RERUN.json")))["seed"] == 3026
    assert RA.collapsed_ce(json.load(open(os.path.join(d, "DONE"))))[0] is False
    assert os.path.exists(os.path.join(str(tmp_path / "o"), "failed"))
    calls.clear()
    assert RA.train_cell(P, "final", ["--seed", "2026", "--save-final"], "seed2026", False, run=fake) == d and calls == []


def test_refuses_without_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(RA, "ROOT", str(tmp_path))
    with pytest.raises(SystemExit, match="LOCKED_A5"):
        RA.main(["train"])
