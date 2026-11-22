"""Amendment J3X-A1.3: the descriptive sensitivity cells (scripts/sens_j3x.py) and the A1.2 rule applied to them."""
import json
import os
import sys
import types

from conftest import CODE

SCR = os.environ.get("J3X_SCRIPTS", os.path.join(CODE, "scripts"))
sys.path.insert(0, SCR)
import sens_j3x as SJ  # noqa: E402

assert os.path.normcase(os.path.dirname(SJ.__file__)) == os.path.normcase(SCR)

GOOD = [0.95, 0.6, 0.5, 0.45, 0.4, 0.35, 0.33, 0.3, 0.28, 0.26, 0.25, 0.24, 0.23, 0.22, 0.22]
BAD = [0.98, 0.70, 1.03, 0.96, 0.97, 0.95, 0.96, 0.94, 0.93, 0.92, 0.9, 0.9, 0.89, 0.9, 0.9]


def fake(tmp, collapse_seeds):
    calls = []

    def run(cmd, cwd=None):
        a = cmd[2:]
        root = a[a.index("--out-root") + 1]
        args = a[:a.index("--out-root")]
        seed = int(args[args.index("--seed") + 1])
        d = SJ.cell_dir(args, os.path.relpath(root, SJ.ROOT))
        os.makedirs(d, exist_ok=True)
        h = BAD if seed in collapse_seeds.get((args[args.index("--model") + 1], args[args.index("--fold") + 1], args[args.index("--lr") + 1]), ()) else GOOD
        json.dump(dict(history=[dict(epoch=i, train_loss=v) for i, v in enumerate(h)], seed=seed), open(os.path.join(d, "DONE"), "w"))
        calls.append((args[args.index("--model") + 1], args[args.index("--fold") + 1], args[args.index("--lr") + 1], seed))
        return types.SimpleNamespace(returncode=0)
    return run, calls


def test_cells_are_the_declared_eleven():
    c = SJ.cells()
    assert len(c) == 11 and c[0][-1] == "3026" and c[0][c[0].index("--lr") + 1] == "3e-05"
    assert sorted((x[x.index("--model") + 1], x[x.index("--lr") + 1]) for x in c[1:]) == sorted([("M0", "1e-05")] * 5 + [("FoSA", "1e-05")] * 5)


def test_sensitivity_cells_get_the_a12_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(SJ, "ROOT", str(tmp_path))
    run, calls = fake(tmp_path, {("M0", "4", "3e-05"): (3026, 4026), ("FoSA", "2", "1e-05"): (2026,)})
    SJ.main([], run=run)
    m0f4 = SJ.cell_dir(SJ.cells()[0], SJ.SENS)
    assert json.load(open(os.path.join(m0f4, "DONE")))["seed"] == 5026                    # two reruns: 4026 then 5026
    assert sorted(os.listdir(os.path.join(tmp_path, SJ.FAILED, "cv", "dme", "M0_dinov3", "lr3e-05", "fold4"))) == ["attempt1", "attempt2"]
    rf2 = SJ.cell_dir(["cv", "--model", "FoSA", "--fold", "2", "--lr", "1e-05"], SJ.SENS)
    assert json.load(open(os.path.join(rf2, "DONE")))["seed"] == 3026                     # one rerun
    assert len(calls) == 11 + 3
    calls.clear()
    SJ.main([], run=run)                                                                   # a second call trains nothing
    assert calls == []
