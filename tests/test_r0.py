"""R0 port (kontrak §8): rule, geometry and the end-to-end replication of the J3 x_rule AUCs."""
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import CODE

sys.path.insert(0, os.path.join(CODE, "scripts"))
import r0_j2 as R0  # noqa: E402


def lm(f, o):
    return dict(fovea_xy=list(f), od_xy=list(o))


def test_rule_takes_the_strongest_hard_exudate_inside_the_edge():
    L = lm((500.0, 500.0), (800.0, 500.0))                         # d_OF = 300 px, edge 0.333 d_OF ~ 100 px
    q = np.array([[550.0, 500.0], [700.0, 500.0], [500.0, 560.0]])
    s = np.array([0.4, 0.99, 0.7])
    assert R0.rule_score(q, s, L) == 0.7                          # the 0.99 detection lies outside the edge
    assert R0.rule_score(np.zeros((0, 2)), np.zeros(0), L) == 0.0


def test_item_points_move_with_the_copy_matrix_and_drop_points_outside():
    det = (np.array([[100.0, 100.0], [1000.0, 10.0]]), np.array([0.5, 0.6]), np.array([3, 3], np.int8))
    M = np.array([[1.0, 0, 50.0], [0, 1.0, 0]])
    q, s = R0.item_points(det, M)
    assert np.allclose(q, [[150.0, 100.0]]) and np.allclose(s, [0.5])
    det2 = (det[0], det[1], np.array([1, 3], np.int8))            # a non-Hard_EX detection never counts
    assert len(R0.item_points(det2, np.array([[1.0, 0, 0], [0, 1.0, 0]]))[0]) == 1


def test_template_policy_is_the_j3_one():
    rows = [dict(rep=-1, lm=lm((400, 500), (700, 500)), lm_ok=1), dict(rep=-1, lm=lm((600, 500), (900, 500)), lm_ok=1),
            dict(rep=0, lm=lm((0, 0), (1, 0)), lm_ok=0)]
    tm = R0.rule_template(rows)
    assert np.allclose(tm[False]["fovea_xy"], [500, 500])
    assert R0.lm_of(rows[2], tm) == tm[False] and R0.lm_of(rows[0], tm) is rows[0]["lm"]


def test_port_reproduces_the_j3_rule_aucs_exactly():
    if not (os.path.exists(R0.POOL_DET) and os.path.exists(os.path.join(CODE, "data", "dme", "dme_labels_pool.csv"))):
        pytest.skip("J3 detections or pool labels not on this machine")
    r = subprocess.run([sys.executable, os.path.join(CODE, "scripts", "r0_j2.py"), "check-j3"], cwd=CODE, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-500:]


def test_rule_template_ignores_failed_readings():
    rows = [dict(rep=-1, lm=lm((400, 500), (700, 500)), lm_ok=1), dict(rep=-1, lm=lm((512, 512), (512, 512)), lm_ok=0)]
    assert np.allclose(R0.rule_template(rows)[False]["fovea_xy"], [400, 500])
