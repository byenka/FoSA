"""Addendum J3X-A4: FGADR mask-derived DME grades (scripts/fgadr_targets.py): controls and a differential test against the
J3 A18 target function (ref_J3/code/scripts/a18_premise.py::mask_targets, the locked J3 definition)."""
import importlib.util
import os
import sys

import numpy as np

from conftest import CODE

sys.path.insert(0, os.environ.get("J3X_SCRIPTS", os.path.join(CODE, "scripts")))
import fgadr_targets as F  # noqa: E402


def j3_mask_targets():
    saved = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location("a18_premise_ref", os.path.join(CODE, "ref_J3", "code", "scripts", "a18_premise.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.path[:] = saved                                              # no shadowing by the J3 copy (J3 lesson)
    return m.mask_targets


LM = dict(fovea_xy=[500.0, 500.0], od_xy=[800.0, 500.0], od_radius=60.0)  # d_OF = 300, DD = 120, ratio 2.5


def blob(cx, cy, r=3):
    yy, xx = np.mgrid[0:1024, 0:1024]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def test_controls():
    assert F.grade_of(np.zeros((1024, 1024), bool), LM)[:2] == (0, True)
    assert F.grade_of(blob(560, 500), LM)[:2] == (2, True)               # 0.5 DD from the fovea
    assert F.grade_of(blob(500 + 0.9 * 120, 500), LM)[:2] == (2, False)  # inside 1 DD but in the ambiguous band
    assert F.grade_of(blob(500 + 1.1 * 120, 500), LM)[:2] == (1, False)  # outside 1 DD, inside 1.25 DD
    assert F.grade_of(blob(500 + 2.0 * 120, 500), LM)[:2] == (1, True)
    tiny = np.zeros((1024, 1024), bool)
    tiny[500, 500:504] = True                                            # 4 px < MIN_AREA
    assert F.grade_of(tiny, LM)[0] == 0


def test_landmark_validity():
    assert F.landmark_valid(LM)
    assert not F.landmark_valid(dict(LM, od_radius=20.0))                 # ratio 7.5
    assert not F.landmark_valid({}) and not F.landmark_valid(dict(LM, fovea_xy=None))


def test_differential_against_the_j3_definition():
    ref = j3_mask_targets()
    rng = np.random.default_rng(3)
    for _ in range(60):
        ex = np.zeros((1024, 1024), bool)
        for _ in range(int(rng.integers(0, 4))):
            ex |= blob(*rng.uniform(250, 800, 2), r=int(rng.integers(1, 5)))
        g = F.grade_of(ex, LM)[0]
        t = ref(ex, np.zeros_like(ex), LM)
        assert (g >= 1) == t["ex_present"] and (g == 2) == t["ex_near"], (g, t)


def test_geometry_params_survive_the_json_round_trip():
    """A4: the laptop maps the lesion masks with the parameters computed on the server (scripts/geom_params.py); after the
    JSON round trip map_mask must give the identical mask, for the J1 crop rule and for the circle (similarity) fallback."""
    import json
    sys.path.insert(0, os.path.join(CODE, "src"))
    from zovnet.j1_geometry import map_mask, transform_params
    import geom_params as G
    rng = np.random.default_rng(0)
    img = np.zeros((900, 1100, 3), np.uint8)
    yy, xx = np.mgrid[0:900, 0:1100]
    img[(xx - 560) ** 2 + (yy - 450) ** 2 < 420 ** 2] = 120
    m = rng.random((900, 1100)) > 0.995
    for p in (transform_params(img), dict(kind="similarity", s=0.93, tx=12.5, ty=-7.25, orig_hw=(900, 1100), thresh="circle20")):
        q = json.loads(json.dumps({k: G.jsonable(v) for k, v in p.items()}))
        a = map_mask(m.astype(np.float32), p, order=1, area=True) >= 0.5
        b = map_mask(m.astype(np.float32), q, order=1, area=True) >= 0.5
        assert np.array_equal(a, b)
