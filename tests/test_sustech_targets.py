"""SUSTech-SYSU grades (scripts/sustech_targets.py): box distance, XML parsing, the grade rule against the FGADR mask rule
(differential: boxes rasterised into a mask and graded by fgadr_targets.grade_of), margin flags, landmark validity."""
import os
import sys

import numpy as np
import pytest

from conftest import CODE

SCR = os.environ.get("J3X_SCRIPTS", os.path.join(CODE, "scripts"))
sys.path.insert(0, SCR)
import fgadr_targets as FT  # noqa: E402
import sustech_targets as ST  # noqa: E402

assert os.path.normcase(os.path.dirname(os.path.abspath(ST.__file__))) == os.path.normcase(SCR)


def test_box_distance():
    assert ST.box_distance((5, 5), (0, 0, 10, 10)) == 0.0                       # inside
    assert ST.box_distance((15, 5), (0, 0, 10, 10)) == 5.0                      # right of the box
    assert abs(ST.box_distance((13, 14), (0, 0, 10, 10)) - 5.0) < 1e-12          # corner: 3-4-5
    assert ST.box_distance((-2, 5), (0, 0, 10, 10)) == 2.0


def test_grade_rule_against_the_fgadr_mask_rule():
    """Random large boxes, kept only when clearly inside or outside 1 DD (margin 6 px), are graded identically by the
    box rule and by FGADR's pixel-mask rule on their rasterisation."""
    rng = np.random.default_rng(0)
    H = W = 600
    fovea, dd = (300.0, 300.0), 120.0
    lm = dict(fovea_xy=list(fovea), od_radius=dd / 2)
    n = 0
    while n < 150:
        k = int(rng.integers(0, 4))
        he = []
        for _ in range(k):
            x0, y0 = rng.uniform(10, W - 40, 2)
            he.append((x0, y0, x0 + rng.uniform(12, 30), y0 + rng.uniform(12, 30)))
        if any(abs(ST.box_distance(fovea, b) - dd) < 6 for b in he):
            continue
        mask = np.zeros((H, W), bool)
        for b in he:
            mask[int(np.ceil(b[1])):int(np.floor(b[3])) + 1, int(np.ceil(b[0])):int(np.floor(b[2])) + 1] = True
        g_box = ST.grade_of(he, fovea, dd)[0]
        g_mask = FT.grade_of(mask, lm)[0]
        assert g_box == g_mask, (he, g_box, g_mask)
        n += 1


def test_margin_flags_and_centre_variant():
    f, dd = (0.0, 0.0), 100.0
    assert ST.grade_of([(70, 0, 75, 5)], f, dd)[:2] == (2, True)                # within 0.8 DD
    assert ST.grade_of([(90, 0, 95, 5)], f, dd)[:2] == (2, False)               # within 1 DD but not 0.8
    assert ST.grade_of([(110, 0, 115, 5)], f, dd)[:2] == (1, False)             # 1-1.25 DD band
    assert ST.grade_of([(130, 0, 135, 5)], f, dd)[:2] == (1, True)
    assert ST.grade_of([], f, dd)[:2] == (0, True)
    g, _, _, _, gc = ST.grade_of([(95, -50, 140, 50)], f, dd)                   # nearest point 0.95 DD, centre 1.175 DD
    assert (g, gc) == (2, 1)


def xml(path, objs, w=1000, h=800):
    body = "".join(f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"
                   for n, (a, b, c, d) in objs)
    open(path, "w").write(f"<annotation><size><width>{w}</width><height>{h}</height></size>{body}</annotation>")


def test_build_on_a_synthetic_folder(tmp_path):
    for d in ("originalImages", "odFoveaLabels", "exudatesLabels"):
        os.makedirs(tmp_path / d)
    for s in ("0001", "0002", "0003", "0004"):
        open(tmp_path / "originalImages" / f"{s}.jpg", "wb").write(b"x")
    # fovea (400, 400), OD box centred (650, 400) with diameter 100 -> d_OF / DD = 2.5 (valid)
    for s in ("0001", "0002", "0003"):
        xml(tmp_path / "odFoveaLabels" / f"{s}.xml", [("OD", (600, 350, 700, 450)), ("fovea", (400, 400, 401, 401))])
    xml(tmp_path / "odFoveaLabels" / "0004.xml", [("OD", (600, 350, 700, 450)), ("fovea", (690, 400, 691, 401))])   # ratio < 1.8
    xml(tmp_path / "exudatesLabels" / "0001.xml", [("ex", (420, 400, 430, 410)), ("se", (100, 100, 110, 110))])     # grade 2
    xml(tmp_path / "exudatesLabels" / "0002.xml", [("ex", (100, 100, 110, 110)), ("se", (405, 405, 410, 410))])     # grade 1: se ignored
    rows = {r["image_id"]: r for r in ST.build(str(tmp_path))}
    assert rows["SU_0001"]["grade"] == 2 and rows["SU_0002"]["grade"] == 1 and rows["SU_0003"]["grade"] == 0
    assert rows["SU_0003"]["exudate_xml"] == 0 and rows["SU_0001"]["lm_valid"] == 1 and rows["SU_0004"]["lm_valid"] == 0
    assert abs(float(rows["SU_0001"]["ratio"]) - 2.505) < 0.01
