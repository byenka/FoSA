import csv
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
BASE = os.path.join(ROOT, "data", "external", "SusTech")
RATIO_LO, RATIO_HI = 1.8, 3.6
NEAR, FAR = 0.8, 1.25


def boxes(path, name):
    if not os.path.exists(path):
        return []
    out = []
    for o in ET.parse(path).getroot().findall("object"):
        if o.findtext("name") == name:
            b = o.find("bndbox")
            out.append(tuple(float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")))
    return out


def geometry(path):

    od, fv = boxes(path, "OD"), boxes(path, "fovea")
    if len(od) != 1 or len(fv) != 1:
        return None
    (a, b, c, d), (e, f, g, h) = od[0], fv[0]
    return ((e + g) / 2.0, (f + h) / 2.0), ((a + c) / 2.0, (b + d) / 2.0), ((c - a) + (d - b)) / 2.0


def box_distance(p, box):

    x, y = p
    xmin, ymin, xmax, ymax = box
    dx = max(xmin - x, 0.0, x - xmax)
    dy = max(ymin - y, 0.0, y - ymax)
    return float(np.hypot(dx, dy))


def grade_of(he, fovea, dd):

    if not he:
        return 0, True, 0, float("nan"), 0
    d = np.array([box_distance(fovea, b) for b in he]) / dd
    dc = np.array([float(np.hypot((b[0] + b[2]) / 2 - fovea[0], (b[1] + b[3]) / 2 - fovea[1])) for b in he]) / dd
    g = 2 if (d <= 1.0).any() else 1
    unamb = bool((d <= NEAR).any()) if g == 2 else bool(not (d <= FAR).any())
    return g, unamb, len(he), float(d.min()), 2 if (dc <= 1.0).any() else 1


def build(base=BASE):
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(base, "originalImages")) if f.lower().endswith(".jpg"))
    rows = []
    for stem in ids:
        geo = geometry(os.path.join(base, "odFoveaLabels", stem + ".xml"))
        he = boxes(os.path.join(base, "exudatesLabels", stem + ".xml"), "ex")
        has_xml = os.path.exists(os.path.join(base, "exudatesLabels", stem + ".xml"))
        if geo is None:
            rows.append(dict(image_id=f"SU_{stem}", lm_valid=0, ratio="", dd="", grade="", unambiguous="", n_he=len(he),
                             d_min_dd="", grade_center="", exudate_xml=int(has_xml)))
            continue
        fovea, odc, dd = geo
        ratio = float(np.hypot(odc[0] - fovea[0], odc[1] - fovea[1])) / dd
        g, un, n, dmin, gc = grade_of(he, fovea, dd)
        rows.append(dict(image_id=f"SU_{stem}", lm_valid=int(RATIO_LO <= ratio <= RATIO_HI), ratio=f"{ratio:.6f}", dd=f"{dd:.3f}",
                         grade=g, unambiguous=int(un), n_he=n, d_min_dd="" if np.isnan(dmin) else f"{dmin:.6f}", grade_center=gc,
                         exudate_xml=int(has_xml)))
    return rows


def main():
    out = os.path.join(BASE, "sustech_targets.csv")
    if os.path.exists(out):
        raise SystemExit(f"ABORT: {out} exists")
    rows = build()
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    v = [r for r in rows if r["lm_valid"] == 1]
    summ = dict(images=len(rows), geometry_missing=sum(r["ratio"] == "" for r in rows), lm_valid=len(v),
                grade={g: sum(r["grade"] == g for r in v) for g in (0, 1, 2)}, t_loc_n=sum(r["grade"] in (1, 2) for r in v),
                t_loc_positives=sum(r["grade"] == 2 for r in v), ambiguous=sum(r["unambiguous"] == 0 for r in v),
                exudate_xml_without_he=sum(r["exudate_xml"] == 1 and r["n_he"] == 0 for r in rows))
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
