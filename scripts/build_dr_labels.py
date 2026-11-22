from __future__ import annotations

import csv
import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAW = os.path.join(ROOT, "data", "dme_raw")


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_xls_rows(path):
    import xlrd
    sh = xlrd.open_workbook(path).sheet_by_index(0)
    header = [str(sh.cell_value(0, c)) for c in range(sh.ncols)]
    return [{header[c]: sh.cell_value(r, c) for c in range(sh.ncols)} for r in range(1, sh.nrows)]


def pick(header):
    cols = {str(h).strip().lower().replace("_", " "): h for h in header}
    img = next((cols[k] for k in cols if "image" in k), None)
    dr = next((cols[k] for k in cols if "retinopathy" in k), None)
    if img is None or dr is None:
        raise SystemExit(f"ABORT: no image or retinopathy column: {list(header)[:6]}")
    return img, dr


def grade(v):
    s = str(v).strip()
    try:
        x = float(s)
    except ValueError:
        return None
    return int(x) if x == int(x) and 0 <= x <= 4 else None


def labels_from_tables(idrid_train, messidor_tables, errata):
    out = {}

    def take(rows, make_id, fix=None):
        if not rows:
            return
        img, dr = pick(rows[0].keys())
        for r in rows:
            name = str(r[img]).strip()
            g = grade(r[dr])
            if name and g is not None:
                stem = os.path.splitext(os.path.basename(name))[0]
                out[make_id(name)] = fix.get(stem, g) if fix else g

    corr = {c["image"]: int(c["new"]) for c in errata.get("dr_grade_corrections", [])}
    take(idrid_train, lambda n: f"DME_IDRiDtr_{n.split('_')[-1].zfill(3)}")
    for rows in messidor_tables:
        take(rows, lambda n: "DME_M1_" + os.path.splitext(os.path.basename(n))[0], corr)
    for pair in errata.get("dr_conflict_pairs", []):
        for stem in pair:
            if f"DME_M1_{stem}" in out:
                out[f"DME_M1_{stem}"] = -1
    return out


def main():
    errata = json.load(open(os.path.join(RAW, "messidor_errata_adcis.json"), encoding="utf-8"))
    tr = read_csv_rows(os.path.join(RAW, "idrid", "aIDRiD_Disease Grading_Training_Labels.csv"))
    ms = [read_xls_rows(os.path.join(RAW, "messidor", f)) for f in sorted(os.listdir(os.path.join(RAW, "messidor")))
          if f.lower().endswith(".xls")]
    lab = labels_from_tables(tr, ms, errata)
    pool = set()
    with open(os.path.join(ROOT, "data", "dme", "dme_labels_pool.csv"), newline="", encoding="utf-8") as f:
        pool = {r["image_id"] for r in csv.DictReader(f)}
    missing = sorted(pool - set(lab))
    if missing:
        raise SystemExit(f"ABORT: {len(missing)} pool photographs without a DR grade: {missing[:3]}")
    out = os.path.join(ROOT, "data", "dme", "dr_labels_pool.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "dr_grade", "dr_ref"])
        for i in sorted(pool):
            g = lab[i]
            w.writerow([i, g, -1 if g < 0 else int(g >= 2)])
    print(json.dumps(dict(rows=len(pool), out=os.path.relpath(out, ROOT).replace("\\", "/"))))


if __name__ == "__main__":
    sys.exit(main())
