import csv
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def pick_columns(header):
    cols = {_norm(h): h for h in header if h is not None}
    img = next((cols[k] for k in cols if 'image' in k), None)
    dme = next((cols[k] for k in cols if 'macular' in k), None)
    if img is None or dme is None:
        raise SystemExit(f'ABORT: label table without an image or a macular-edema column: {list(header)[:6]}')
    return (img, dme)

def read_csv_rows(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def read_xls_rows(path):
    import xlrd
    sh = xlrd.open_workbook(path).sheet_by_index(0)
    header = [str(sh.cell_value(0, c)) for c in range(sh.ncols)]
    return [{header[c]: sh.cell_value(r, c) for c in range(sh.ncols)} for r in range(1, sh.nrows)]

def dme_value(v):
    s = str(v).strip()
    if s in ('', 'nan'):
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return int(x) if x in (0.0, 1.0, 2.0) else -1

def labels_from_tables(idrid_train, idrid_test, messidor_tables):
    out = {}

    def take(rows, make_id):
        if not rows:
            return
        img, dme = pick_columns(rows[0].keys())
        for r in rows:
            name = str(r[img]).strip()
            if not name:
                continue
            v = dme_value(r[dme])
            if v is None:
                continue
            out[make_id(name)] = v
    take(idrid_train, lambda n: f'DME_IDRiDtr_{n.split('_')[-1].zfill(3)}')
    take(idrid_test, lambda n: f'DME_IDRiDte_{n.split('_')[-1].zfill(3)}')
    for rows in messidor_tables:
        take(rows, lambda n: 'DME_M1_' + os.path.splitext(os.path.basename(n))[0])
    return out


def main():
    raw = ROOT / "data" / "dme_raw"
    tr = read_csv_rows(raw / "idrid" / "aIDRiD_Disease Grading_Training_Labels.csv")
    tables = [read_xls_rows(p) for p in sorted((raw / "messidor").glob("*.xls"))]
    labels = labels_from_tables(tr, [], tables)
    with (ROOT / "data" / "dme" / "dme_partition_v1.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["role"].startswith("fold")]
    missing = [r["image_id"] for r in rows if labels.get(r["image_id"]) not in (0, 1, 2)]
    if missing:
        raise SystemExit(f"Missing or invalid DME labels: {missing[:5]} ({len(missing)} total)")
    groups = {}
    for r in rows:
        groups.setdefault(r["group_id"], set()).add(labels[r["image_id"]])
    if any(len(v) != 1 for v in groups.values()):
        raise SystemExit("Conflicting DME labels within a duplicate group")
    out = ROOT / "data" / "dme" / "dme_labels_pool.csv"
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "dme"])
        w.writerows((r["image_id"], labels[r["image_id"]]) for r in sorted(rows, key=lambda x: x["image_id"]))
    print(json.dumps(dict(rows=len(rows), output=str(out.relative_to(ROOT)))))


if __name__ == "__main__":
    main()

