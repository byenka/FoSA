import argparse
import csv
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))


def lr_dir(lr: float) -> str:
    return f"lr{lr:g}"


def inner_auc(pred_csv: str, labels: dict) -> float:
    from j3x.metrics import auc
    y, s = [], []
    with open(pred_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["rep"]) >= 0:
                continue
            p = [float(r["p0"]), float(r["p1"]), float(r["p2"])]
            t = sum(p)
            y.append(int(labels[r["image_id"]] >= 1))
            s.append((p[1] + p[2]) / t)
    return auc(y, s)


def select(outputs: str, labels: dict, plan: dict, grid: list, inner_tag: str) -> dict:
    chosen, prov = {}, {}
    for fam, (model, bb) in plan["lr_families"].items():
        tag = f"{model}_{bb}" if model in ("M0",) else model
        aucs = {}
        for lr in grid:
            p = os.path.join(outputs, "inner", "dme", tag, lr_dir(lr), inner_tag, "pred.csv")
            if not os.path.exists(p):
                raise SystemExit(f"ABORT: inner cell missing: {p}")
            aucs[lr] = inner_auc(p, labels)
        best = max(aucs.values())
        chosen[fam] = min(lr for lr, a in aucs.items() if abs(a - best) < 1e-12)
        prov[fam] = {lr_dir(k): v for k, v in aucs.items()}
    out = {}
    for key, fam in plan["family_of"].items():
        if key in ("dinov3", "eva02"):
            for cfg in set(plan["cv"]["dinov3"]) | set(plan["cv"]["eva02"]):
                out[f"{cfg}_{key}"] = chosen[fam]
        else:
            out[key] = chosen[fam]
    return dict(lr=out, families=chosen, inner_auc_tpres=prov, rule="addendum J3X-A1 §3: max inner AUC T-pres, tie -> smaller lr")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--labels", default=os.path.join(ROOT, "data", "dme", "dme_labels_pool.csv"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    plan = yaml.safe_load(open(os.path.join(ROOT, "configs", "run_plan.yaml"), encoding="utf-8"))
    grid = yaml.safe_load(open(os.path.join(ROOT, "configs", "j3x.yaml"), encoding="utf-8"))["recipe"]["lr_grid"]
    with open(a.labels, newline="", encoding="utf-8") as f:
        labels = {r["image_id"]: int(r["dme"]) for r in csv.DictReader(f)}
    inner_tag = f"fold{plan['inner']['train_folds_exclude'][0]}_inner{plan['inner']['fold']}"
    res = select(a.outputs, labels, plan, grid, inner_tag)
    out = a.out or os.path.join(ROOT, plan["lr_selected"])
    if os.path.exists(out) and a.out is None:
        raise SystemExit(f"ABORT: {out} exists (selection runs once)")
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(res["lr"], f, sort_keys=True)
    with open(out.replace(".yaml", "_provenance.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["families"]))


if __name__ == "__main__":
    sys.exit(main())
