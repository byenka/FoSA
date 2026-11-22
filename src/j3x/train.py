"""J3X training and prediction, one cell per call. Kontrak: §7, §8 F1, A10, T-IO-1, T-IO-2, D-7.

An edit of J3 `a22f_train.py` (stage F, run 2026-11-13). Kept: the training element is the PHOTOGRAPH and each access
draws one of its copies (fair shift augmentation); sqrt-inverse-frequency sampler; label smoothing; J1 flip and
rotation applied to pixels and landmarks; the last epoch predicts (no checkpoint selection); null runs permute labels
within source strata with fold 0 held out; DONE provenance. Changed, as the contract requires:
- the scheduler is timm's CosineLRScheduler, which applies each group's `lr_scale` (J3 lesson: torch LambdaLR ignored
  it, so layer decay never applied); `optimizer_report` records the effective lr per group (test D-7);
- bf16 autocast on GPUs that support it, no GradScaler;
- scores are written at full precision (repr), never rounded (J3 lesson: rounding broke audit tolerances);
- every model (FoSA configs and SOTA comparators) runs through the same loop, recipe and budget (F1).

Modes (task dme): cv --fold K | inner --fold K --inner J | null --rep R | final --seed S | smoke
Modes (task rfmid): rfval (train on RFMiD train, predict val) | final (train on train+val, predict test) | smoke
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time

import numpy as np

from .fosa import CONFIGS, ROOT

ITEMS = os.path.join(ROOT, "data", "dme", "j3x_items.csv")
ITEMS_EXT = os.path.join(ROOT, "data", "external", "j3x_items_external.csv")
LABELS = os.path.join(ROOT, "data", "dme", "dme_labels_pool.csv")
DR_LABELS = os.path.join(ROOT, "data", "dme", "dr_labels_pool.csv")
RFMID_LABELS = os.path.join(ROOT, "data", "external", "RFMiD", "labels", "all_classes")
RECIPE = os.path.join(ROOT, "configs", "j3x.yaml")
S0 = os.path.join(ROOT, "configs", "s0.json")
TEACHER = os.path.join(ROOT, "outputs_r0", "teacher_pool.npz")          # kontrak v0.7 (FoSA-D), scripts/teacher_points.py
NULL_FOLD = 0
SOTA_IDS = ("S1", "S2", "S3", "S4-g", "S4-z", "C1", "S5", "S6")    # S5 FLAIR, S6 EfficientNet-B0: contract v0.6 (A4)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_recipe(path=RECIPE):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def model_tag(model: str, backbone: str) -> str:
    return f"{model}_{backbone}" if model in CONFIGS else model


# ------------------------------------------------------------------ model factory
def build(model: str, backbone: str, n_out: int, pretrained: bool, s0: float, size: int | None = None):
    """-> (module, input size, mean, std)."""
    from .data import IMAGENET_MEAN, IMAGENET_STD
    if model in CONFIGS:
        from .fosa import FoSA
        m = FoSA(model, backbone, n_out=n_out, s0=s0, pretrained=pretrained, size=size)
        cfg = m.vit.pretrained_cfg
        return m, m.size, tuple(cfg.get("mean", IMAGENET_MEAN)), tuple(cfg.get("std", IMAGENET_STD))
    from .sota import SIZES, build_sota
    m = build_sota(model, n_out, pretrained)
    cfg = getattr(getattr(m, "net", None), "pretrained_cfg", None) or {}
    if model.startswith("S4") or model == "C1":
        cfg = {}
    return m, SIZES[model], tuple(cfg.get("mean", IMAGENET_MEAN)), tuple(cfg.get("std", IMAGENET_STD))


# ------------------------------------------------------------------ optimizer (kontrak §7, D-7)
def make_optimizer(model, rec, steps_per_epoch: int):
    from timm.optim import create_optimizer_v2
    from timm.scheduler import CosineLRScheduler
    opt = create_optimizer_v2(model, opt="adamw", lr=rec["lr"], weight_decay=rec["weight_decay"], layer_decay=rec["layer_decay"])
    total = max(1, rec["epochs"] * steps_per_epoch)
    warm = min(rec["warmup_epochs"] * steps_per_epoch, max(total - 1, 0))
    sched = CosineLRScheduler(opt, t_initial=total, lr_min=rec.get("lr_min", 1e-7), warmup_t=warm,
                              warmup_lr_init=rec.get("warmup_lr_init", 1e-7), warmup_prefix=True, t_in_epochs=False)
    return opt, sched


def optimizer_report(opt) -> dict:
    """Effective lr per parameter group after the scheduler has written it (test D-7)."""
    rows = [dict(n=sum(p.numel() for p in g["params"]), lr=g["lr"], lr_scale=g.get("lr_scale", 1.0), wd=g["weight_decay"])
            for g in opt.param_groups]
    return dict(groups=len(rows), distinct_lr=len({round(r["lr"], 15) for r in rows}),
                distinct_scale=len({r["lr_scale"] for r in rows}), table=rows)


# ------------------------------------------------------------------ data selection
def permute_labels(labels, photos, rep):
    """The null world: labels shuffled within source strata (seed 1000 + rep). J3 a22f_train.permute_labels."""
    rng = np.random.default_rng(1000 + rep)
    out = dict(labels)
    for src in sorted({p["source"] for p in photos}):
        ids = [p["image_id"] for p in photos if p["source"] == src and p["image_id"] in labels]
        vals = [labels[i] for i in ids]
        for i, v in zip(ids, rng.permutation(vals)):
            out[i] = v
    return out


def split_dme(mode, rows, fold, inner=None, smoke=False):
    """-> (training photographs [original rows], evaluation item rows)."""
    pool = [r for r in rows if r["rep"] < 0 and r["role"].startswith("fold")]
    if mode == "final":
        train = pool
        held = [r for r in rows if r["role"] in ("external_test", "external_messidor2")]
    else:
        k = NULL_FOLD if mode == "null" else fold
        train = [r for r in pool if r["fold"] != k]
        if mode == "inner":
            if inner is None or inner == k:
                raise SystemExit("ABORT: inner mode needs --inner J != --fold K")
            held_ids = {r["image_id"] for r in train if r["fold"] == inner}
            train = [r for r in train if r["fold"] != inner]
        else:
            held_ids = {r["image_id"] for r in pool if r["fold"] == k}
        held = [r for r in rows if r["image_id"] in held_ids]
    if smoke:
        train = train[:: max(1, len(train) // 8)][:8]
        keep = {t["image_id"] for t in train[:2]}
        held = [r for r in held if r["image_id"] in keep] or [r for r in rows if r["image_id"] in keep]
    return train, held


def training_template(groups_tr):
    """Kontrak §3 / T-FB-2: the fold template from the ORIGINALS of the training photographs only."""
    from .data import template_of
    return template_of([r for g in groups_tr for r in g])


# ------------------------------------------------------------------ RFMiD labels (task rfmid)
RFMID_FILES = {"train": "aRFMiD_Training_Labels.csv", "val": "b. RFMiD_Validation_Labels.csv", "test": "c. RFMiD_Testing_Labels.csv"}
RFMID_PREFIX = {"train": "RFMiD_tr_", "val": "RFMiD_va_", "test": "RFMiD_te_"}


def read_labels_rfmid(folder, splits, conditions) -> dict:
    """{image_id: float vector over `conditions`}; image ids as prepare_external.py writes them (RFMiD_tr_<ID>)."""
    out = {}
    for s in splits:
        p = os.path.join(folder, RFMID_FILES[s])
        if not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                miss = [c for c in conditions if c not in r]
                if miss:
                    raise SystemExit(f"ABORT: conditions not in {p}: {miss}")
                out[f"{RFMID_PREFIX[s]}{int(float(r['ID']))}"] = np.array([float(r[c]) for c in conditions], np.float32)
    return out


# ------------------------------------------------------------------ prediction
def task_logits(model, out):
    return model.dme_logits(out) if hasattr(model, "dme_logits") else out


def predict(model, loader, device, task, amp_dtype):
    import torch
    model.eval()
    rows = []
    with torch.no_grad():
        for b in loader:
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(b["x"].to(device, non_blocking=True), b["fovea"].to(device), b["od"].to(device))
            logits = task_logits(model, out).float()
            p = (torch.softmax(logits, -1) if task == "dme" else torch.sigmoid(logits)).cpu().numpy().astype(np.float64)
            y = b["y"].cpu().numpy()
            for k in range(len(b["item_id"])):
                yk = int(y[k]) if task == "dme" else [float(v) for v in y[k]]
                rows.append((b["item_id"][k], b["image_id"][k], int(b["rep"][k]), "orig" if b["rep"][k] < 0 else "shift", yk,
                             p[k].tolist()))
    return rows


def write_pred(path, preds, task, conditions=None):
    """Full precision (repr); kontrak T-IO-1."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        if task == "dme":
            w.writerow(["item_id", "image_id", "rep", "cond", "y", "p0", "p1", "p2"])
            for r in preds:
                w.writerow(list(r[:5]) + [repr(float(v)) for v in r[5]])
        else:
            w.writerow(["item_id", "image_id", "rep", "cond"] + [f"y_{c}" for c in conditions] + [f"p_{c}" for c in conditions])
            for r in preds:
                w.writerow(list(r[:4]) + [repr(float(v)) for v in r[4]] + [repr(float(v)) for v in r[5]])


# ------------------------------------------------------------------ one cell
def run(a):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    from . import data as D
    cfg = load_recipe(a.config)
    rec = dict(cfg["recipe"])
    smoke = a.mode == "smoke"
    if a.lr is not None:
        rec["lr"] = a.lr
    if smoke:
        rec.update(epochs=1, num_workers=0, batch_size=2, warmup_epochs=0)
    task = a.task
    is_fosa = a.model in CONFIGS
    if not is_fosa and a.model not in SOTA_IDS:
        raise SystemExit(f"ABORT: model {a.model} is neither a contract configuration nor a comparator")
    if task == "rfmid" and a.model in ("C1", "S4-g", "S4-z"):
        raise SystemExit("ABORT: C1 and S4 are DME models (kontrak §8)")
    tag = {"cv": f"fold{a.fold}", "inner": f"fold{a.fold}_inner{a.inner}", "final": f"seed{a.seed}", "null": f"rep{a.rep}",
           "rfval": f"seed{a.seed}", "smoke": "smoke"}[a.mode]
    lrtag = f"lr{rec['lr']:g}"
    out = os.path.join(a.out_root, a.mode, task, model_tag(a.model, a.backbone), lrtag, tag)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "DONE")) and not smoke:
        raise SystemExit(f"ABORT: {out}/DONE exists (one training per cell; nothing is overwritten)")
    from zovnet.runlog import start_log
    start_log("train_j3x", os.path.join(out, "console.log"))
    seed = a.seed if a.mode != "null" else 2026
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device == "cuda" and rec.get("precision", "bf16") == "bf16" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    s0 = float(json.load(open(a.s0, encoding="utf-8"))["s0"])

    # ---- items and targets
    rows = D.read_items(a.items)
    if os.path.exists(a.items_ext):
        rows += D.read_items(a.items_ext)
    conditions = None
    if task == "dme":
        synthetic = smoke and (a.synthetic_labels or not os.path.exists(a.labels))
        if synthetic:                    # smoke only: label-free server session A has no label file (run_server.md §0)
            rng = np.random.default_rng(0)
            labels = {r["image_id"]: int(rng.integers(0, 3)) for r in rows if r["rep"] < 0 and r["role"].startswith("fold")}
        else:
            labels = D.read_labels_dme(a.labels)
        train_photos, held = split_dme("cv" if smoke else a.mode, rows, a.fold, a.inner, smoke)
        if a.mode == "null":
            pool = [r for r in rows if r["rep"] < 0 and r["role"].startswith("fold")]
            labels = permute_labels(labels, pool, a.rep)
            with open(os.path.join(out, "labels_perm.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["image_id", "dme"])
                w.writerows((p["image_id"], labels[p["image_id"]]) for p in sorted(pool, key=lambda r: r["image_id"]))
        missing = [p["image_id"] for p in train_photos if p["image_id"] not in labels]
        if missing:
            raise SystemExit(f"ABORT: {len(missing)} training photographs without a pool label: {missing[:3]}")
        targets = dict(labels)
        n_out, n_targets = 3, None
        if a.model == "C1":                                    # CANet: joint DR (referable) + DME
            dr = {}
            if synthetic:
                rng = np.random.default_rng(1)
                dr = {k: int(rng.integers(0, 2)) for k in labels}
            else:
                with open(a.dr_labels, newline="", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        dr[r["image_id"]] = int(r["dr_ref"])
            targets = {k: np.array([v, dr.get(k, -1)], np.float32) for k, v in labels.items()}
            n_targets = 2
    else:
        conditions = list(cfg["rfmid"]["conditions"])
        if not conditions:
            if not smoke:
                raise SystemExit("ABORT: configs/j3x.yaml rfmid.conditions is empty ([ADDENDUM], from the dataset paper)")
            conditions = ["DR", "ARMD", "ODC"]                 # smoke only, synthetic labels
        rf = [r for r in rows if r["set"] == "rfmid"]
        sp = lambda r: r["image_id"].split("_")[1]           # noqa: E731  tr / va / te
        if a.mode in ("rfval", "smoke"):
            train_photos = [r for r in rf if sp(r) == "tr" and r["rep"] < 0]
            held = [r for r in rf if sp(r) == "va"]
        elif a.mode == "final":
            train_photos = [r for r in rf if sp(r) in ("tr", "va") and r["rep"] < 0]
            held = [r for r in rf if sp(r) == "te"]
        else:
            raise SystemExit(f"ABORT: mode {a.mode} is not defined for task rfmid")
        splits = ("train", "val") if a.mode != "smoke" else ()
        targets = read_labels_rfmid(a.rfmid_labels, splits, conditions)
        if smoke:
            train_photos = train_photos[:8]
            held = held[:4] or train_photos[:2]
            rng = np.random.default_rng(0)
            targets = {r["image_id"]: rng.integers(0, 2, len(conditions)).astype(np.float32) for r in train_photos}
        missing = [p["image_id"] for p in train_photos if p["image_id"] not in targets]
        if missing:
            raise SystemExit(f"ABORT: {len(missing)} RFMiD training images without labels: {missing[:3]}")
        n_out, n_targets = len(conditions), len(conditions)

    photos = D.by_photo(rows)
    have = lambda r: os.path.exists(os.path.join(ROOT, r["image_rel"]))  # noqa: E731
    absent = [r["item_id"] for g in photos.values() for r in g if not have(r)]
    if absent:
        if not smoke:
            raise SystemExit(f"ABORT: {len(absent)} item images missing on this machine: {absent[:3]}")
        photos = {k: [r for r in v if have(r)] for k, v in photos.items()}
        held = [r for r in held if have(r)]
    groups_tr = [photos[p["image_id"]] for p in train_photos if photos.get(p["image_id"])]
    tr_items = [r for g in groups_tr for r in g]
    template = training_template(groups_tr)
    items_index = {(r["image_id"], r["rep"]): r for r in rows}
    lm_source = CONFIGS[a.model].get("landmarks", "measured") if is_fosa else "measured"
    donor = D.permutation_index(train_photos + [r for r in held if r["rep"] < 0], seed=2026) if lm_source == "perm" else None
    # evaluation targets: only those present (external sets have none on the server; y = -1, kontrak T-IO-2)
    eval_targets = {r["image_id"]: targets[r["image_id"]] for r in held if r["image_id"] in targets}
    if task == "dme" and n_targets:                            # CANet: evaluation y is the DME grade only
        eval_targets = {k: int(v[0]) for k, v in eval_targets.items()}

    model, size, mean, std = build(a.model, a.backbone, n_out, not a.no_pretrained, s0)
    model = model.to(device)
    distill = bool(getattr(model, "distill", False))
    teacher, teacher_rec = None, None
    if distill:                                                # kontrak v0.7: the teacher is a training target only
        from .teacher import LAMBDA, load_points
        if task != "dme":
            raise SystemExit("ABORT: FoSA-D is a DME model")
        teacher = load_points(a.teacher)
        miss = [r["item_id"] for r in tr_items if r["item_id"] not in teacher]
        if miss:
            raise SystemExit(f"ABORT: {len(miss)} training items without teacher points: {miss[:3]}")
        teacher_rec = dict(lambda_=LAMBDA, teacher_sha256=sha(a.teacher), n_items=len(teacher))
    if rec.get("grad_checkpointing", False) and not smoke:
        model.set_grad_checkpointing(True)
    kw = dict(size=size, template=template, root=ROOT, mean=mean, std=std, lm_source=lm_source, items_index=items_index,
              donor=donor)
    ds_tr = D.FundusLandmarkDataset(groups_tr, targets, train=True, hflip=rec["hflip"], rot_deg=rec["rotation_deg"],
                                    n_targets=n_targets, teacher=teacher, **kw)
    ds_ev = D.FundusLandmarkDataset([[r] for r in held], eval_targets, n_targets=None if task == "dme" else n_targets, **kw)
    nw = rec["num_workers"]
    sampler = None
    if task == "dme":
        y = np.asarray([int(t[0]) if isinstance(t, np.ndarray) else int(t) for t in ds_tr.labels_of_groups()], int)
        freq = np.bincount(y, minlength=3).astype(float)
        wts = 1.0 / np.sqrt(np.maximum(freq[y], 1.0))
        sampler = WeightedRandomSampler(torch.as_tensor(wts, dtype=torch.double), num_samples=len(ds_tr), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
    mk = lambda ds, smp, shuffle: DataLoader(ds, batch_size=rec["batch_size"], sampler=smp, shuffle=shuffle, num_workers=nw,  # noqa: E731
                                             collate_fn=D.collate, pin_memory=device == "cuda", persistent_workers=nw > 0)
    tl = mk(ds_tr, sampler, sampler is None)
    el = mk(ds_ev, None, False)
    opt, sched = make_optimizer(model, rec, len(tl))
    sched.step_update(0)
    opt_rep = optimizer_report(opt)
    ce = torch.nn.CrossEntropyLoss(label_smoothing=rec["label_smoothing"], ignore_index=-1)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    print(f"mode={a.mode} task={task} model={model_tag(a.model, a.backbone)} tag={tag} device={device} amp={amp_dtype} "
          f"seed={seed} size={size} s0={s0:.6f} lm_source={lm_source} train_photos={len(groups_tr)} train_items={len(tr_items)} "
          f"eval_items={len(held)} lr_groups={opt_rep['groups']} distinct_lr={opt_rep['distinct_lr']} recipe={rec}", flush=True)
    history, t0, step = [], time.time(), 0
    for ep in range(rec["epochs"]):
        model.train()
        losses, parts = [], []
        for b in tl:
            yb = b["y"].to(device)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                if distill:                                    # kontrak v0.7: CE(DME) + LAMBDA * mean_k BCE(teacher)
                    o, aux = model.forward_with_aux(b["x"].to(device, non_blocking=True), b["fovea"].to(device), b["od"].to(device))
                    l_ce = ce(o, yb.long())
                    l_aux = bce(aux.float(), b["aux"].to(device).float()).mean()
                    loss = l_ce + LAMBDA * l_aux
                    parts.append((float(l_ce.detach()), float(l_aux.detach())))
                else:
                    o = model(b["x"].to(device, non_blocking=True), b["fovea"].to(device), b["od"].to(device))
                if distill:
                    pass                                       # loss set above
                elif a.model == "C1":
                    loss = model.loss(o, yb[:, 0].long(), yb[:, 1].long(), ce)
                elif task == "dme":
                    loss = ce(o, yb.long())
                else:
                    m = (yb >= 0).float()
                    loss = (bce(o.float(), yb.clamp_min(0)) * m).sum() / m.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            sched.step_update(step)
            losses.append(float(loss.detach()))
            if not np.isfinite(losses[-1]):
                raise SystemExit(f"ABORT: non-finite loss at epoch {ep} step {step}")
        history.append(dict(epoch=ep, train_loss=float(np.mean(losses))))
        if parts:                                              # FoSA-D: the A5 collapse rule reads ce_loss (addendum A5 §3)
            history[-1].update(ce_loss=float(np.mean([p[0] for p in parts])), aux_loss=float(np.mean([p[1] for p in parts])))
        eta = (time.time() - t0) / (ep + 1) * (rec["epochs"] - ep - 1)
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] epoch {ep + 1:3d}/{rec['epochs']} loss {np.mean(losses):.4f} "
              f"ETA {int(eta // 60)}m{int(eta % 60):02d}s", flush=True)
    preds = predict(model, el, device, task, amp_dtype)
    write_pred(os.path.join(out, "pred.csv"), preds, task, conditions)
    if a.mode == "final" and a.save_final:
        torch.save(dict(model=model.state_dict(), model_name=a.model, backbone=a.backbone, seed=seed, recipe=rec),
                   os.path.join(out, "last.pt"))
    import timm
    done = dict(mode=a.mode, task=task, model=a.model, backbone=a.backbone if is_fosa else None, tag=tag, seed=seed,
                fold=a.fold, inner=a.inner, rep=a.rep if a.mode == "null" else None, recipe=rec, s0=s0, size=size,
                lm_source=lm_source, selection="last epoch (no checkpoint selection)", n_train_photos=len(groups_tr),
                n_train_items=len(tr_items), n_eval_items=len(held), history=history, seconds=round(time.time() - t0, 1),
                optimizer=dict(groups=opt_rep["groups"], distinct_lr=opt_rep["distinct_lr"], distinct_scale=opt_rep["distinct_scale"]),
                load_report=getattr(model, "load_report", None) or getattr(getattr(model, "net", None), "load_report", None),
                items_sha256=sha(a.items), labels_sha256=sha(a.labels) if task == "dme" and os.path.exists(a.labels) else None,
                pred_sha256=sha(os.path.join(out, "pred.csv")), template={str(k): v for k, v in template.items()},
                conditions=conditions, device=device, torch=torch.__version__, timm=timm.__version__,
                distill=teacher_rec,
                python=platform.python_version(), synthetic_labels=bool(smoke and (a.synthetic_labels or task == "rfmid" or not os.path.exists(a.labels))),
                started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)))
    with open(os.path.join(out, "DONE"), "w", encoding="utf-8") as f:
        json.dump(done, f, indent=1)
    print(json.dumps({k: done[k] for k in ("mode", "task", "model", "tag", "n_train_photos", "n_eval_items", "seconds")}), flush=True)
    return out


def parser():
    ap = argparse.ArgumentParser(description="J3X training (one cell)")
    ap.add_argument("mode", choices=("cv", "inner", "final", "null", "rfval", "smoke"))
    ap.add_argument("--model", required=True, help="a contract configuration (M0 ... FoSA-perm) or S1 S2 S3 S4-g S4-z C1")
    ap.add_argument("--backbone", default="dinov3", choices=("dinov3", "eva02"))
    ap.add_argument("--task", default="dme", choices=("dme", "rfmid"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--inner", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--items", default=ITEMS)
    ap.add_argument("--items-ext", default=ITEMS_EXT)
    ap.add_argument("--labels", default=LABELS)
    ap.add_argument("--dr-labels", default=DR_LABELS)
    ap.add_argument("--rfmid-labels", default=RFMID_LABELS)
    ap.add_argument("--config", default=RECIPE)
    ap.add_argument("--s0", default=S0)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--save-final", action="store_true")
    ap.add_argument("--teacher", default=TEACHER, help="FoSA-D only: teacher points (scripts/teacher_points.py)")
    ap.add_argument("--synthetic-labels", action="store_true", help="smoke only")
    ap.add_argument("--no-pretrained", action="store_true", help="tests only: random weights")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.mode == "smoke" and a.out_root == os.path.join(ROOT, "outputs"):
        a.out_root = os.path.join(ROOT, "outputs_smoke")
    return run(a)
