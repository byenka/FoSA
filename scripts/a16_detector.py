import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [os.path.join(CODE, "third_party"), os.path.join(CODE, "src")]

CKPT = os.path.join(CODE, "data", "models", "j2", "fasterrcnn_best_map50.pt")
CKPT_SHA = "608ed345203b2d29364a8c4966e2d18f37bda23bebbcb1b01befbb114ed34b29"
VAL_IMG = os.path.join(CODE, "data", "external", "J2", "oiaddr", "valid")
VAL_XML = os.path.join(CODE, "data", "external", "J2_annot", "oiaddr", "valid")
LABEL_NAMES = ["MA", "HE", "Hard_EX", "Soft_EX"]
LABEL_TO_IDX = {n: i + 1 for i, n in enumerate(LABEL_NAMES)}
SENTINEL_TARGET, SENTINEL_TOL = 0.241, 0.005
EXPORT_DETS, EXPORT_SCORE = 300, 0.01
OUT = os.path.join(CODE, "outputs_a16")
SETS = dict(mfiddr_t=("data/v3/eyes_t.csv", 4), drtid_cv=("data/a13/drtid_cv_folds.csv", 2))
FEATURES = [f"cnt_{n}" for n in LABEL_NAMES] + [f"area_{n}" for n in LABEL_NAMES]


def fov_area(rgb):

    import numpy as np
    from scipy.ndimage import binary_fill_holes

    rgb = np.asarray(rgb, dtype=np.float32)
    g = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return int(binary_fill_holes(g > 20).sum())


def photo_features(labels, scores, boxes, area):


    import numpy as np

    labels, scores, boxes = np.asarray(labels), np.asarray(scores, dtype=np.float64), np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if area <= 0:
        raise ValueError("FOV area must be positive")
    a = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0) / area
    cnt = [scores[labels == c].sum() for c in range(1, 5)]
    ar = [(scores * a)[labels == c].sum() for c in range(1, 5)]
    return np.log1p(np.array(cnt + ar))


def original_paths(eye, set_name, n_fields):

    if set_name == "drtid_cv":
        return [eye[f"raw{v}"] for v in range(1, n_fields + 1)]
    out = []
    for v in range(1, n_fields + 1):
        stem = os.path.splitext(os.path.basename(eye[f"img{v}"]))[0]
        out.append(f"data/MFIDDR/train/{stem}.jpg")
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sentinel_pass(map50, target=SENTINEL_TARGET, tol=SENTINEL_TOL):
    return abs(map50 - target) <= tol + 1e-12


def val_samples(img_dir, xml_dir, parse, to_kg):


    imgs = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))}
    xmls = {os.path.splitext(f)[0] for f in os.listdir(xml_dir) if f.lower().endswith(".xml")}
    out, skipped = [], 0
    for stem in sorted(set(imgs) & xmls):
        parsed = parse(os.path.join(xml_dir, stem + ".xml"))
        if parsed is None:
            skipped += 1
            continue
        boxes, labels = [], []
        for obj in parsed.get("objects", []):
            lab = LABEL_TO_IDX.get(to_kg(obj.get("label_raw", "")))
            b = obj["bbox"]
            if lab is None or b[2] <= b[0] or b[3] <= b[1]:
                continue
            boxes.append(b)
            labels.append(lab)
        if not boxes:
            skipped += 1
            continue
        out.append(dict(stem=stem, img=os.path.join(img_dir, imgs[stem]), boxes=boxes, labels=labels))
    return out, skipped


def build_detector(ckpt_path=CKPT, detections_per_img=None, device="cpu"):

    import torch
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.rpn import AnchorGenerator

    if sha(ckpt_path) != CKPT_SHA:
        raise SystemExit("ABORT: the detector checkpoint does not hash to K1")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    c = ck["config"]
    if c["model_variant"] != "baseline" or c["num_classes"] != 5 or c["label_map"] != {i + 1: n for i, n in enumerate(LABEL_NAMES)}:
        raise SystemExit(f"ABORT: unexpected checkpoint configuration {c}")
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None,
                                    rpn_anchor_generator=AnchorGenerator(sizes=tuple(c["anchor_sizes"]),
                                                                         aspect_ratios=tuple(c["anchor_ratios"])),
                                    box_score_thresh=c["score_thresh"],
                                    box_detections_per_img=detections_per_img or c["detections_per_img"],
                                    rpn_pre_nms_top_n_test=c["rpn_pre_nms_top_n_test"],
                                    rpn_post_nms_top_n_test=c["rpn_post_nms_top_n_test"])
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, c["num_classes"])
    missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=True), None
    model.eval().to(device)
    return model, dict(epoch=ck["epoch"], val_mAP50=ck["val_mAP50"], config=c)


def sentinel(a):
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    from j2.ontology import map_raw_to_kg
    from j2.xml_parser import parse_xml_file

    samples, skipped = val_samples(VAL_IMG, VAL_XML, parse_xml_file, map_raw_to_kg)
    model, meta = build_detector(device=a.device)
    preds, targets = [], []
    with torch.no_grad():
        for s in range(0, len(samples), 2):
            batch = samples[s:s + 2]
            ims = [TF.to_tensor(Image.open(x["img"]).convert("RGB")).to(a.device) for x in batch]
            for p, x in zip(model(ims), batch):
                keep = p["scores"] >= 0.01
                preds.append(dict(boxes=p["boxes"][keep].cpu(), labels=p["labels"][keep].cpu(), scores=p["scores"][keep].cpu()))
                targets.append(dict(boxes=torch.as_tensor(x["boxes"], dtype=torch.float32), labels=torch.as_tensor(x["labels"])))
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", max_detection_thresholds=[1, 10, 300], class_metrics=True)
    metric.warn_on_many_detections = False
    metric.update(preds, targets)
    raw = metric.compute()
    map50 = float(raw["map_50"])
    import torchmetrics
    import torchvision

    out = dict(images=len(samples), skipped=skipped, map50=round(map50, 6), target=SENTINEL_TARGET, tol=SENTINEL_TOL,
               passed=sentinel_pass(map50), checkpoint_epoch=meta["epoch"], checkpoint_val_mAP50=meta["val_mAP50"],
               detections_per_image_mean=round(sum(len(p["scores"]) for p in preds) / len(preds), 2),
               versions=dict(torch=torch.__version__, torchvision=torchvision.__version__, torchmetrics=torchmetrics.__version__),
               device=a.device, script_sha256=sha(os.path.abspath(__file__)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    sys.exit(0 if out["passed"] else 1)


def sentinel_ok(path, script_sha):

    if not os.path.exists(path):
        return False
    s = json.load(open(path, encoding="utf-8"))
    return bool(s.get("passed")) and s.get("script_sha256") == script_sha


class _Photos:
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, k):
        import numpy as np
        import torchvision.transforms.functional as TF
        from PIL import Image

        rgb = np.array(Image.open(os.path.join(CODE, self.paths[k])).convert("RGB"))
        return TF.to_tensor(rgb), fov_area(rgb), rgb.shape[:2]


def export(a):
    import csv

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    eyes_csv, nf = SETS[a.set]
    base = os.path.join(OUT, "smoke") if a.limit else OUT
    npz, fcsv, ejs = (os.path.join(base, "detections", f"{a.set}.npz"), os.path.join(base, "features", f"{a.set}.csv"),
                      os.path.join(base, f"export_{a.set}.json"))
    if os.path.exists(npz) or os.path.exists(fcsv):
        raise SystemExit(f"ABORT: the export of {a.set} exists (it runs once)")
    me = sha(os.path.abspath(__file__))
    if not sentinel_ok(a.sentinel, me):
        raise SystemExit("ABORT: no passed sentinel of this script (run: a16_detector.py sentinel)")
    eyes = list(csv.DictReader(open(os.path.join(CODE, eyes_csv), encoding="utf-8")))
    rows = [(e["eye_id"], e["patient"], v, p) for e in eyes for v, p in enumerate(original_paths(e, a.set, nf), 1)]
    if a.limit:
        rows = rows[:a.limit]
    miss = [p for *_, p in rows if not os.path.exists(os.path.join(CODE, p))]
    if miss:
        raise SystemExit(f"ABORT: {len(miss)} original photographs missing, e.g. {miss[:3]}")
    model, meta = build_detector(detections_per_img=EXPORT_DETS, device=a.device)
    model.roi_heads.score_thresh = EXPORT_SCORE
    dl = DataLoader(_Photos([p for *_, p in rows]), batch_size=2, shuffle=False, num_workers=a.workers, collate_fn=list)
    d_img, d_lab, d_sco, d_box, areas, hw, feats = [], [], [], [], [], [], []
    k = 0
    with torch.no_grad():
        for batch in dl:
            preds = model([t.to(a.device) for t, _, _ in batch])
            for p, (_, area, shp) in zip(preds, batch):
                keep = p["scores"] >= EXPORT_SCORE
                lab, sco, box = (p["labels"][keep].cpu().numpy(), p["scores"][keep].cpu().numpy(), p["boxes"][keep].cpu().numpy())
                d_img.append(np.full(len(lab), k, np.int32))
                d_lab.append(lab.astype(np.int8))
                d_sco.append(sco.astype(np.float32))
                d_box.append(box.astype(np.float32))
                areas.append(area)
                hw.append(shp)
                feats.append(photo_features(lab, sco, box, area))
                k += 1
            if k % 1000 < 2:
                print(f"{a.set}: {k}/{len(rows)} photographs", flush=True)
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    os.makedirs(os.path.dirname(fcsv), exist_ok=True)
    np.savez_compressed(npz, image_ids=np.array([f"{e}|{v}" for e, _, v, _ in rows]), image_paths=np.array([p for *_, p in rows]),
                        det_image=np.concatenate(d_img), det_label=np.concatenate(d_lab), det_score=np.concatenate(d_sco),
                        det_box=np.concatenate(d_box).reshape(-1, 4), fov_area=np.array(areas, np.int64),
                        hw=np.array(hw, np.int32))
    with open(fcsv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["eye_id", "patient", "field", "image", "fov_area", "n_det"] + FEATURES)
        for (e, pt, v, p), area, di, ft in zip(rows, areas, d_img, feats):
            w.writerow([e, pt, v, p, area, len(di)] + [f"{x:.6f}" for x in ft])
    s = json.load(open(a.sentinel, encoding="utf-8"))
    info = dict(set=a.set, photographs=len(rows), eyes=len({e for e, *_ in rows}), detections=int(sum(len(x) for x in d_img)),
                detections_per_photo_mean=round(sum(len(x) for x in d_img) / max(len(rows), 1), 2), settings=dict(
                    max_per_photo=EXPORT_DETS, score=EXPORT_SCORE), sentinel_map50=s["map50"], script_sha256=me,
                npz_sha256=sha(npz), features_sha256=sha(fcsv), limit=a.limit, device=a.device)
    json.dump(info, open(ejs, "w", encoding="utf-8"), indent=1)
    print(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sentinel")
    s.add_argument("--device", default="cuda")
    s.add_argument("--out", default=os.path.join(OUT, "sentinel.json"))
    e = sub.add_parser("export")
    e.add_argument("--set", required=True, choices=sorted(SETS))
    e.add_argument("--device", default="cuda")
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--sentinel", default=os.path.join(OUT, "sentinel.json"))
    e.add_argument("--limit", type=int, default=0, help="smoke only: the first N photographs")
    a = ap.parse_args()
    if a.cmd == "sentinel":
        sentinel(a)
    else:
        export(a)


if __name__ == "__main__":
    main()
