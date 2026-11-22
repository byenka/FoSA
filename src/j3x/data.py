"""J3X data layer: item table, labels, landmark choice (measured / fold template / permuted), geometric augmentation of
pixels AND landmarks, fair shift augmentation. Kontrak: §3, A3 (fallback), D-6, T-FB-1, T-FB-2.

An edit of J3 `a22f_data.py` (stage F, tested and run). Kept identical: `by_photo`, `side`, `template_of`,
`transform_point`, `transform_lm` (differential-tested against the J3 copy in third_party/a22f). Changed: no lesion
features; the model reads landmarks as (fovea, od) pixel tensors of the resized input instead of zone weights; a
landmark is also replaced by the template when it lies outside the 1024 frame or d_OF < 1e-6 (kontrak §3, A3);
normalisation follows the backbone's pretrained config; targets may be an int (DME) or a float vector (RFMiD).
"""
from __future__ import annotations

import csv
import math
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

IMG = 1024
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LM_SOURCES = ("measured", "template", "perm")


# ---------------------------------------------------------------- tables
def read_items(path: str) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["rep"], r["fold"], r["lm_ok"] = int(r["rep"]), int(r["fold"]), int(r["lm_ok"])
            r["lm"] = dict(fovea_xy=[float(r["fovea_x"]), float(r["fovea_y"])], od_xy=[float(r["od_x"]), float(r["od_y"])])
            rows.append(r)
    return rows


def read_labels_dme(path: str) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image_id"]: int(r["dme"]) for r in csv.DictReader(f)}


def by_photo(rows):
    """{image_id: [rows]} with the original first, then the copies by rep (J3 a22f_data.by_photo)."""
    out = {}
    for r in rows:
        out.setdefault(r["image_id"], []).append(r)
    for v in out.values():
        v.sort(key=lambda r: r["rep"])
    return out


# ---------------------------------------------------------------- landmarks (J3 a22f_data, unchanged)
def side(lm):
    return bool(lm["od_xy"][0] < lm["fovea_xy"][0])


def template_of(rows):
    """Per eye side the mean landmarks of the given (training) originals, {side: lm} (A22 fold template)."""
    acc = {False: [], True: []}
    for r in rows:
        if r["rep"] < 0 and r.get("lm_ok", 1):       # failed readings (placeholders) never enter the template (2026-11-15)
            acc[side(r["lm"])].append(r["lm"])
    out = {}
    for s, lms in acc.items():
        if lms:
            out[s] = dict(fovea_xy=list(np.mean([l["fovea_xy"] for l in lms], 0)), od_xy=list(np.mean([l["od_xy"] for l in lms], 0)))
    if not out:
        raise ValueError("no original photograph to build a template from")
    for s in (False, True):
        if s not in out:
            out[s] = out[not s]
    return out


def transform_point(xy, flip, angle_deg, img=IMG):
    """A pixel point (x, y) after torchvision's hflip and rotate(angle) (counter-clockwise on screen, about the centre)."""
    x, y = float(xy[0]), float(xy[1])
    if flip:
        x = (img - 1) - x
    if angle_deg:
        cx = cy = img / 2.0
        t = math.radians(angle_deg)
        u, v = (x + 0.5) - cx, (y + 0.5) - cy
        x = cx + u * math.cos(t) + v * math.sin(t) - 0.5
        y = cy - u * math.sin(t) + v * math.cos(t) - 0.5
    return [x, y]


def transform_lm(lm, flip, angle_deg, img=IMG):
    return dict(fovea_xy=transform_point(lm["fovea_xy"], flip, angle_deg, img), od_xy=transform_point(lm["od_xy"], flip, angle_deg, img))


# ---------------------------------------------------------------- landmark choice (kontrak §3, A3, §4 -tmpl / -perm)
def landmark_usable(lm, img=IMG) -> bool:
    """Inside the frame and d_OF >= 1e-6 (kontrak §3 / A3)."""
    pts = (lm["fovea_xy"], lm["od_xy"])
    inside = all(0.0 <= p[0] < img and 0.0 <= p[1] < img for p in pts)
    d = math.hypot(lm["od_xy"][0] - lm["fovea_xy"][0], lm["od_xy"][1] - lm["fovea_xy"][1])
    return inside and d >= 1e-6


def permutation_index(rows, seed: int) -> dict:
    """FoSA-perm: every photograph borrows the landmarks of another photograph of the same set (derangement within
    the given rows, fixed seed). -> {image_id: donor image_id}."""
    ids = sorted({r["image_id"] for r in rows})
    if len(ids) < 2:
        return {i: i for i in ids}
    rng = np.random.default_rng(seed)
    perm = list(ids)
    while True:
        rng.shuffle(perm)
        if all(a != b for a, b in zip(ids, perm)):
            return dict(zip(ids, perm))


def choose_lm(row, source: str, template: dict, items_index: dict | None = None, donor: dict | None = None):
    """Kontrak §3 (T-FB-1). The landmarks the model reads for one item, in the 1024 frame."""
    if source not in LM_SOURCES:
        raise ValueError(source)
    if source == "template":
        return template[side(row["lm"])]
    if source == "perm":
        d = donor[row["image_id"]]
        src = items_index.get((d, row["rep"])) or items_index[(d, -1)]
        lm, ok = src["lm"], src["lm_ok"]
    else:
        lm, ok = row["lm"], row["lm_ok"]
    if ok and landmark_usable(lm):
        return lm
    return template[side(row["lm"])]


# ---------------------------------------------------------------- dataset
class FundusLandmarkDataset(Dataset):
    """groups: list of item lists (training: one list per photograph, each access draws one copy = fair shift
    augmentation; evaluation: one item per list). targets: {image_id: int or np.ndarray}."""

    def __init__(self, groups, targets, size, template, root, train=False, hflip=0.5, rot_deg=7.0,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD, lm_source="measured", items_index=None, donor=None, n_targets=None,
                 teacher=None):
        from torchvision import transforms
        self.groups, self.targets, self.size, self.template, self.root = groups, targets or {}, size, template, root
        self.train, self.hflip, self.rot = train, hflip, rot_deg
        self.lm_source, self.items_index, self.donor = lm_source, items_index, donor
        self.n_targets = n_targets
        self.teacher = teacher            # kontrak v0.7 (FoSA-D): {item_id: (points, scores)} or None
        self.img_tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(mean, std)])
        self.mask_tf = transforms.Compose([transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
                                           transforms.ToTensor()])

    def __len__(self):
        return len(self.groups)

    def target_of(self, image_id):
        if self.n_targets is None:
            return int(self.targets.get(image_id, -1))
        t = self.targets.get(image_id)
        return np.full(self.n_targets, -1.0, np.float32) if t is None else np.asarray(t, np.float32)

    def labels_of_groups(self):
        return [self.target_of(g[0]["image_id"]) for g in self.groups]

    def __getitem__(self, i):
        import torchvision.transforms.functional as F
        from PIL import Image
        rows = self.groups[i]
        r = random.choice(rows) if self.train else rows[0]
        img = Image.open(os.path.join(self.root, r["image_rel"])).convert("RGB")
        mp = os.path.join(self.root, r["mask_rel"]) if r.get("mask_rel") else ""
        mask = Image.open(mp).convert("L") if mp and os.path.exists(mp) else None
        if img.size != (IMG, IMG):
            raise ValueError(f"{r['image_rel']}: expected {IMG}x{IMG} (J1 processor output), got {img.size}")
        flip, angle = False, 0.0
        if self.train:
            flip = random.random() < self.hflip
            angle = random.uniform(-self.rot, self.rot) if self.rot > 0 else 0.0
            if flip:
                img = F.hflip(img)
                mask = F.hflip(mask) if mask is not None else None
            if angle:
                img = F.rotate(img, angle, interpolation=F.InterpolationMode.BILINEAR, fill=0)
                mask = F.rotate(mask, angle, interpolation=F.InterpolationMode.NEAREST, fill=0) if mask is not None else None
        x = self.img_tf(img)
        m = (self.mask_tf(mask) > 0.5).float() if mask is not None else torch.ones(1, self.size, self.size)
        lm0 = choose_lm(r, self.lm_source, self.template, self.items_index, self.donor)
        lm = transform_lm(lm0, flip, angle)
        k = self.size / IMG
        fov = torch.tensor(lm["fovea_xy"], dtype=torch.float64) * k
        od = torch.tensor(lm["od_xy"], dtype=torch.float64) * k
        y = self.target_of(r["image_id"])
        out = dict(x=x * m, y=y, fovea=fov, od=od, item_id=r["item_id"], image_id=r["image_id"], rep=r["rep"])
        if self.teacher is not None:       # distances only: invariant to the flip / rotation applied above (teacher.py)
            from .teacher import radial_profile
            if r["item_id"] not in self.teacher:
                raise KeyError(f"no teacher points for item {r['item_id']}")
            pts, sc = self.teacher[r["item_id"]]
            out["aux"] = torch.from_numpy(radial_profile(pts, sc, lm0["fovea_xy"], lm0["od_xy"]))
        return out


def collate(batch):
    y0 = batch[0]["y"]
    y = torch.tensor([b["y"] for b in batch]) if isinstance(y0, int) else torch.from_numpy(np.stack([b["y"] for b in batch]))
    out = dict(x=torch.stack([b["x"] for b in batch]), y=y, fovea=torch.stack([b["fovea"] for b in batch]),
               od=torch.stack([b["od"] for b in batch]), item_id=[b["item_id"] for b in batch],
               image_id=[b["image_id"] for b in batch], rep=[b["rep"] for b in batch])
    if "aux" in batch[0]:
        out["aux"] = torch.stack([b["aux"] for b in batch])
    return out
