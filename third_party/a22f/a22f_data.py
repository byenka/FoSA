"""A22 stage F data: the item table, the landmark-aware fundus dataset and the geometric augmentation of landmarks.

Images follow `zovnet.image_data.FundusImageDataset` (resize to 384, ImageNet normalisation, FOV mask; J1 flip and
rotation in training). New here: (1) in training every photograph is ONE dataset element and each access draws one of
its copies at random (original or one of the 3 shift copies: the fair shift augmentation, the same for every arm);
(2) the landmarks the ruler reads are transformed with the flip and the rotation, exactly as the pixels are, and turned
into the (144, 14) zone weights of the model; (3) the 30 frozen lesion-ruler features travel with the item.
"""

import csv
import math
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from a22f_model import N_LES, zone_weights

IMG = 1024
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
LES_COLS = [f"les_{k:02d}" for k in range(N_LES)]


def read_items(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["rep"], r["fold"], r["lm_ok"] = int(r["rep"]), int(r["fold"]), int(r["lm_ok"])
            r["lm"] = dict(fovea_xy=[float(r["fovea_x"]), float(r["fovea_y"])], od_xy=[float(r["od_x"]), float(r["od_y"])])
            r["les"] = np.array([float(r[c]) for c in LES_COLS], np.float32)
            rows.append(r)
    return rows


def read_labels(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image_id"]: int(r["dme"]) for r in csv.DictReader(f)}


def by_photo(rows):
    """{image_id: [rows]} with the original first, then the copies by rep."""
    out = {}
    for r in rows:
        out.setdefault(r["image_id"], []).append(r)
    for v in out.values():
        v.sort(key=lambda r: r["rep"])
    return out


def side(lm):
    return bool(lm["od_xy"][0] < lm["fovea_xy"][0])


def template_of(rows):
    """Per eye side the mean landmarks of the given (training) originals, {side: lm} (A22 fold template, a22_core.tmpl)."""
    acc = {False: [], True: []}
    for r in rows:
        if r["rep"] < 0:
            acc[side(r["lm"])].append(r["lm"])
    out = {}
    for s, lms in acc.items():
        if lms:
            out[s] = dict(fovea_xy=list(np.mean([l["fovea_xy"] for l in lms], 0)), od_xy=list(np.mean([l["od_xy"] for l in lms], 0)))
    if not out:
        raise ValueError("no original photograph to build a template from")
    for s in (False, True):                                # a side with no training original borrows the other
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


def ruler_lm(row, head, template):
    """The landmarks the arm reads for one item: own measured (z, zl) unless the reading failed; the template (f)."""
    if head == "f":
        return template[side(row["lm"])]
    if row["lm_ok"]:
        return row["lm"]
    return template[side(row["lm"])]


class A22FDataset(Dataset):
    def __init__(self, groups, labels, size, head, template, les_mu, les_sd, root, train=False, hflip=0.5, rot_deg=7.0):
        """groups: list of lists of item rows (one list per photograph in training, one item per list in evaluation)."""
        from torchvision import transforms
        self.groups, self.labels, self.size, self.head, self.template = groups, labels or {}, size, head, template
        self.les_mu, self.les_sd, self.root, self.train, self.hflip, self.rot = les_mu, les_sd, root, train, hflip, rot_deg
        self.img_tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        self.mask_tf = transforms.Compose([transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
                                           transforms.ToTensor()])

    def __len__(self):
        return len(self.groups)

    def labels_of_groups(self):
        return [int(self.labels.get(g[0]["image_id"], -1)) for g in self.groups]

    def __getitem__(self, i):
        import torchvision.transforms.functional as F
        from PIL import Image
        rows = self.groups[i]
        r = random.choice(rows) if self.train else rows[0]
        img = Image.open(os.path.join(self.root, r["image_rel"])).convert("RGB")
        mp = os.path.join(self.root, r["mask_rel"])
        mask = Image.open(mp).convert("L") if os.path.exists(mp) else None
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
        if self.head == "g":
            W = np.zeros((144, 14), np.float32)
        else:
            W = zone_weights(**{k: v for k, v in transform_lm(ruler_lm(r, self.head, self.template), flip, angle).items()})
        les = (r["les"] - self.les_mu) / self.les_sd
        return dict(x=x * m, y=int(self.labels.get(r["image_id"], -1)), W=torch.from_numpy(np.ascontiguousarray(W)),
                    les=torch.from_numpy(les.astype(np.float32)), item_id=r["item_id"], image_id=r["image_id"], rep=r["rep"])


def collate(batch):
    return dict(x=torch.stack([b["x"] for b in batch]), y=torch.tensor([b["y"] for b in batch]), W=torch.stack([b["W"] for b in batch]),
                les=torch.stack([b["les"] for b in batch]), item_id=[b["item_id"] for b in batch],
                image_id=[b["image_id"] for b in batch], rep=[b["rep"] for b in batch])
