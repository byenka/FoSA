"""Fundus image dataset for the image models (Tables 2-3), with the transform of J1 (src/data/data_processing.py):
resize to S x S (bilinear) -> tensor -> ImageNet normalisation -> multiply by the FOV mask (_mask.png, nearest).
Training adds J1's geometric augmentation: horizontal flip p=0.5 and rotation +-7 degrees (image and mask together).
"""

from __future__ import annotations

import csv
import os
import random

import torch
from torch.utils.data import Dataset

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def image_rows(index_csv: str, split: str, root: str, j1proc=None) -> list[dict]:
    """Rows (image_id, image_path, mask_path, grade, group_id) of one split from data/j1_images.csv.
    MFIDDR splits (mfiddr_test, and mfiddr2_test of prereg v2): image models must see the J1-PROCESSED copy
    (prepare_mfiddr.py --source j1proc), the same preprocessing as their training images; the graph models use the
    original files. j1proc = {split: csv} (a plain path means {"mfiddr_test": path}, as before)."""
    if isinstance(j1proc, str) or j1proc is None:
        j1proc = {"mfiddr_test": j1proc}
    with open(index_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    if split in ("mfiddr_test", "mfiddr2_test"):
        mfiddr_csv = j1proc.get(split)
        if not mfiddr_csv or not os.path.exists(mfiddr_csv):
            return []
        with open(mfiddr_csv, newline="", encoding="utf-8") as f:
            proc = {os.path.splitext(os.path.basename(r["image_path"]))[0]: r for r in csv.DictReader(f)}
        rows = [dict(r, image_path=proc[r["image_id"]]["image_path"], mask_path=proc[r["image_id"]]["mask_path"])
                for r in rows if r["image_id"] in proc]
    for r in rows:
        for k in ("image_path", "mask_path"):
            if not os.path.isabs(r[k]):
                r[k] = os.path.join(root, r[k])
    return rows


class FundusImageDataset(Dataset):
    def __init__(self, rows: list[dict], size: int, train: bool = False, hflip: float = 0.5, rot_deg: float = 7.0):
        from torchvision import transforms

        self.rows, self.size, self.train, self.hflip, self.rot = rows, size, train, hflip, rot_deg
        self.img_tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                          transforms.Normalize(MEAN, STD)])
        self.mask_tf = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor()])

    def __len__(self):
        return len(self.rows)

    def labels(self):
        return [int(r["grade"]) for r in self.rows]

    def __getitem__(self, i):
        import torchvision.transforms.functional as F
        from PIL import Image

        r = self.rows[i]
        img = Image.open(r["image_path"]).convert("RGB")
        mask = Image.open(r["mask_path"]).convert("L") if os.path.exists(r["mask_path"]) else None
        if self.train:
            if random.random() < self.hflip:
                img = F.hflip(img)
                mask = F.hflip(mask) if mask is not None else None
            if self.rot > 0:
                a = random.uniform(-self.rot, self.rot)
                img = F.rotate(img, a, interpolation=F.InterpolationMode.BILINEAR, fill=0)
                mask = F.rotate(mask, a, interpolation=F.InterpolationMode.NEAREST, fill=0) if mask is not None else None
        x = self.img_tf(img)
        m = (self.mask_tf(mask) > 0.5).float() if mask is not None else torch.ones(1, self.size, self.size)
        return dict(x=x * m, y=int(r["grade"]), image_id=r["image_id"])


def collate_images(batch):
    return dict(x=torch.stack([b["x"] for b in batch]), y=torch.tensor([b["y"] for b in batch]),
                image_id=[b["image_id"] for b in batch])
