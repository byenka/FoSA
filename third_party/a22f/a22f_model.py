"""A22 stage F model: timm Swin-B whose global pooling is replaced by ETDRS-zone pooling anchored on the item's landmarks.

An EDIT of an established architecture (the custom-code audit's rule): the backbone is `timm.create_model` unchanged;
only what sits on the (12 x 12 x 1024) feature map differs between the arms.

head "g"   global mean of the 144 cells -> linear                          (the unedited model; it may learn location itself)
head "z"   global mean + 14 zone means, zones anchored on the item's measured landmarks -> linear   (the ZOV ruler)
head "f"   as "z" with the zones at the training-fold template landmarks (mechanism control)
head "zl"  as "z" plus the 30 frozen lesion-ruler features (BatchNorm) concatenated before the linear layer (combined pipeline)

The zone weights W (144, 14) are computed outside the model (dataset), from the landmarks after the geometric
augmentation, with `zovnet.frame.zone_membership` on the cell centres of the 12 x 12 map mapped to the 1024 frame.
"""

import numpy as np
import torch
from torch import nn

TIMM_NAME = "swin_base_patch4_window12_384.ms_in22k_ft_in1k"
SIZE = 384
GRID = 12
IMG = 1024
N_ZONES = 14
N_LES = 30
N_CLASSES = 3
R_OD_DOF = 0.2                      # the population disc radius of A22 (a22_core.R_OD_DOF)
HEADS = ("g", "z", "f", "zl")


def cell_centres(grid=GRID, img=IMG):
    """(grid*grid, 2) pixel centres (x, y) in the 1024 frame, row-major like the flattened (H, W) feature map."""
    step = img / grid
    c = (np.arange(grid) + 0.5) * step
    xs, ys = np.meshgrid(c, c)
    return np.stack([xs.ravel(), ys.ravel()], 1)


CENTRES = cell_centres()


def zone_weights(fovea_xy, od_xy, centres=CENTRES, od_radius=R_OD_DOF):
    """(144, 14) soft zone membership of the cells for one item's landmarks (pixel coordinates of the 1024 frame)."""
    from zovnet.frame import Landmarks, frame_from_landmarks, zone_membership
    fr = frame_from_landmarks(Landmarks(tuple(float(v) for v in od_xy), od_radius, tuple(float(v) for v in fovea_xy)))
    return zone_membership(fr.apply(np.asarray(centres, float)), fr.apply(np.asarray(od_xy, float)), od_radius).astype(np.float32)


class SwinZone(nn.Module):
    def __init__(self, head, pretrained=True, timm_name=TIMM_NAME, n_les=N_LES, n_classes=N_CLASSES):
        super().__init__()
        import timm
        if head not in HEADS:
            raise ValueError(head)
        self.head_type = head
        self.backbone = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)
        feat = self.backbone.num_features
        if head == "g":
            self.fc = nn.Linear(feat, n_classes)
        else:
            extra = n_les if head == "zl" else 0
            self.les_norm = nn.BatchNorm1d(n_les) if head == "zl" else None
            self.fc = nn.Linear((1 + N_ZONES) * feat + extra, n_classes)

    def group_matcher(self, coarse=False):
        """The backbone's layer-decay groups, with the `backbone.` prefix; the head falls in the last layer (scale 1)."""
        m = self.backbone.group_matcher(coarse=coarse)

        def pre(p):
            return p.replace("^", "^backbone\\.", 1) if p.startswith("^") else "^backbone\\." + p

        out = {}
        for k, v in m.items():
            if isinstance(v, str):
                out[k] = pre(v)
            else:
                out[k] = [(pre(p), idx) for p, idx in v]
        return out

    def set_grad_checkpointing(self, enable=True):
        self.backbone.set_grad_checkpointing(enable)

    def pooled(self, x, W=None):
        f = self.backbone.forward_features(x)                 # (B, 12, 12, C)
        B = f.shape[0]
        tok = f.reshape(B, -1, f.shape[-1])                   # (B, 144, C), row-major cells
        g = tok.mean(1)
        if self.head_type == "g":
            return g
        Wt = W.to(tok.dtype)                                   # (B, 144, 14)
        z = torch.einsum("btz,btc->bzc", Wt, tok) / (Wt.sum(1)[:, :, None] + 1e-6)
        return torch.cat([g, z.reshape(B, -1)], 1)

    def forward(self, x, W=None, les=None):
        h = self.pooled(x, W)
        if self.head_type == "zl":
            h = torch.cat([h, self.les_norm(les.to(h.dtype))], 1)
        return self.fc(h)
