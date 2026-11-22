"""FoSA-D teacher (kontrak v0.7, addendum J3X-A5): the R0 detector chain as a TRAINING TARGET of the radial head, never as
an input. For one item, the J2 Hard_EX detections (centres moved with the item's copy matrix exactly as R0,
scripts/r0_j2.item_points) give a label-free radial lesion profile in the item's own retinal frame:

    t_k = max_j  s_j * exp(-(r_j - mu_k)^2 / (2 sigma^2)),   r_j = |p_j - fovea| / d_OF,   mu_k = k * delta

with the radial centres of head H-r (heads.RADIAL_K / RADIAL_DELTA / RADIAL_SIGMA), t = 0 without detections. The profile
depends only on distances, so the flip and rotation augmentations (which move the image and the landmarks together) leave
it unchanged. The model predicts it from the radially pooled patch tokens (Head.forward_aux) with one Linear(D, 1); the
loss is CE(DME) + LAMBDA * mean_k BCE(aux_k, t_k). At prediction the model reads the image only.
"""
from __future__ import annotations

import numpy as np

from .heads import RADIAL_DELTA, RADIAL_K, RADIAL_SIGMA

LAMBDA = 1.0          # fixed before any A5 number (addendum J3X-A5 §3); not tuned


def radial_profile(points, scores, fovea, od, k: int = RADIAL_K, delta: float = RADIAL_DELTA,
                   sigma: float = RADIAL_SIGMA) -> np.ndarray:
    """points (n, 2) and fovea / od (2,) in the SAME pixel frame; scores (n,) in [0, 1] -> (k,) float32 in [0, 1]."""
    out = np.zeros(k, np.float32)
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) == 0:
        return out
    f, o = np.asarray(fovea, np.float64), np.asarray(od, np.float64)
    d = float(np.hypot(*(o - f)))
    if d < 1e-6:
        raise ValueError("teacher profile: d_OF < 1e-6 (the data layer must use the template)")
    r = np.hypot(p[:, 0] - f[0], p[:, 1] - f[1]) / d
    mu = np.arange(k) * delta
    w = np.exp(-((r[:, None] - mu[None, :]) ** 2) / (2.0 * sigma ** 2))
    s = np.clip(np.asarray(scores, np.float64).reshape(-1), 0.0, 1.0)
    return (s[:, None] * w).max(0).astype(np.float32)


def load_points(path) -> dict:
    """outputs_r0/teacher_pool.npz -> {item_id: (points (n, 2), scores (n,))} (scripts/teacher_points.py)."""
    with np.load(path, allow_pickle=False) as z:          # each key read ONCE (NpzFile re-reads an array on every access)
        ids, off, pts, sc = [str(x) for x in z["item_ids"]], z["offsets"], z["points"], z["scores"]
    return {iid: (pts[off[k]:off[k + 1]], sc[off[k]:off[k + 1]]) for k, iid in enumerate(ids)}
