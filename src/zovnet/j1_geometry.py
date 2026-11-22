"""Reproduce the GEOMETRIC part of J1's preprocessing (retina_processor_FIXED.py, resize_and_crop):
threshold gray > THRESH -> bounding box of the largest component -> +MARGIN -> +SAFETY_PADDING ->
centred square canvas -> resize to TARGET_SIZE.

Use: map original-resolution annotations (lesion masks of FGADR / DDR / IDRiD, IDRiD optic-disc/fovea
coordinates) into the 1024 x 1024 J1 image space, where the J3 graphs live. The photometric part of J1
(tone mapping) does not move pixels and is irrelevant here.

Validate on a few images before use:  validate(original_rgb, j1_mask) -> IoU (expect > 0.97).
J1 used OpenCV contours; this uses connected components, which gives the same box for a normal fundus.
"""

from __future__ import annotations

import numpy as np

TARGET_SIZE, THRESH, MARGIN, SAFETY_PADDING = 1024, 5, 5, 10


def transform_params(original_rgb: np.ndarray, thresh: float = THRESH) -> dict:
    """thresh=THRESH reproduces J1. A higher thresh is a fallback for copies of a dataset whose background is not as
    dark as the copy J1 processed (IDRiD localization: faint glare > 5 joins the FOV and widens the box)."""
    from skimage.measure import label, regionprops

    rgb = np.asarray(original_rgb)[..., :3].astype(np.float64)
    gray = np.round(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    mask = gray > thresh
    H, W = mask.shape
    lab = label(mask, connectivity=2)
    if lab.max() > 0:
        r = max(regionprops(lab), key=lambda p: p.area)
        y, x, y2, x2 = r.bbox                                   # y2, x2 exclusive
        x0, y0 = max(0, x - MARGIN), max(0, y - MARGIN)
        x1, y1 = min(W, x2 + MARGIN), min(H, y2 + MARGIN)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    hp, wp = (y1 - y0) + 2 * SAFETY_PADDING, (x1 - x0) + 2 * SAFETY_PADDING
    S = max(hp, wp)
    return dict(x0=x0, y0=y0, x1=x1, y1=y1, pad=SAFETY_PADDING, S=S, oy=(S - hp) // 2, ox=(S - wp) // 2,
                scale=TARGET_SIZE / S, orig_hw=(H, W), thresh=thresh)


def _fov_circle(mask: np.ndarray):
    """RANSAC circle (cx, cy, r) through the FOV boundary of the largest component. Points on flat cuts (image border
    or the first/last FOV rows) are dropped; RANSAC ignores the small notch some cameras leave on the rim."""
    from skimage.measure import CircleModel, find_contours, label, ransac

    lab = label(mask, connectivity=2)
    comp = lab == np.bincount(lab.ravel()[lab.ravel() > 0]).argmax()
    c = max(find_contours(np.pad(comp, 1).astype(np.float32), 0.5), key=len)[:, ::-1] - 1      # (x, y)
    ys = np.nonzero(comp.any(axis=1))[0]
    H, W = mask.shape
    keep = (c[:, 1] > ys.min() + 3) & (c[:, 1] < ys.max() - 3) & (c[:, 0] > 2) & (c[:, 0] < W - 3)
    pts = c[keep][:: max(1, keep.sum() // 4000)]
    model, _ = ransac(pts, CircleModel, min_samples=3, residual_threshold=1.5, max_trials=500, rng=0)
    return model.params


def circle_params(original_rgb: np.ndarray, j1_mask: np.ndarray, thresh: float = 20) -> dict:
    """Fallback when the copy of a dataset differs from the copy J1 processed, so J1's crop cannot be re-derived from
    it: register the FOV circle of the original onto the FOV circle of J1's stored mask (scale + shift, no rotation;
    J1 never rotated). Use only after an identity check against the J1 image."""
    rgb = np.asarray(original_rgb)[..., :3].astype(np.float64)
    gray = np.round(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    ox, oy, ro = _fov_circle(gray > thresh)
    jm = np.asarray(j1_mask)
    jx, jy, rj = _fov_circle((jm[..., 0] if jm.ndim == 3 else jm) > 0)
    s = rj / ro
    return dict(kind="similarity", s=s, tx=jx - s * ox, ty=jy - s * oy, orig_hw=gray.shape, thresh=f"circle{thresh:g}")


def map_points(xy, p: dict) -> np.ndarray:
    """Original pixel coordinates (x, y) -> J1 1024 space (pixel-centre convention of an area resize)."""
    xy = np.asarray(xy, dtype=np.float64)
    if p.get("kind") == "similarity":
        return np.stack([xy[..., 0] * p["s"] + p["tx"], xy[..., 1] * p["s"] + p["ty"]], axis=-1)
    x = xy[..., 0] - p["x0"] + p["pad"] + p["ox"]
    y = xy[..., 1] - p["y0"] + p["pad"] + p["oy"]
    return np.stack([(x + 0.5) * p["scale"] - 0.5, (y + 0.5) * p["scale"] - 0.5], axis=-1)


def map_mask(mask: np.ndarray, p: dict, order: int = 0, area: bool = False) -> np.ndarray:
    """Original-resolution mask -> J1 1024 space (nearest neighbour by default, keeps label values).
    area=True: anti-aliased, for float masks whose mapped values should be area fractions (small lesions)."""
    from skimage.transform import resize

    if p.get("kind") == "similarity":
        from scipy.ndimage import gaussian_filter
        from skimage.transform import SimilarityTransform, warp

        m = np.asarray(mask)
        src = m.astype(np.float64)
        if area and p["s"] < 1:
            sig = (1 / p["s"] - 1) / 2
            src = gaussian_filter(src, (sig, sig) + (0,) * (m.ndim - 2))
        inv = SimilarityTransform(scale=1 / p["s"], translation=(-p["tx"] / p["s"], -p["ty"] / p["s"]))
        out = warp(src, inv, output_shape=(TARGET_SIZE, TARGET_SIZE), order=order, preserve_range=True)
        return out.astype(m.dtype) if m.dtype != bool else out > 0.5
    m = np.asarray(mask)[p["y0"]:p["y1"], p["x0"]:p["x1"]]
    canvas = np.zeros((p["S"], p["S"]) + m.shape[2:], dtype=m.dtype)
    yy, xx = p["pad"] + p["oy"], p["pad"] + p["ox"]
    canvas[yy:yy + m.shape[0], xx:xx + m.shape[1]] = m
    return resize(canvas, (TARGET_SIZE, TARGET_SIZE) + m.shape[2:], order=order, preserve_range=True,
                  anti_aliasing=area).astype(m.dtype)


def validate(original_rgb: np.ndarray, j1_mask: np.ndarray) -> float:
    """IoU between the FOV mask mapped by this module and J1's stored _mask.png."""
    rgb = np.asarray(original_rgb)[..., :3].astype(np.float64)
    gray = np.round(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    mapped = map_mask((gray > THRESH).astype(np.uint8), transform_params(original_rgb)) > 0
    ref = np.asarray(j1_mask) > 127
    return float((mapped & ref).sum() / max((mapped | ref).sum(), 1))
