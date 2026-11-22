"""Readers for the frozen provider outputs (vessels, artery/vein, optic disc, fovea).

The builder consumes a GENERIC per-image folder, so any provider can be plugged in:

    <provider_root>/<image_id>/
        vessel_prob.npy | vessel_prob.png          (H, W) in [0, 1]          required
                                                    (PNG uint8 = prob x 255 is ~10x smaller than npy; prefer it
                                                     for ~55k images: one 1024^2 map ~0.3 MB vs 2 MB)
        vessel_prob_m0.(npy|png), ...               ensemble members           optional (variants)
        av_prob.npy | av_prob.png                   (H, W, 2) artery, vein     optional (PNG: R = artery, G = vein)
        vessel_std.npy                              (H, W) ensemble std        optional
        fov_mask.png                                (H, W) bool                optional
        landmarks.json   {"od_xy": [x, y], "od_radius": r, "fovea_xy": [x, y]}  required (pixels)
        provider.json    {"provider": ..., ...}                                 optional (provenance, QC)

Everything is in the pixel frame of the INPUT image (J1 1024 image, original MFIDDR / FIVES image), so FOV masks,
annotations (IDRiD landmarks, FGADR lesions) and --px-scale stay valid.

convert_vascx_output() turns a VascX run (retinalysis-vascx 2.1, `vascx run-models`) into this layout. VascX
formats, checked on 5 real images (2026-10-22):
  vessels/<id>.png      uint8 {0, 1}, 1024 x 1024, VascX frame (BINARY, no probability)
  artery_vein/<id>.png  uint8 {0 bg, 1 artery, 2 vein, 3 crossing}, VascX frame
  disc/<id>.png         uint8 {0, 1}, VascX frame
  fovea.csv             columns: (index = id), x_fovea, y_fovea   -- VascX frame
  bounds.csv            id, success, bounds = "{'hw': (h, w), 'center': (cx, cy), 'radius': r, 'lines': {...}}"
                        -- INPUT frame (np.float64(...) inside the string)
  quality.csv           (index = id), q1, q2, q3
VascX frame (rtnls_fundusprep CFIBounds.crop + get_affine_transform, no rotation / flip):
  x_v = s (x - cx) + W/2,  y_v = s (y - cy) + H/2,  s = W / (2 r),  (W, H) = VascX output size
Because the vessel map is binary, the graph variants are the two INDEPENDENT VascX models: m0 = vessel model,
m1 = artery/vein model (any vessel class). Their disagreement is the provider uncertainty.
"""

from __future__ import annotations

import ast
import csv
import glob
import json
import os
import re
import shutil

import numpy as np

from .frame import Landmarks


def _read_map(path):
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    from skimage.io import imread

    img = imread(path).astype(np.float32)
    if img.ndim == 3:
        img = img[..., 0]
    return img / 255.0 if img.max() > 1.0 else img


def load_generic(folder: str) -> dict:
    """Read one generic provider folder -> dict(variants=[prob,...], av, std, fov, landmarks)."""
    def opt(name):
        p = os.path.join(folder, name)
        return p if os.path.exists(p) else None

    members = sorted(glob.glob(os.path.join(folder, "vessel_prob_m*.npy")) +
                     glob.glob(os.path.join(folder, "vessel_prob_m*.png")))
    main = opt("vessel_prob.npy") or opt("vessel_prob.png")
    if not members and main is None:
        raise FileNotFoundError(f"{folder}: no vessel_prob.(npy|png) and no vessel_prob_m*.npy")
    variants = [_read_map(p) for p in members] if members else [_read_map(main)]
    with open(os.path.join(folder, "landmarks.json"), encoding="utf-8") as f:
        lm = json.load(f)
    landmarks = Landmarks(tuple(map(float, lm["od_xy"])), float(lm["od_radius"]), tuple(map(float, lm["fovea_xy"])))
    std = np.load(opt("vessel_std.npy")) if opt("vessel_std.npy") else (np.std(variants, 0) if len(variants) > 1 else None)
    av = None
    if opt("av_prob.npy"):
        av = np.load(opt("av_prob.npy")).astype(np.float32)
    elif opt("av_prob.png"):
        from skimage.io import imread

        av = imread(opt("av_prob.png"))[..., :2].astype(np.float32) / 255.0
    fov = _read_map(opt("fov_mask.png")) > 0.5 if opt("fov_mask.png") else None
    provider = "unknown"
    if opt("provider.json"):
        with open(opt("provider.json"), encoding="utf-8") as f:
            provider = json.load(f).get("provider", "unknown")
    return dict(variants=variants, av=av, std=std, fov=fov, landmarks=landmarks, provider=provider)


# ----------------------------------------------------------------------------------------------- VascX
def parse_vascx_bounds(text: str) -> dict:
    """bounds.csv cell -> dict(h, w, cx, cy, r, lines). The cell is a Python dict repr with np.float64(...)."""
    d = ast.literal_eval(re.sub(r"np\.float\d*\(([^()]*)\)", r"\1", text))
    (h, w), (cx, cy) = d["hw"], d["center"]
    return dict(h=int(h), w=int(w), cx=float(cx), cy=float(cy), r=float(d["radius"]), lines=d.get("lines", {}))


def vascx_scale(b: dict, out_w: int) -> float:
    return out_w / (2.0 * b["r"])


def vascx_to_input(xy, b: dict, out_hw) -> np.ndarray:
    """Points (x, y) in the VascX frame -> input image frame."""
    s, (H, W) = vascx_scale(b, out_hw[1]), out_hw
    xy = np.asarray(xy, dtype=np.float64)
    return np.stack([(xy[..., 0] - W / 2) / s + b["cx"], (xy[..., 1] - H / 2) / s + b["cy"]], axis=-1)


def warp_vascx_to_input(img: np.ndarray, b: dict, order: int = 1) -> np.ndarray:
    """VascX-frame map -> input frame (H_in, W_in). Float in, float out (order=1 keeps soft edges when the
    input is larger than the VascX frame, e.g. MFIDDR / FIVES)."""
    from skimage.transform import AffineTransform, warp

    s = vascx_scale(b, img.shape[1])
    H, W = img.shape[:2]
    inv = AffineTransform(scale=s, translation=(W / 2 - s * b["cx"], H / 2 - s * b["cy"]))   # input -> VascX
    return warp(img.astype(np.float32), inv, output_shape=(b["h"], b["w"]) + img.shape[2:], order=order,
                preserve_range=True, cval=0.0).astype(np.float32)


def warp_input_to_vascx(img: np.ndarray, b: dict, out_hw) -> np.ndarray:
    from skimage.transform import AffineTransform, warp

    s, (H, W) = vascx_scale(b, out_hw[1]), out_hw
    inv = AffineTransform(scale=1 / s, translation=(b["cx"] - W / (2 * s), b["cy"] - H / (2 * s)))   # VascX -> input
    return warp(img.astype(np.float32), inv, output_shape=tuple(out_hw), order=1, preserve_range=True, cval=0.0)


def fov_from_bounds(b: dict) -> np.ndarray:
    """FOV mask in the input frame from the VascX circle and cut lines (inputs without their own mask: FIVES)."""
    yy, xx = np.mgrid[:b["h"], :b["w"]]
    m = (xx - b["cx"]) ** 2 + (yy - b["cy"]) ** 2 <= b["r"] ** 2
    for side, pts in (b.get("lines") or {}).items():
        (x0, y0), (x1, y1) = pts
        if side in ("top", "bottom"):
            yl = y0 + (y1 - y0) * (xx - x0) / max(x1 - x0, 1e-6)
            m &= yy >= yl if side == "top" else yy <= yl
        else:
            xl = x0 + (x1 - x0) * (yy - y0) / max(y1 - y0, 1e-6)
            m &= xx >= xl if side == "left" else xx <= xl
    return m


def _alignment(image_path: str, pre_path: str, b: dict) -> tuple[float, float]:
    """QC of the geometry: correlation and residual shift (px, VascX frame) between the input image mapped into
    the VascX frame and VascX's own preprocessed_rgb. A wrong transform gives low corr / large shift."""
    from scipy.ndimage import gaussian_filter
    from skimage.io import imread
    from skimage.registration import phase_cross_correlation

    pre = imread(pre_path)[..., 1].astype(np.float32)
    inp = imread(image_path)
    inp = (inp[..., 1] if inp.ndim == 3 else inp).astype(np.float32)
    mapped = warp_input_to_vascx(inp, b, pre.shape)
    H, W = pre.shape
    yy, xx = np.mgrid[:H, :W]
    disc = (xx - W / 2) ** 2 + (yy - H / 2) ** 2 <= (0.85 * W / 2) ** 2
    bp = lambda x: (gaussian_filter(x, 1.5) - gaussian_filter(x, 8)) * disc            # noqa: E731
    a, c = bp(mapped), bp(pre)
    corr = float(np.corrcoef(a[disc], c[disc])[0, 1]) if a[disc].std() > 0 and c[disc].std() > 0 else 0.0
    shift = phase_cross_correlation(c, a, upsample_factor=10, normalization=None)[0]
    return corr, float(np.hypot(*shift))


def convert_vascx_one(iid: str, image_path: str, vascx_dir: str, out_root: str, bounds: dict, fovea: dict,
                      quality: dict, version: str = "", align: bool = True) -> dict:
    """One image of a VascX run -> generic folder. Returns a QC row (status ok / reason)."""
    row = dict(image_id=iid, status="ok", od_radius="", align_corr="", align_shift_px="", vessel_frac_m0="",
               agree_m0_m1="")
    paths = {k: os.path.join(vascx_dir, k, f"{iid}.png") for k in ("vessels", "artery_vein", "disc")}
    missing = [k for k, p in paths.items() if not os.path.exists(p)] + [k for k, d in (("bounds", bounds),
                                                                                       ("fovea", fovea)) if iid not in d]
    if missing:
        row["status"] = "missing:" + "+".join(missing)
        return row
    from skimage.io import imread, imsave

    b = bounds[iid]
    ves = imread(paths["vessels"]).astype(np.float32)
    av = imread(paths["artery_vein"])
    disc = imread(paths["disc"]).astype(np.float32)
    out_hw = ves.shape[:2]
    m0 = warp_vascx_to_input(ves, b)
    m1 = warp_vascx_to_input((av > 0).astype(np.float32), b)
    art = warp_vascx_to_input(np.isin(av, (1, 3)).astype(np.float32), b)
    vein = warp_vascx_to_input(np.isin(av, (2, 3)).astype(np.float32), b)
    dmask = warp_vascx_to_input(disc, b) > 0.5
    if not dmask.any():
        row["status"] = "no_disc"
        return row
    rr, cc = np.nonzero(dmask)
    od_xy, od_r = [float(cc.mean()), float(rr.mean())], float(np.sqrt(dmask.sum() / np.pi))
    fov_xy = vascx_to_input(fovea[iid], b, out_hw).tolist()

    out = os.path.join(out_root, iid)
    os.makedirs(out, exist_ok=True)
    u8 = lambda x: np.clip(np.round(x * 255), 0, 255).astype(np.uint8)              # noqa: E731
    imsave(os.path.join(out, "vessel_prob_m0.png"), u8(m0), check_contrast=False)
    imsave(os.path.join(out, "vessel_prob_m1.png"), u8(m1), check_contrast=False)
    imsave(os.path.join(out, "av_prob.png"), np.dstack([u8(art), u8(vein), np.zeros_like(u8(art))]),
           check_contrast=False)
    own_mask = image_path[:-4] + "_mask.png"
    if os.path.exists(own_mask):
        shutil.copyfile(own_mask, os.path.join(out, "fov_mask.png"))
    else:
        imsave(os.path.join(out, "fov_mask.png"), (fov_from_bounds(b) * 255).astype(np.uint8), check_contrast=False)
    with open(os.path.join(out, "landmarks.json"), "w", encoding="utf-8") as f:
        json.dump(dict(od_xy=od_xy, od_radius=od_r, fovea_xy=fov_xy), f)
    b0, b1 = m0 > 0.5, m1 > 0.5
    row.update(od_radius=round(od_r, 2), vessel_frac_m0=round(float(b0.mean()), 4),
               agree_m0_m1=round(float((b0 & b1).sum() / max((b0 | b1).sum(), 1)), 4))
    if align and os.path.exists(os.path.join(vascx_dir, "preprocessed_rgb", f"{iid}.png")):
        corr, shift = _alignment(image_path, os.path.join(vascx_dir, "preprocessed_rgb", f"{iid}.png"), b)
        row.update(align_corr=round(corr, 4), align_shift_px=round(shift, 2))
        if corr < 0.5 or shift > 2.0:
            row["status"] = "align_fail"
    with open(os.path.join(out, "provider.json"), "w", encoding="utf-8") as f:
        json.dump(dict(provider="vascx", package=f"retinalysis-vascx {version}".strip(),
                       variants=["m0 vessel model", "m1 artery/vein model (any vessel class)"],
                       frame="input image", bounds=dict(cx=b["cx"], cy=b["cy"], r=b["r"], h=b["h"], w=b["w"]),
                       vascx_hw=list(out_hw), quality=quality.get(iid, {}),
                       qc={k: row[k] for k in ("align_corr", "align_shift_px", "agree_m0_m1")}), f)
    return row


def read_vascx_tables(vascx_dir: str) -> tuple[dict, dict, dict]:
    """bounds.csv, fovea.csv, quality.csv of one VascX output folder -> dicts keyed by image id."""
    bounds, fovea, quality = {}, {}, {}
    with open(os.path.join(vascx_dir, "bounds.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if str(r.get("success", "True")).lower() == "true":
                bounds[r["id"]] = parse_vascx_bounds(r["bounds"])
    with open(os.path.join(vascx_dir, "fovea.csv"), newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        head = next(rd)
        ix, iy = head.index("x_fovea"), head.index("y_fovea")
        for r in rd:
            if r and r[ix] not in ("", "nan") and r[iy] not in ("", "nan"):
                fovea[r[0]] = (float(r[ix]), float(r[iy]))
    qp = os.path.join(vascx_dir, "quality.csv")
    if os.path.exists(qp):
        with open(qp, newline="", encoding="utf-8") as f:
            rd = csv.reader(f)
            head = next(rd)
            for r in rd:
                if r:
                    quality[r[0]] = {k: float(v) for k, v in zip(head[1:], r[1:]) if v not in ("", "nan")}
    return bounds, fovea, quality


def convert_vascx_output(vascx_dir: str, out_root: str, image_paths: dict, version: str = "", align: bool = True):
    """Whole VascX output folder -> generic folders (sequential; scripts/convert_vascx.py runs it in parallel)."""
    bounds, fovea, quality = read_vascx_tables(vascx_dir)
    return [convert_vascx_one(i, p, vascx_dir, out_root, bounds, fovea, quality, version, align)
            for i, p in image_paths.items()]
