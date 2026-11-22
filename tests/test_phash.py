import os
import sys

import numpy as np
from PIL import Image

from conftest import CODE

sys.path.insert(0, os.path.join(CODE, "audit"))
import audit_phash_pool as H


def fundus(seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:600, 0:600]
    img = np.zeros((600, 600, 3), np.uint8)
    disk = (xx - 300) ** 2 + (yy - 300) ** 2 < 280 ** 2
    base = rng.normal(0, 1, (600, 600))
    from scipy.ndimage import gaussian_filter
    tex = gaussian_filter(base, 12)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    img[..., 0] = (disk * (80 + 150 * tex)).astype(np.uint8)
    img[..., 1] = (disk * (40 + 90 * tex)).astype(np.uint8)
    return img


def test_copies_are_close_and_different_images_are_far(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "ROOT", str(tmp_path))
    a = fundus(1)
    Image.fromarray(a).save(tmp_path / "a.png")
    Image.fromarray(a[18:-18, 18:-18]).resize((360, 360)).save(tmp_path / "a_deg.jpg", quality=80)
    Image.fromarray(a[:, ::-1]).save(tmp_path / "a_mir.png")
    ha = H.hashes("a.png")
    for f in ("a_deg.jpg", "a_mir.png"):
        dp, dd = H.dist(H.hashes(f), ha)
        assert dp <= 8 and dd <= 8, (f, dp, dd)
    far = []
    for s in range(2, 12):
        Image.fromarray(fundus(s)).save(tmp_path / f"b{s}.png")
        far.append(H.dist(H.hashes(f"b{s}.png"), ha))
    assert not any(p <= 8 and d <= 8 for p, d in far), far
    assert min(p for p, _ in far) > 12, far
