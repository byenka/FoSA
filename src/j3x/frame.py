"""Retinal coordinate frame in torch, per sample. Kontrak: A2, A3, A4.

Pixel points are (x, y) = (column, row), rows increasing downwards. The frame is the J3 frame
(`zovnet.frame.frame_from_landmarks`, tested in J3): Cartesian c(p) = (x, -y); origin at the fovea; +x towards the disc;
unit d_OF; left eyes (disc left of the fovea) mirrored so +y stays superior. Differential test D-2 checks this module
against the J3 numpy implementation.
"""
from __future__ import annotations

import torch

D_OF_MIN = 1e-6


def patch_centres(grid: int, patch: int, device=None, dtype=torch.float64) -> torch.Tensor:
    """Kontrak A2. (N, 2) pixel centres (x, y) of a grid x grid patch map, row-major (n = i * grid + j)."""
    c = (torch.arange(grid, device=device, dtype=dtype) + 0.5) * patch
    ys, xs = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)


def frame_matrix(fovea: torch.Tensor, od: torch.Tensor):
    """Kontrak A3. fovea, od: (B, 2) pixels -> (A (B, 2, 2) = M R, origin c(f) (B, 2), d_OF (B,), valid (B,) bool)."""
    f = torch.stack([fovea[:, 0], -fovea[:, 1]], dim=-1)
    o = torch.stack([od[:, 0], -od[:, 1]], dim=-1)
    v = o - f
    d = torch.linalg.norm(v, dim=-1)
    psi = torch.atan2(v[:, 1], v[:, 0])
    c, s = torch.cos(-psi), torch.sin(-psi)
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)          # rot(-psi)
    mirror = torch.where(v[:, 0] < 0, -torch.ones_like(c), torch.ones_like(c))       # M = diag(1, -1) if v_x < 0
    M = torch.diag_embed(torch.stack([torch.ones_like(c), mirror], -1))
    return M @ R, f, d, d >= D_OF_MIN


def frame_coords(points: torch.Tensor, fovea: torch.Tensor, od: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Kontrak A3. points (N, 2) or (B, N, 2) pixels -> q (B, N, 2) in d_OF units, valid (B,).

    q(fovea) = (0, 0) and q(od) = (1, 0) for every sample (invariant I-2). Invalid samples (d_OF < 1e-6) are returned
    with valid = False; the data layer replaces such landmarks with the fold template before they reach the model.
    """
    if points.dim() == 2:
        points = points.unsqueeze(0).expand(fovea.shape[0], -1, -1)
    A, f, d, valid = frame_matrix(fovea, od)
    c = torch.stack([points[..., 0], -points[..., 1]], dim=-1)
    q = torch.einsum("bij,bnj->bni", A, c - f[:, None, :]) / d.clamp_min(D_OF_MIN)[:, None, None]
    return q, valid


def eye_sign(fovea: torch.Tensor, od: torch.Tensor) -> torch.Tensor:
    """Kontrak A4 (v0.5). (B,) +1 when the disc is right of the fovea in the image, -1 when left (the mirrored frame)."""
    return torch.where(od[:, 0] < fovea[:, 0], -torch.ones_like(od[:, 0]), torch.ones_like(od[:, 0]))


def rope_coords(q: torch.Tensor, s0: float, sign: torch.Tensor | None = None) -> torch.Tensor:
    """Kontrak A4 (v0.5). q (B, N, 2) canonical frame coordinates -> u (B, N, 2) = (-q_y, sign * q_x) / s0 in the library's
    (row, col) order. `sign` (B,) undoes the left-eye mirror FOR THE ROPE ONLY, so that u keeps the handedness of the
    image: the pretrained attention reads offsets between patch CONTENTS, and a mirrored coordinate system on unmirrored
    pixels breaks it (audit 2026-11-14: patch-token cosine to the library forward 0.67 on left eyes vs 0.99 on right
    eyes). Translation, scale and tilt stay normalised; laterality is carried by the disc token position. Heads keep the
    full canonical q (mirrored), where zones are anatomical."""
    x = q[..., 0] if sign is None else q[..., 0] * sign.to(q.dtype)[:, None]
    return torch.stack([-q[..., 1], x], dim=-1) / s0


def landmark_rope_coords(s0: float, sign: torch.Tensor | None = None, device=None, dtype=torch.float64) -> torch.Tensor:
    """Kontrak A4/A6. u of the fovea token (q = (0, 0)) and the disc token (q = (1, 0)): (2, 2), or (B, 2, 2) with sign."""
    q = torch.tensor([[0.0, 0.0], [1.0, 0.0]], device=device, dtype=dtype)
    if sign is None:
        return rope_coords(q, s0)
    return rope_coords(q.to(sign.device).expand(sign.shape[0], -1, -1), s0, sign)


def identity_landmarks(size: int, s0: float, batch: int = 1, dtype=torch.float64, left: bool = False):
    """Kontrak A4 (basis of I-1). Landmarks whose frame equals the library grid: fovea at the image centre, disc straight
    to the right (not mirrored), d_OF = size / (2 s0). Returns fovea (B, 2), od (B, 2)."""
    fov = torch.tensor([[size / 2.0, size / 2.0]], dtype=dtype).repeat(batch, 1)
    od = fov + (-1.0 if left else 1.0) * torch.tensor([[size / (2.0 * s0), 0.0]], dtype=dtype)
    return fov, od
