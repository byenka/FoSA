"""Heads of FoSA (M3). Kontrak: A9.

Every pooling reads the patch tokens T (B, N, D) only (never the prefix or the landmark tokens), except H-l, which reads
the two landmark token outputs. The read-out is one Linear layer (no hidden layer) so that the contribution of each
zone or radius stays readable. H-z reuses the J3 zone membership (`zovnet.frame.zone_membership`, A22F definition).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

HEADS = ("g", "z", "r", "l")
N_ZONES = 14
R_OD_DOF = 0.2          # A22 population disc radius in d_OF units (a22_core.R_OD_DOF / a22f_model.R_OD_DOF)
RADIAL_DELTA = 0.125    # [DEFAULT] bin spacing in d_OF
RADIAL_K = 12           # [DEFAULT] number of radial centres (0 .. 1.375 d_OF)
RADIAL_SIGMA = 0.125    # [DEFAULT] Gaussian width in d_OF
EPS = 1e-6


def zone_weights_torch(q: torch.Tensor) -> torch.Tensor:
    """Kontrak A9 (H-z). q (B, N, 2) frame coordinates -> w (B, N, 14), the J3 soft ETDRS zones (A22F: q_od = (1, 0),
    od_radius = 0.2). Computed with the tested numpy function, per sample, without gradient (landmarks are inputs)."""
    from zovnet.frame import zone_membership
    qn = q.detach().to("cpu", torch.float64).numpy()
    w = np.stack([zone_membership(qn[b], np.array([1.0, 0.0]), R_OD_DOF) for b in range(qn.shape[0])])
    return torch.from_numpy(w).to(device=q.device, dtype=torch.float32)


def radial_weights(q: torch.Tensor, k: int = RADIAL_K, delta: float = RADIAL_DELTA, sigma: float = RADIAL_SIGMA) -> torch.Tensor:
    """Kontrak A9 (H-r). b_nk = exp(-(rho_n - mu_k)^2 / (2 sigma^2)), rho_n = |q_n|, mu_k = k delta. -> (B, N, K)."""
    rho = torch.linalg.norm(q.float(), dim=-1)                                          # (B, N)
    mu = torch.arange(k, device=q.device, dtype=torch.float32) * delta                  # (K,)
    return torch.exp(-((rho[..., None] - mu) ** 2) / (2.0 * sigma ** 2))


def weighted_means(T: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """sum_n w_nk T_n / (sum_n w_nk + eps) -> (B, K, D)."""
    w = w.to(T.dtype)
    return torch.einsum("bnk,bnd->bkd", w, T) / (w.sum(1)[:, :, None] + EPS)


class Head(nn.Module):
    """Kontrak A9. head in {"g", "z", "r", "l"}; forward(T (B,N,D), q (B,N,2), lm_out (B,2,D) or None) -> logits."""

    def __init__(self, head: str, dim: int, n_out: int, radial_k: int = RADIAL_K, radial_delta: float = RADIAL_DELTA,
                 radial_sigma: float = RADIAL_SIGMA):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"unknown head {head}")
        self.head, self.dim = head, dim
        self.radial = (radial_k, radial_delta, radial_sigma)
        parts = {"g": 1, "z": 1 + N_ZONES, "r": 1 + radial_k, "l": 3}[head]
        self.fc = nn.Linear(parts * dim, n_out)

    def pooled(self, T: torch.Tensor, q: torch.Tensor, lm_out: torch.Tensor | None = None) -> torch.Tensor:
        g = T.mean(1)
        if self.head == "g":
            return g
        if self.head == "z":
            return torch.cat([g, weighted_means(T, zone_weights_torch(q)).flatten(1)], 1)
        if self.head == "r":
            return torch.cat([g, weighted_means(T, radial_weights(q, *self.radial)).flatten(1)], 1)
        if lm_out is None:
            raise ValueError("head l needs the landmark tokens (M2)")
        return torch.cat([g, lm_out.flatten(1)], 1)

    def forward(self, T, q, lm_out=None):
        return self.fc(self.pooled(T, q, lm_out))

    def forward_aux(self, T, q):
        """Kontrak v0.7 (FoSA-D, H-r only): the same logits as forward() plus the radially pooled tokens R (B, K, D) that
        the teacher read-out predicts from. One pooling, shared by both outputs."""
        if self.head != "r":
            raise ValueError("forward_aux is defined for head r only")
        R = weighted_means(T, radial_weights(q, *self.radial))
        return self.fc(torch.cat([T.mean(1), R.flatten(1)], 1)), R
