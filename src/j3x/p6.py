"""Premise J3X-P6 (exploratory; addendum prereg/ADDENDUM_J3X-P6.md): does a max-like ring pooling recover localised lesion
evidence that the MEAN ring pooling of head H-r dilutes? Heads are retrained on FROZEN token features of the A1 FoSA
final models; the three arms differ ONLY in how the patch tokens of a ring are summarised.

  mean  R_k = sum_n b_nk T_n / sum_n b_nk                     (H-r exactly; control)
  amil  R_k = sum_n a_nk T_n,  a_.k = softmax_n( g(T_n) + log b_nk ),  g = gated attention (Ilse et al. 2018), shared
  lse   R_kd = (1 / beta) log sum_n w_nk exp(beta T_nd),  w_nk = b_nk / sum_n b_nk,  beta = exp(log_beta) learnt (init 1)

b_nk = exp(-(rho_n - mu_k)^2 / (2 sigma^2)) with the H-r centres (heads.RADIAL_*); h = [mean_n T_n ; R_1 .. R_K] -> Linear.
The global mean part and the read-out are identical across arms. This module never touches heads.py (kept as locked).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .heads import RADIAL_DELTA, RADIAL_K, RADIAL_SIGMA, weighted_means

ARMS = ("mean", "amil", "lse")
ATT_DIM = 128
RECIPE = dict(epochs=30, batch_size=64, lr=1e-3, weight_decay=0.05, label_smoothing=0.05, warmup_epochs=1)  # fixed, not tuned


def ring_logweights(rho: torch.Tensor, k: int = RADIAL_K, delta: float = RADIAL_DELTA, sigma: float = RADIAL_SIGMA) -> torch.Tensor:
    """rho (B, N) = |q_n| in d_OF -> log b (B, N, K), analytic (no exp / log round trip, no floor)."""
    mu = torch.arange(k, device=rho.device, dtype=torch.float32) * delta
    return -((rho.float()[..., None] - mu) ** 2) / (2.0 * sigma ** 2)


def ring_weights(rho: torch.Tensor, k: int = RADIAL_K, delta: float = RADIAL_DELTA, sigma: float = RADIAL_SIGMA) -> torch.Tensor:
    """b (B, N, K); identical to heads.radial_weights on q (tests/test_p6.py)."""
    return ring_logweights(rho, k, delta, sigma).exp()


class RingHead(nn.Module):
    def __init__(self, kind: str, dim: int = 768, n_out: int = 3, k: int = RADIAL_K, att_dim: int = ATT_DIM):
        super().__init__()
        if kind not in ARMS:
            raise ValueError(kind)
        self.kind, self.k = kind, k
        if kind == "amil":
            self.V, self.U, self.w = nn.Linear(dim, att_dim), nn.Linear(dim, att_dim), nn.Linear(att_dim, 1)
        if kind == "lse":
            self.log_beta = nn.Parameter(torch.zeros(()))
        self.fc = nn.Linear((1 + k) * dim, n_out)

    def rings(self, T: torch.Tensor, lb: torch.Tensor) -> torch.Tensor:
        """T (B, N, D), lb = log ring weights (B, N, K) -> R (B, K, D)."""
        if self.kind == "mean":
            return weighted_means(T, lb.exp())
        if self.kind == "amil":
            s = self.w(torch.tanh(self.V(T)) * torch.sigmoid(self.U(T))).float()          # (B, N, 1)
            a = torch.softmax(s + lb.float(), dim=1)                                        # (B, N, K), over tokens
            return torch.einsum("bnk,bnd->bkd", a.to(T.dtype), T)
        beta = self.log_beta.exp()
        logw = lb.float() - torch.logsumexp(lb.float(), dim=1, keepdim=True)              # log normalised ring weights
        Tf = T.float()
        out = [torch.logsumexp(logw[:, :, kk, None] + beta * Tf, dim=1) / beta for kk in range(lb.shape[-1])]
        return torch.stack(out, 1).to(T.dtype)

    def forward(self, T: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
        lb = ring_logweights(rho, self.k)
        return self.fc(torch.cat([T.mean(1), self.rings(T, lb).flatten(1)], 1))


def sampler_weights(y: np.ndarray) -> np.ndarray:
    """sqrt inverse class frequency, as the A1 recipe (train.py)."""
    freq = np.bincount(y, minlength=3).astype(float)
    return 1.0 / np.sqrt(np.maximum(freq[y], 1.0))


def train_head(kind, T, rho, y, seed, device="cuda", recipe=RECIPE, log=print):
    """T (N_items, N, D) float tensor (CPU), rho (N_items, N), y (N_items,) int -> trained RingHead, history."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    head = RingHead(kind, T.shape[-1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    n, bs = len(y), recipe["batch_size"]
    steps_ep = int(np.ceil(n / bs))
    total, warm = recipe["epochs"] * steps_ep, recipe["warmup_epochs"] * steps_ep
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    ce = nn.CrossEntropyLoss(label_smoothing=recipe["label_smoothing"])
    g = torch.Generator().manual_seed(seed)
    w = torch.as_tensor(sampler_weights(np.asarray(y)), dtype=torch.double)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long)
    hist = []
    for ep in range(recipe["epochs"]):
        idx = torch.multinomial(w, n, replacement=True, generator=g)
        head.train()
        losses = []
        for s in range(steps_ep):
            j = idx[s * bs:(s + 1) * bs]
            Tb, rb, yb = T[j].to(device, non_blocking=True).float(), rho[j].to(device), yt[j].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = ce(head(Tb, rb).float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        hist.append(dict(epoch=ep, train_loss=float(np.mean(losses))))
        log(f"{kind} seed {seed} epoch {ep + 1}/{recipe['epochs']} loss {hist[-1]['train_loss']:.4f}")
    return head, hist


@torch.no_grad()
def predict_head(head, T, rho, device="cuda", bs=16):          # 16 = the A4 apply batch (amendment P6.1)
    head.eval()
    out = []
    for s in range(0, len(T), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            lg = head(T[s:s + bs].to(device).float(), rho[s:s + bs].to(device)).float()
        out.append(torch.softmax(lg, -1).cpu().numpy().astype(np.float64))
    return np.concatenate(out)
