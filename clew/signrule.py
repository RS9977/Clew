"""First configuration of Clew: distilled per-flag effects + hierarchical prior w + sign rule (equation numbers as in
the paper).

  a_k   = argmin_a ||D a - s_k||^2 + ||a||^2           Eq. (6): ridge fit, lambda = 1, no intercept
          D [N,115] = change bits of the N pool configurations w.r.t. -Oz, s_k [N] = model k's predicted log(code/-Oz)
  a_bar = mean of a_k over the models used           Eq. (7): run k (zero-based; the paper's run k+1) uses
                                                     the four models other than model k (seed{k})
  a~    = (a_bar + w) / 2                            Eq. (8): combined effects
  flip flag j  iff  a~_j < 0                         Eq. (9): sign rule
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def score_pool(mod, emb, X, device="cpu", head="code", batch=1000):
    """predicted log ratio of every configuration in X [N,115] for one program embedding (all_heads()[head])."""
    e = torch.tensor(np.asarray(emb, np.float32), device=device)
    Xt = torch.tensor(np.asarray(X, np.float32), device=device)
    out = []
    for j in range(0, len(Xt), batch):
        x = Xt[j:j + batch]
        out.append(mod.all_heads(e.unsqueeze(0).expand(len(x), -1), x)[head].float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def distill(D, s):
    """Eq. (6): ridge fit (lambda = 1, no intercept) of predictions s [N] (or [N,K]) on change bits D [N,115]."""
    D = np.asarray(D, np.float64)
    return np.linalg.solve(D.T @ D + np.eye(D.shape[1]), D.T @ np.asarray(s, np.float64))


def sign_pick(a_bar, w, oz):
    """Eqs. (8)-(9): combined effects (a_bar + w) / 2 and the sign rule; returns the absolute 115-bit flag state of the
    first configuration."""
    return np.where((np.asarray(a_bar) + np.asarray(w)) / 2 < 0, 1 - oz, oz).astype(np.uint8)
