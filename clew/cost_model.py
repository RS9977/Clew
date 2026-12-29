"""Clew cost model: the network and the checkpoint loader.

  MultiHeadCostModelV3  the cost model of the released weights (the class name their configs give); also available
                        as ClewCostModel
  load_cost_model       load one released cost model from safetensors or a .pt checkpoint
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from clew.flags import check_flag_order


class MultiHeadCostModelV3(nn.Module):
    """Program embedding + flag configuration -> one prediction per metric.

    The program embedding becomes one token and flag i becomes the token base_i + x_i * delta_i (x_i = 1.0 if the flag
    is enabled).  A transformer encoder runs over these tokens; the mean over tokens, after LayerNorm and a residual
    block of n_shared_layers (Linear, GELU, LayerNorm) layers, feeds one Linear head per metric.  `active` selects the
    head that forward() returns (the searches use 'code').
    """

    def __init__(self, prog_dim: int, dims: list[dict], metrics: list[str],
                 d_model: int = 128, n_layers: int = 3, n_heads: int = 4,
                 dropout: float = 0.1, n_shared_layers: int = 2):
        super().__init__()
        self.dims = dims
        self.n_actions = len(dims)
        self.metrics = list(metrics)
        self.n_shared_layers = n_shared_layers

        self.prog = nn.Sequential(
            nn.Linear(prog_dim, d_model), nn.GELU(),
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
        )
        self.base = nn.Parameter(torch.randn(self.n_actions, d_model) * 0.02)
        self.delta = nn.Parameter(torch.randn(self.n_actions, d_model) * 0.02)
        # set_emb and val_emb are not used in the forward pass; they are kept so that the released weights load
        # with strict=True and the parameter initialisation order stays the same.
        self.set_emb = nn.Parameter(torch.randn(self.n_actions, d_model) * 0.02)
        self.val_emb = nn.Parameter(torch.randn(self.n_actions, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        # norm_first=True already rules out torch's nested-tensor fast path; saying so explicitly only silences
        # the warning and does not change the computation.
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        # All-False attention mask (no masking), saved with the weights.
        self.register_buffer("attn_mask",
                             torch.zeros(self.n_actions + 1, self.n_actions + 1, dtype=torch.bool))

        # These Linear layers are discarded.  They are created only so that a seeded retraining draws the same
        # initial parameters as the training runs of the released cost models.
        for _ in range(2 + len(self.metrics)):
            nn.Linear(d_model, 1)

        if n_shared_layers > 0:
            blocks = []
            for _ in range(n_shared_layers):
                blocks += [nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model)]
            self.shared_block = nn.Sequential(*blocks)
        else:
            self.shared_block = None
        self.heads = nn.ModuleDict({m: nn.Linear(d_model, 1) for m in self.metrics})
        self.active = self.metrics[0]

    def tokens(self, prog: torch.Tensor, cfg: torch.Tensor) -> torch.Tensor:
        """cfg [B, n_actions] is the encoded configuration (1.0 = flag enabled); see ActionSpace.encode.
        Flag i becomes the token base_i + cfg_i * delta_i; the program token comes first."""
        act = self.base + cfg.unsqueeze(-1) * self.delta
        return torch.cat([self.prog(prog).unsqueeze(1), act], dim=1)

    def trunk(self, prog: torch.Tensor, cfg: torch.Tensor) -> torch.Tensor:
        """Shared representation [B, d_model] fed to every head."""
        toks = self.tokens(prog, cfg)
        m = self.attn_mask if bool(self.attn_mask.any()) else None
        h = self.encoder(toks, mask=m)
        pooled = self.norm(h.mean(dim=1))
        if self.shared_block is not None:
            return pooled + self.shared_block(pooled)
        return pooled

    def forward(self, prog: torch.Tensor, cfg: torch.Tensor) -> tuple[torch.Tensor, None]:
        """(prediction of the active head [B], None)."""
        return self.heads[self.active](self.trunk(prog, cfg)).squeeze(-1), None

    def all_heads(self, prog: torch.Tensor, cfg: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predictions of every head from one trunk pass: metric name -> [B]."""
        shared = self.trunk(prog, cfg)
        return {m: h(shared).squeeze(-1) for m, h in self.heads.items()}


ClewCostModel = MultiHeadCostModelV3


def load_cost_model(path, dims, device="cpu"):
    """Load one Clew cost model.  path: seed{k}.safetensors (+ seed{k}.config.json next to it, the Hugging Face layout)
    or a seed{k}.pt checkpoint.  The flag order stored with the weights must be that of dims.
    Returns (module, config/checkpoint dict)."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        ck = json.load(open(path.with_name(path.stem + ".config.json")))
        state = load_file(str(path))
        prog_dim = ck.get("prog_dim", 4608)
        c = ck.get("constructor", {})
        if c.get("head_hidden", 0) != 0 or c.get("n_head_layers", 1) != 1:
            raise ValueError(f"{path}: only single-layer Linear heads are supported (head_hidden=0, n_head_layers=1)")
    else:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        state, prog_dim = ck["cost_model"], 4608
    if "flags" in ck:
        check_flag_order(ck["flags"], dims, path)
    a = ck["arch"]
    mod = MultiHeadCostModelV3(prog_dim=prog_dim, dims=dims, metrics=ck["metrics"], d_model=a["d_model"],
                               n_layers=a["layers"], n_heads=a["heads"], n_shared_layers=a["n_shared_layers"])
    mod.load_state_dict(state); mod.eval().to(device)
    for p_ in mod.parameters(): p_.requires_grad_(False)
    return mod, ck
