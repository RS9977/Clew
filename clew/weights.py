"""Where Clew's trained weights live and how to find each file.

The weights are not in git.  Get them from the Hugging Face model repository RS9977/Clew:

  python scripts/download_weights.py            # -> ./weights

Layout (Hugging Face repo == local directory):
  cost_model/seed{0..4}.safetensors      + seed{k}.config.json
  encoder/encoder_adapters.safetensors   + encoder_adapters.config.json
  prior/hier_prior_code.safetensors      + hier_prior_code.config.json

Directory, first match wins: set_weights_dir() (the --weights flag of the scripts), $CLEW_WEIGHTS, <repo>/weights.
For each file the safetensors copy is used if present, else the PyTorch/NumPy file (seed{k}.pt, encoder_adapters.pt,
hier_prior_code.npz) in the same place.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from clew.flags import check_flag_order

ROOT = Path(__file__).resolve().parent.parent
HF_REPO = "RS9977/Clew"
_override: Path | None = None


def set_weights_dir(path) -> None:
    """Use this weights directory (None: back to $CLEW_WEIGHTS / ./weights)."""
    global _override
    _override = Path(path).expanduser().resolve() if path else None


def weights_dir() -> Path:
    if _override is not None:
        return _override
    env = os.environ.get("CLEW_WEIGHTS")
    return Path(env).expanduser().resolve() if env else ROOT / "weights"


def _find(sub: str, stem: str, fallback_ext: str) -> Path:
    d = weights_dir() / sub
    for p in (d / f"{stem}.safetensors", d / f"{stem}{fallback_ext}"):
        if p.exists():
            return p
    raise FileNotFoundError(
        f"{d / (stem + '.safetensors')} not found. Download the weights with  python scripts/download_weights.py  "
        f"(Hugging Face repo {HF_REPO}), or point --weights / CLEW_WEIGHTS at a directory that holds them.")


def cost_model_path(k: int) -> Path:
    return _find("cost_model", f"seed{k}", ".pt")


def encoder_path() -> Path:
    return _find("encoder", "encoder_adapters", ".pt")


def prior_path() -> Path:
    return _find("prior", "hier_prior_code", ".npz")


def load_prior_w(dims, path=None) -> np.ndarray:
    """Per-flag prior w used by the sign rule (float64).  The flag order stored with it must be that of dims."""
    p = Path(path) if path else prior_path()
    if p.suffix == ".safetensors":
        from safetensors.numpy import load_file
        w, names = load_file(str(p))["w"], json.load(open(p.with_name(p.stem + ".config.json")))["feature_names"]
    else:
        z = np.load(p, allow_pickle=False)
        w, names = z["w"], [str(s) for s in z["feature_names"]]
    check_flag_order(names, dims, p)
    return w.astype(np.float64)
