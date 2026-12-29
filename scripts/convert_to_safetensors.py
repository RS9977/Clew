#!/usr/bin/env python3
"""Convert Clew's PyTorch checkpoints (.pt, pickled dicts) and the prior (.npz) to safetensors + config JSON, the layout a
Hugging Face model repository expects.  Pure format conversion: tensors are copied unchanged (--check-conversion reloads
the written files and compares every tensor with its source for numerical equality).

Retrained cost model (the supported route with the released weights; the prior and the encoder adapters are released
only as safetensors, so they are not converted):
  cp runs/m0/seed0.pt weights/cost_model/seed0.pt     # a model retrained with scripts/train.py --member 0 --out runs/m0
  python scripts/convert_to_safetensors.py --src weights --out weights --cost-models-only --members 0
scripts/train.py writes <out>/seed{m}.pt; place it as <weights dir>/cost_model/seed{m}.pt and convert it in place (this
overwrites the released seed{m}.safetensors and seed{m}.config.json), or copy seed{m}.pt there and remove
seed{m}.safetensors.

Full conversion (needs the original NumPy archive of the prior and the original PyTorch checkpoint of the encoder
adapters, which are not released; only for files you have yourself):
  python scripts/convert_to_safetensors.py [--src DIR] [--out hf_model] [--check-conversion]
Inputs under --src: cost_model/seed{k}.pt for each member k, and, unless --cost-models-only, prior/hier_prior_code.npz
and (unless --skip-encoder) encoder/encoder_adapters.pt.  The .pt files are read with torch.load(weights_only=True),
which loads tensors and plain Python values only.

Output (default hf_model/, git-ignored; this is what you would upload to a Hugging Face *model* repo):
  cost_model/seed{0..4}.safetensors + seed{k}.config.json   (arch, metrics, prog_dim, flag order)
  encoder/encoder_adapters.safetensors + encoder_adapters.config.json
        (keys first_head.*, last_head.*, first_aggregator.*, last_aggregator.*; base model Qwen/Qwen2.5-Coder-1.5B NOT included)
        (adapter architecture, base model and embedding dimensions)
  prior/hier_prior_code.safetensors + hier_prior_code.config.json   (tensors w, tau2, s2 only)
Loading back: clew.cost_model.load_cost_model and clew.encoder.heads.load_encoder read this layout directly.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file, load_file

ROOT = Path(__file__).resolve().parent.parent
ENCODER_CONFIG_KEYS = ("k_f", "k_t", "hidden_dim")
PRIOR_TENSORS = {"w": "per-flag prior effect (log code-size ratio), 115",
                 "tau2": "between-program variance of each flag effect, 115",
                 "s2": "residual variance, 1"}


def _tensors(sd, prefix=""):
    return {prefix + k: v.detach().clone().contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}


def convert_cost_model(src, dst_dir, flags):
    ck = torch.load(src, map_location="cpu", weights_only=True)
    if "flags" in ck and ck["flags"] != flags:   # stored by scripts/train.py
        sys.exit(f"{src}: its flag order differs from data/flags/action_space_gcc14.json")
    t = _tensors(ck["cost_model"])
    dst = dst_dir / (src.stem + ".safetensors")
    save_file(t, str(dst), metadata={"format": "pt", "model": "clew-cost-model"})
    cfg = dict(model_type="clew-cost-model", class_name="MultiHeadCostModelV3",
               prog_dim=4608, n_actions=len(flags), arch=ck["arch"], metrics=list(ck["metrics"]),
               constructor=dict(head_hidden=0, n_head_layers=1, dropout=0.1),
               flags=flags, input="program embedding (`prog_dim` entries) and absolute 115-bit flag state in the order of `flags` (1 = enabled), both float32",
               output="predicted log(metric / metric at -Oz) per head")
    json.dump(cfg, open(dst_dir / (src.stem + ".config.json"), "w"), indent=1, default=str)
    return t, dst


def convert_encoder(src, dst_dir):
    ck = torch.load(src, map_location="cpu", weights_only=True)
    t = {}
    for part in ("first_head", "last_head", "first_aggregator", "last_aggregator"):
        t.update(_tensors(ck[part], part + "."))
    dst = dst_dir / (src.stem + ".safetensors")
    save_file(t, str(dst), metadata={"format": "pt", "model": "clew-encoder-adapters"})
    meta = {k: ck[k] for k in ENCODER_CONFIG_KEYS if k in ck}       # architecture only, no training statistics
    if "hidden_dim" in meta:
        meta["embedding_dim"] = 3 * int(meta["hidden_dim"])          # [frozen mean | first adapter output | last adapter output]
    cfg = dict(model_type="clew-encoder-adapters", base_model="Qwen/Qwen2.5-Coder-1.5B",
               first_head="trainable copy of the first k_f decoder layers (input: Qwen embedding-layer output)",
               last_head="trainable copy of the last k_t decoder layers (input: Qwen hidden_states[n_layers-k_t+1])",
               aggregators="ChunkAttentionPool(dim=hidden_dim, hidden=128)", embedding="[frozen mean | first adapter output | last adapter output]",
               **meta)
    json.dump(cfg, open(dst_dir / (src.stem + ".config.json"), "w"), indent=1, default=str)
    return t, dst


def convert_prior(src, dst_dir):
    z = np.load(src, allow_pickle=False)
    t = {k: torch.from_numpy(np.ascontiguousarray(z[k])) for k in PRIOR_TENSORS}   # the fit itself is not exported
    dst = dst_dir / (src.stem + ".safetensors")
    save_file(t, str(dst), metadata={"format": "np", "model": "clew-prior"})
    cfg = dict(model_type="clew-prior", used_by_sign_rule="w", tensors=PRIOR_TENSORS,
               feature_names=[str(s) for s in z["feature_names"]])
    json.dump(cfg, open(dst_dir / (src.stem + ".config.json"), "w"), indent=1)
    return t, dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "weights"), help="directory with cost_model/seed*.pt, encoder/, prior/")
    ap.add_argument("--out", default=str(ROOT / "hf_model"),
                    help="output directory (default hf_model/; pass the weights directory to install the result for clew)")
    ap.add_argument("--check-conversion", action="store_true",
                    help="reload every written file and compare every tensor with the source (numerical equality)")
    ap.add_argument("--skip-encoder", action="store_true", help="skip the 2.6 GB encoder checkpoint")
    ap.add_argument("--cost-models-only", action="store_true", help="convert only cost_model/seed{k}.pt")
    ap.add_argument("--members", type=int, nargs="+", default=list(range(5)),
                    help="cost-model members to convert (default: 0 1 2 3 4)")
    a = ap.parse_args()
    out, src = Path(a.out), Path(a.src)
    flags = [d["flag"] for d in json.load(open(ROOT / "data/flags/action_space_gcc14.json"))["action_space"]]
    jobs = []
    (out / "cost_model").mkdir(parents=True, exist_ok=True)
    for k in a.members:
        jobs.append(convert_cost_model(src / f"cost_model/seed{k}.pt", out / "cost_model", flags))
    if not a.cost_models_only:
        (out / "prior").mkdir(parents=True, exist_ok=True)
        jobs.append(convert_prior(src / "prior/hier_prior_code.npz", out / "prior"))
    if not a.skip_encoder and not a.cost_models_only:
        (out / "encoder").mkdir(parents=True, exist_ok=True)
        jobs.append(convert_encoder(src / "encoder/encoder_adapters.pt", out / "encoder"))
    for t, dst in jobs:
        msg = f"wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB, {len(t)} tensors)"
        if a.check_conversion:
            back = load_file(str(dst))
            ok = set(back) == set(t) and all(torch.equal(back[k], t[k]) for k in t)
            msg += "  conversion check: " + ("equal" if ok else "MISMATCH")
            if not ok: sys.exit(msg)
        print(msg, flush=True)


if __name__ == "__main__":
    main()
