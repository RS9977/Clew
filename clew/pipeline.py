"""End-to-end Clew inference: C sources -> 4608-d program embedding -> first configuration (sign rule) -> 20-entry list.

List order (Algorithm 1 of the paper; slots 1-20): [sign, independent, model_guided_1..18] for one run k:
  sign                 : distilled effects of the four cost models other than k, averaged, combined with the learned
                         prior w by the sign rule (clew/signrule.py)
  independent          : best end point of the independent search with cost model k (hard Hamming band [51, 64])
  model_guided_1..18   : 18 best end points of the model-guided search with cost model k (same band)
Duplicate entries are possible and are kept, as in the paper's lists.

Run numbers here are zero-based and one-based in the paper: run k (0-4) is the paper's run k+1, and cost model k
(seed{k}) is the paper's f_{k+1}. So run 0 is the paper's run 1 (seed0 runs the searches), ..., run 4 is the paper's
run 5 (seed4 runs the searches).
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from clew.flags import ActionSpace, bits_from_cfg, cfg_from_bits
from clew.cost_model import load_cost_model
from clew import weights
from clew.signrule import score_pool, distill, sign_pick
from clew.search import load_start_hamming, endpoint_search
from clew import pools

ROOT = Path(__file__).resolve().parent.parent
QWEN = "Qwen/Qwen2.5-Coder-1.5B"


def log(*a):
    print("[clew]", *a, flush=True)


def tus_for_benchmark(name, registry=None):
    """TU list of one packaged benchmark (std = entry['std'] or -std=gnu89, plus entry['cflags'])."""
    reg = json.load(open(registry or ROOT / "data/benchmarks/registry_91.json"))
    b = {x["name"]: x for x in reg["benchmarks"]}[name]
    directory = ROOT / b["directory"]
    std = b.get("std", "-std=gnu89")
    extra = ([std] if std else []) + b.get("cflags", [])
    fetched = json.load(open(ROOT / "data/benchmarks/downloads.json"))["programs"].get(name, {"files": {}})["files"]
    absent = [f for f in fetched if not (directory / f).exists()]
    if absent:
        raise FileNotFoundError(f"{name} needs {len(absent)} source file(s) that this repository does not contain; "
                                "run: python scripts/download_benchmark_files.py")
    missing = [s for s in b["sources"] if not (directory / s).exists()]
    if missing:
        log(f"WARNING: {len(missing)} source file(s) of {name} not found and left out: {' '.join(missing)}")
    return [{"src": str(directory / s), "extra": extra, "cwd": str(directory)} for s in b["sources"] if (directory / s).exists()]


def tus_for_files(files, cflags=(), std="-std=gnu89", cwd=None):
    """TU list of the user's own sources.  clang runs in `cwd` (default: the current directory), so relative paths in
    cflags such as -Iinclude are taken from where the command is run."""
    extra = ([std] if std else []) + list(cflags)
    cwd = str(Path(cwd).resolve()) if cwd else os.getcwd()
    out = []
    for f in files:
        p = Path(f).resolve()
        if not p.exists():
            raise FileNotFoundError(f"source file not found: {f}")
        out.append({"src": str(p), "extra": extra, "cwd": cwd})
    return out


def encode_program(tus, device="cpu", qwen_dtype=None, encoder_ckpt=None, model_name=QWEN):
    """4608-d program embedding (frozen mean-pooled Qwen | first adapter output | last adapter output)."""
    from clew.encoder.language_model import load_qwen, program_chunk_embeddings, mean_pool_program
    from clew.encoder.adapters import load_qwen_for_hidden_states, program_cache
    from clew.encoder.heads import load_encoder, compute_embedding
    if qwen_dtype is None:
        qwen_dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    # 1) frozen part: frozen Qwen, function-level mean pool
    t = time.time(); tok, model, _ = load_qwen(model_name, device, dtype=qwen_dtype)
    res = program_chunk_embeddings(tus, tok, model, device, max_tokens=4096, min_func_size=2)
    if res is None or res["n_chunks"] == 0:
        raise RuntimeError("no function with at least 2 IR instruction lines could be extracted (IR emission failed?)")
    frozen_vec = mean_pool_program(res["chunk_embs"])
    log(f"frozen encoder: {res['n_functions']} functions from {res['n_translation_units']} of "
        f"{res['n_translation_units_requested']} TU(s), token coverage {res['fraction_of_program_covered']:.3f}, "
        f"{time.time() - t:.1f}s")
    if res["n_translation_units"] < res["n_translation_units_requested"]:
        log(f"WARNING: frozen encoder used {res['n_translation_units']} of {res['n_translation_units_requested']} "
            f"translation units; the embedding does not cover the whole program")
    del model; gc.collect()
    # 2) frozen hidden states for the adapter heads
    t = time.time(); tok, model, _, _ = load_qwen_for_hidden_states(model_name, device, dtype=qwen_dtype)
    cache = program_cache(tus, tok, model, device)
    if cache is None:
        raise RuntimeError("hidden-state cache could not be built for this program")
    log(f"hidden-state cache: {int(cache['n_chunks'])} chunks; {cache['n_translation_units']} of "
        f"{cache['n_translation_units_requested']} TU(s) gave functions, {time.time() - t:.1f}s")
    del model; gc.collect()
    # 3) adapter heads + chunk attention pools
    t = time.time()
    fh, lh, fa, la = load_encoder(encoder_ckpt or weights.encoder_path(), device, model_name)
    pd = {"hidden_at_start": torch.tensor(cache["hidden_at_start"], device=device, dtype=torch.float16),
          "hidden_at_split": torch.tensor(cache["hidden_at_split"], device=device, dtype=torch.float16),
          "token_mask": torch.tensor(cache["token_mask"], dtype=torch.bool, device=device),
          "n_chunks": int(cache["n_chunks"])}
    with torch.no_grad():
        emb = compute_embedding(pd, frozen_vec, fh, lh, fa, la, device).squeeze(0).cpu().numpy()
    log(f"adapter heads: {time.time() - t:.1f}s")
    del fh, lh, fa, la; gc.collect()
    return emb.astype(np.float32)


def predict(emb, name, variant=0, device="cpu", pool_x=None, n_mg=18, search=True, n_pool=2000, steps=12):
    """emb: 4608-d embedding; name: program name (seeds the searches); variant: run k (0-4), the paper's run k+1
    (cost model seed{k} runs the searches; 0 is the paper's run 1, 4 the paper's run 5);
    pool_x: [N,115] absolute flag states of the distillation pool (FlagPool pool for the 91 benchmarks, else
    pools.random_pool)."""
    if isinstance(variant, bool) or variant not in range(5):
        raise ValueError(f"variant (run k, the paper's run k+1) must be one of 0-4, got {variant!r}")
    if search and (isinstance(n_pool, bool) or n_pool < 1):
        raise ValueError(f"search budget n_pool must be a positive integer, got {n_pool!r}")
    emb = np.asarray(emb)
    if emb.shape != (4608,) or not np.isfinite(emb).all():
        raise ValueError(f"expected one finite 4608-entry program embedding, got shape {emb.shape}"
                         + ("" if emb.shape != (4608,) else " with non-finite entries"))
    space = ActionSpace.load(ROOT / "data/flags/action_space_gcc14.json")
    oz = bits_from_cfg(space, [])
    w = weights.load_prior_w(space.dims)
    if pool_x is None:
        pool_x = pools.random_pool(space, name)
    D = (pool_x != oz[None]).astype(np.float64)
    mods = [load_cost_model(weights.cost_model_path(k), space.dims, device)[0] for k in range(5)]
    t = time.time()
    A = np.stack([distill(D, score_pool(m, emb, pool_x, device)) for m in mods])
    if not (np.isfinite(A).all() and np.isfinite(w).all()):
        raise ValueError("non-finite distilled flag effects or prior; the result would be meaningless")
    a_bar = A[[j for j in range(5) if j != variant]].mean(0)
    x0 = sign_pick(a_bar, w, oz)
    log(f"sign rule: 5 models scored {len(pool_x)} pool configs; effects of the 4 models other than search model "
        f"{variant} averaged: {time.time() - t:.2f}s")
    out = dict(name=name, variant=variant, first=x0, entries=[("sign", x0)])
    if search:
        th = load_start_hamming(ROOT / "configs/search_start_hamming.json")
        t = time.time(); g = endpoint_search("independent", space, mods[variant], emb, name, th, device=device,
                                             n_pool=n_pool, steps=steps)
        log(f"independent search (model {variant}): {len(g['cfgs'])} end points, {time.time() - t:.1f}s")
        t = time.time(); c = endpoint_search("model_guided", space, mods[variant], emb, name, th, device=device,
                                             n_pool=n_pool, steps=steps)
        log(f"model-guided search (model {variant}): {len(c['cfgs'])} end points, {time.time() - t:.1f}s")
        out["entries"].append(("independent", g["vec"][0].astype(np.uint8)))
        for j in range(min(n_mg, len(c["vec"]))):
            out["entries"].append((f"model_guided_{j + 1}", c["vec"][j].astype(np.uint8)))
    out["flags"] = [(tag, cfg_from_bits(space, x)) for tag, x in out["entries"]]
    return out
