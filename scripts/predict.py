#!/usr/bin/env python3
"""Clew end-to-end inference: C source(s) -> first GCC 14 configuration and the 20-entry candidate list.

Examples
  # any C program (all its .c files; include paths and definitions go to --cflags, optimization flags do not)
  python scripts/predict.py prog.c util.c --cflags="-Iinclude -DNDEBUG"
  # one of the 91 packaged FlagPool benchmarks (sources and flags from data/benchmarks/registry_91.json)
  python scripts/predict.py --benchmark cbench-automotive-bitcount
  # weights: python scripts/download_weights.py first (-> ./weights), or --weights DIR / CLEW_WEIGHTS=DIR

Every printed configuration is relative to -Oz: build with  gcc -Oz <flags> ...
Steps (see README): clang -O0 IR -> frozen Qwen2.5-Coder-1.5B (downloaded from Hugging Face by name) + trained adapter
heads -> 4608-d embedding -> five cost models score a 2,000-configuration pool -> distilled per-flag effects + prior w ->
sign rule (first configuration) -> independent and model-guided searches with cost model k
-> list [sign, independent, model_guided_1..18] in slots 1-20.

Run numbers are zero-based here and one-based in the paper: --run k is the paper's run k+1, in which cost model
seed{k} (the paper's f_{k+1}) runs the searches; the first configuration comes from the mean per-flag effects of the
other four, averaged with the learned prior. So --run 0 is the paper's run 1 (seed0 runs the searches), ..., --run 4 is
the paper's run 5 (seed4 runs the searches).
"""
import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

EMB_DIM = 4608


def check_embedding(emb, source):
    """Stop with a clear message unless emb is one finite 4608-entry vector."""
    if emb.shape != (EMB_DIM,):
        sys.exit(f"{source}: expected a {EMB_DIM}-entry program embedding, got an array of shape {emb.shape}")
    bad = int((~np.isfinite(emb)).sum())
    if bad:
        sys.exit(f"{source}: the program embedding has {bad} non-finite entries (NaN or inf); "
                 f"try --qwen-dtype float32")


def npy_path(npy):
    """The file np.save writes (it appends .npy unless the name ends in .npy, compared as a string)."""
    s = os.fspath(npy)
    return Path(s if s.endswith(".npy") else s + ".npy")


def sidecar_path(npy):
    """<file>.embedding.json next to the .npy file: the settings saved with the embedding (a distinct suffix, so that
    --json <file>.json does not overwrite it)."""
    p = npy_path(npy)
    return p.with_name(p.name[:-len(".npy")] + ".embedding.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="*", help="C source files of ONE program")
    ap.add_argument("--benchmark", help="name of a packaged FlagPool benchmark (data/benchmarks/registry_91.json)")
    ap.add_argument("--cflags", default="", help="extra compile flags needed to parse the sources, written as "
                    "--cflags=\"-Iinclude -DNDEBUG\"; relative paths are taken from the current directory")
    ap.add_argument("--std", default="-std=gnu89", help="language standard flag (default: -std=gnu89; '' for none)")
    ap.add_argument("--name", help="program name; seeds the per-program search RNG and the random pool (default: benchmark "
                    "name, the name saved with --embedding, or first file stem). When the FlagPool pool is used (the "
                    "default with --benchmark; --pool random overrides it), it is looked up by --benchmark if given, else by the "
                    "program name")
    ap.add_argument("--run", dest="variant", type=int, default=None, choices=range(5),
                    help="run k (0-4), the paper's run k+1 (--run 0 is the paper's run 1, ..., --run 4 is the paper's run "
                         "5): cost model seed{k} runs the searches, the other four and the prior give the first "
                         "configuration (default 0, or the run saved with --embedding)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--clang", default=os.environ.get("CLEW_CLANG", "clang"),
                    help="clang used to emit -O0 LLVM IR (we used clang from LLVM 22)")
    ap.add_argument("--qwen-dtype", choices=["float16", "float32", "bfloat16"], default=None,
                    help="dtype of the frozen Qwen pass (we used float16 on CUDA; default here: float16 on CUDA, float32 on CPU)")
    ap.add_argument("--embedding", help="path to a .npy file with a precomputed 4608-d embedding (from --save-embedding); "
                    "the program name, benchmark and pool saved next to it are reused unless --name or --benchmark is "
                    "given, and the saved run and search budget unless --run or --search-pool is given")
    ap.add_argument("--save-embedding", help="write the computed embedding to this new .npy file, and the program name, "
                    "benchmark, pool, run and search budget to <name>.embedding.json next to it")
    ap.add_argument("--pool", choices=["auto", "flagpool", "random"], default="auto",
                    help="distillation pool: FlagPool pool for packaged benchmarks (auto), else 2,000 dense random configs")
    ap.add_argument("--first-only", action="store_true", help="stop after the first configuration (no searches)")
    ap.add_argument("--search-pool", type=int, default=None,
                    help="search budget n_pool, a positive integer (starts = max(1, n_pool // 12)); default and what we used: "
                         "2000 (or the value saved "
                         "with --embedding). Smaller values can change the candidate list and may leave fewer than 20 "
                         "entries. The 2,000-configuration distillation pool stays the same.")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--weights", default=None,
                    help="weights directory (Hugging Face layout of RS9977/Clew; default: $CLEW_WEIGHTS, else ./weights)")
    ap.add_argument("--json", help="also write the result as JSON to this new file (its run field is the zero-based --run "
                    "value; add 1 for the paper's run number)")
    a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)

    from clew.encoder import ir
    if os.sep in a.clang or (os.altsep and os.altsep in a.clang):
        # an explicit path: make it absolute, since clang runs inside each program's source folder
        a.clang = os.path.abspath(os.path.expanduser(a.clang))
    ir.CLANG = a.clang
    from clew import pipeline, pools
    from clew.flags import ActionSpace
    from clew import weights
    weights.set_weights_dir(a.weights)

    if not a.benchmark and not a.sources and not a.embedding:
        ap.error("give C sources, --benchmark NAME, or --embedding FILE")
    if a.sources and (a.benchmark or a.embedding):
        ap.error("C source files cannot be combined with --benchmark or --embedding (they would be ignored); give "
                 "either the sources of one program, or --benchmark NAME and/or --embedding FILE")
    # never overwrite a file: every output file must be new, and no two outputs may be the same file (checked here
    # before any work; the files are also opened in exclusive mode when they are written)
    outs = [Path(a.json)] if a.json else []
    if a.save_embedding:
        outs += [npy_path(a.save_embedding), sidecar_path(a.save_embedding)]
    for p in outs:
        if os.path.lexists(p):
            ap.error(f"output file {p} already exists; delete it or choose another name")
    if len({p.resolve() for p in outs}) < len(outs):
        ap.error("output files collide: " + ", ".join(map(str, outs)))
    if a.embedding and sidecar_path(a.embedding).exists():
        meta = json.load(open(sidecar_path(a.embedding)))
        if not a.name and not a.benchmark:
            a.name, a.benchmark = meta.get("name"), meta.get("benchmark")
            if a.pool == "auto" and meta.get("pool") in ("flagpool", "random"):
                a.pool = meta["pool"]
            pipeline.log(f"program identity from {sidecar_path(a.embedding)}: name={a.name} benchmark={a.benchmark} "
                         f"pool={a.pool}")
        if a.variant is None and meta.get("run") is not None:
            if type(meta["run"]) is not int:
                ap.error(f"{sidecar_path(a.embedding)}: run must be an integer 0-4, got {meta['run']!r}")
            a.variant = meta["run"]
            pipeline.log(f"run {a.variant} from {sidecar_path(a.embedding)}")
        if a.search_pool is None and meta.get("search_pool") is not None:
            if type(meta["search_pool"]) is not int:
                ap.error(f"{sidecar_path(a.embedding)}: search_pool must be a positive integer, got "
                         f"{meta['search_pool']!r}")
            a.search_pool = meta["search_pool"]
            pipeline.log(f"search budget {a.search_pool} from {sidecar_path(a.embedding)}")
    if a.variant is None:
        a.variant = 0
    if a.search_pool is None:
        a.search_pool = 2000
    # the run and the budget may come from the settings file: check the values actually used
    if isinstance(a.variant, bool) or a.variant not in range(5):
        ap.error(f"run must be one of 0-4, got {a.variant!r}")
    if isinstance(a.search_pool, bool) or a.search_pool < 1:
        ap.error(f"search budget must be a positive integer, got {a.search_pool!r}")
    if a.benchmark and not a.embedding:
        names = [b["name"] for b in json.load(open(pipeline.ROOT / "data/benchmarks/registry_91.json"))["benchmarks"]]
        if a.benchmark not in names:
            ap.error(f"{a.benchmark} is not a packaged benchmark (data/benchmarks/registry_91.json)")
        try:
            pipeline.tus_for_benchmark(a.benchmark)
        except FileNotFoundError as e:
            ap.error(str(e))
    name = a.name or a.benchmark or (Path(a.sources[0]).stem if a.sources else Path(a.embedding).stem)
    t0 = time.time()

    # ---- embedding
    if a.embedding:
        emb = np.load(a.embedding).astype(np.float32)
        check_embedding(emb, a.embedding)
    else:
        tus = pipeline.tus_for_benchmark(a.benchmark) if a.benchmark else \
            pipeline.tus_for_files(a.sources, shlex.split(a.cflags), a.std)
        dt = getattr(torch, a.qwen_dtype) if a.qwen_dtype else None
        pipeline.log(f"encoding {len(tus)} translation unit(s) on {a.device} with clang={a.clang}")
        emb = pipeline.encode_program(tus, device=a.device, qwen_dtype=dt)
        check_embedding(emb, "computed embedding")

    # ---- distillation pool (a FlagPool pool is looked up by --benchmark if given, else by the program name)
    space = ActionSpace.load(ROOT / "data/flags/action_space_gcc14.json")
    use_fp = a.pool == "flagpool" or (a.pool == "auto" and a.benchmark)
    if use_fp:
        key = a.benchmark or name
        P = pools.flagpool(ROOT / "data/flagpool/flagpool_gcc14.npz", space)
        if key not in P["programs"]: sys.exit(f"{key} is not a FlagPool program; use --pool random")
        pool_x = P["x"][P["programs"].index(key)]
        pipeline.log("distillation pool: FlagPool configurations of", key)
    else:
        pool_x = pools.random_pool(space, name)
        pipeline.log("distillation pool: 2,000 dense random configurations (p_flip = 0.5, seed 0:" + name + ")")
    if a.save_embedding:
        with open(npy_path(a.save_embedding), "xb") as f:
            np.save(f, emb)
        with open(sidecar_path(a.save_embedding), "x") as f:
            json.dump(dict(name=name, benchmark=a.benchmark, pool="flagpool" if use_fp else "random", run=a.variant,
                           search_pool=a.search_pool), f, indent=1)

    res = pipeline.predict(emb, name, variant=a.variant, device=a.device, pool_x=pool_x,
                           search=not a.first_only, n_pool=a.search_pool)
    print()
    print(f"Clew (--run {a.variant}, the paper's run {a.variant + 1}) for {name}   [{time.time() - t0:.1f}s]   "
          f"build each with: gcc -Oz <flags>")
    print("first configuration:", " ".join(res["flags"][0][1]) or "(none: -Oz)")
    if not a.first_only:
        print(f"candidate list ({len(res['flags'])} entries, build in this order):")
        for i, (tag, f) in enumerate(res["flags"], start=1):
            print(f"  {i:2d} {tag:15s} [{len(f):3d} flags changed] {' '.join(f)}")
        if len(res["flags"]) < 20:
            print(f"note: the model-guided search gave {len(res['flags']) - 2} distinct end points, fewer than 18, "
                  f"so the list has {len(res['flags'])} entries")
    if a.json:
        out = dict(name=name, run=a.variant, first=res["flags"][0][1],
                   candidates=[dict(slot=i, source=t, flags=f) for i, (t, f) in enumerate(res["flags"], start=1)],
                   first_bits=res["first"].tolist())
        with open(a.json, "x") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
