#!/usr/bin/env python3
"""Smoke test: run Clew end to end on one packaged benchmark and check that the outputs are well formed.

  python scripts/smoke_test.py [--benchmark mibench-automotive-qsort] [--device cpu] [--clang /path/to/clang-22]
                               [--first-only] [--weights DIR]

Runs the predict.py route (clang -O0 IR -> Qwen2.5-Coder-1.5B + adapter heads -> embedding -> five cost models -> sign
rule -> independent and model-guided searches) and checks that the embedding is 4608-d and finite, that every entry is
a valid 115-flag state whose flag list round-trips, that the list has 20 entries (for the default benchmark; for another
benchmark, 3 to 20 entries, since the list is shorter when the model-guided search ends at fewer than 18 distinct
configurations), and that every search entry lies in the Hamming band [51, 64] to -Oz.  Exit code 0 iff all checks pass.
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np

DEFAULT_BENCHMARK = "mibench-automotive-qsort"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--clang", default=os.environ.get("CLEW_CLANG", "clang"))
    ap.add_argument("--first-only", action="store_true")
    ap.add_argument("--weights", default=None, help="weights directory (default: $CLEW_WEIGHTS, else ./weights)")
    a = ap.parse_args()
    from clew import pipeline, pools
    from clew import weights
    weights.set_weights_dir(a.weights)
    from clew.flags import ActionSpace, bits_from_cfg
    from clew.encoder import ir
    if os.sep in a.clang or (os.altsep and os.altsep in a.clang):
        # an explicit path: make it absolute, since clang runs inside each program's source folder
        a.clang = os.path.abspath(os.path.expanduser(a.clang))
    ir.CLANG = a.clang
    space = ActionSpace.load(ROOT / "data/flags/action_space_gcc14.json"); oz = bits_from_cfg(space, [])
    checks = []
    t = time.time()
    emb = pipeline.encode_program(pipeline.tus_for_benchmark(a.benchmark), device=a.device)
    checks.append(("embedding is 4608-d and finite", emb.shape == (4608,) and bool(np.isfinite(emb).all())))
    P = pools.flagpool(ROOT / "data/flagpool/flagpool_gcc14.npz", space)
    res = pipeline.predict(emb, a.benchmark, variant=0, device=a.device,
                           pool_x=P["x"][P["programs"].index(a.benchmark)], search=not a.first_only)
    X = np.stack([x for _, x in res["entries"]])
    checks.append(("entries are 115-bit flag states", X.shape[1] == 115 and set(np.unique(X).tolist()) <= {0, 1}))
    checks.append(("flag lists round-trip to the flag states",
                   all((bits_from_cfg(space, f) == x).all() for (_, f), (_, x) in zip(res["flags"], res["entries"]))))
    if not a.first_only:
        n = len(res["entries"])
        if a.benchmark == DEFAULT_BENCHMARK:
            checks.append(("candidate list has 20 entries", n == 20))
        else:
            checks.append((f"candidate list has 3 to 20 entries ({n})", 3 <= n <= 20))
            if n < 20:
                print(f"note: the model-guided search gave {n - 2} distinct end points, fewer than 18, so the list has "
                      f"{n} entries")
        h = (X[1:] != oz[None]).sum(1)
        checks.append(("search entries in Hamming band [51, 64]", bool(((h >= 51) & (h <= 64)).all())))
    for name, ok in checks:
        print(f"[{'ok' if ok else 'FAIL'}] {name}")
    print(f"first configuration changes {int((res['first'] != oz).sum())} flags; total {time.time() - t:.1f}s")
    ok = all(c for _, c in checks)
    print("SMOKE TEST", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
