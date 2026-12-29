#!/usr/bin/env python
"""Retrain one member of the Clew cost-model ensemble with the paper recipe.

  stage 1: clew/training/train_variant.py, 100 epochs
  stage 2: clew/training/train_stage2.py, 30 epochs   (produces seed{m}.pt)

The final checkpoint <out>/seed{m}.pt is a PyTorch checkpoint ({'cost_model': state_dict, 'metrics': [...10 heads],
'arch': {...}, 'flags': [...115 flags]}).  clew.cost_model.load_cost_model loads it directly.  To use it in place of
a released model, copy it to <weights dir>/cost_model/seed{m}.pt and remove the seed{m}.safetensors there (or copy it
there and convert it in place with
scripts/convert_to_safetensors.py --src weights --out weights --cost-models-only --members m).

usage:
  python scripts/train.py --member 0 --out runs/m0 [--device cuda:0] [--stage both|1|2]
                          [--epochs-stage1 100] [--epochs-stage2 30] [--config configs/train.json]
                          [--stage1-ckpt PATH]            # requires --stage 2: this member's stage-1 checkpoint
                          [--max-train-progs N --max-val-progs N]   # smoke tests only (0 = all programs)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from clew.training import train_variant as s1  # noqa: E402
from clew.training import train_stage2 as s2  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--member", type=int, required=True, help="ensemble member / seed (we trained members 0-4)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stage", choices=["both", "1", "2"], default="both")
    ap.add_argument("--config", default=str(REPO / "configs/train.json"))
    ap.add_argument("--epochs-stage1", type=int, default=None, help="default from config (100)")
    ap.add_argument("--epochs-stage2", type=int, default=None, help="default from config (30)")
    ap.add_argument("--stage1-ckpt", default=None, help="stage-1 checkpoint; requires --stage 2 (default <out>/stage1/member{m}.pt)")
    ap.add_argument("--max-train-progs", type=int, default=0, help="smoke tests only; 0 = all (as we trained)")
    ap.add_argument("--max-val-progs", type=int, default=0, help="smoke tests only; 0 = all (as we trained)")
    a = ap.parse_args(argv)
    if a.stage1_ckpt and a.stage != "2":
        ap.error("--stage1-ckpt is only used with --stage 2 (stage 1 always writes <out>/stage1/member{m}.pt)")

    cfg = json.load(open(a.config))
    c1, c2, d = cfg["stage1"], cfg["stage2"], cfg["data"]
    epochs1 = c1["epochs"] if a.epochs_stage1 is None else a.epochs_stage1
    epochs2 = c2["epochs"] if a.epochs_stage2 is None else a.epochs_stage2
    for stage, n in ((1, epochs1), (2, epochs2)):
        if type(n) is not int or n < 1:
            ap.error(f"the number of stage-{stage} epochs must be a positive integer, got {n!r}")
    p = lambda rel: str((REPO / rel).resolve())  # noqa: E731
    m, out = a.member, Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stage1_ckpt = Path(a.stage1_ckpt) if a.stage1_ckpt else out / "stage1" / f"member{m}.pt"
    final = out / f"seed{m}.pt"
    timing = {}

    if a.stage in ("both", "1"):
        argv1 = [
            "--member", str(m), "--bootstrap-seed", str(m), "--seed", str(c1["seed"]),
            "--epochs", str(epochs1),
            "--lr", str(c1["lr"]), "--lr-schedule", c1["lr_schedule"],
            "--d-model", str(c1["d_model"]), "--layers", str(c1["layers"]), "--heads", str(c1["heads"]),
            "--n-shared-layers", str(c1["n_shared_layers"]), "--huber-delta", str(c1["huber_delta"]),
            "--grad-clip", str(c1["grad_clip"]), "--early-stop-patience", str(c1["early_stop_patience"]),
            "--labels-dir", p(d["labels_dir"]), "--split-manifest", p(d["split_manifest"]), "--space", p(d["space"]),
            "--train-embed", p(d["train_embed"]), "--val-embed", p(d["val_embed"]),
            "--device", a.device, "--save-dir", str(stage1_ckpt.parent),
            "--max-train-progs", str(a.max_train_progs), "--max-val-progs", str(a.max_val_progs),
        ]
        print(f"[train] stage 1: train_variant {' '.join(argv1)}", flush=True)
        t0 = time.time()
        s1.main(argv1)
        timing["stage1_s"] = time.time() - t0

    if a.stage in ("both", "2"):
        # the stage-2 module reads its data paths from module constants
        s2.LABELS_DIR = p(d["labels_dir"])
        s2.SPLIT_MANIFEST = Path(p(d["split_manifest"]))
        s2.SPACE_PATH = Path(p(d["space"]))
        s2.TRAIN_EMBED = Path(p(d["train_embed"]))
        s2.VAL_EMBED = Path(p(d["val_embed"]))
        argv2 = [
            "--member", str(m), "--device", a.device, "--stage1", str(stage1_ckpt), "--save", str(final),
            "--epochs", str(epochs2), "--lr", str(c2["lr"]),
            "--max-train-progs", str(a.max_train_progs), "--max-val-progs", str(a.max_val_progs),
        ]
        print(f"[train] stage 2: train_stage2 {' '.join(argv2)}", flush=True)
        t0 = time.time()
        s2.main(argv2)
        timing["stage2_s"] = time.time() - t0

    json.dump(dict(member=m, device=a.device, stage=a.stage, config=a.config, timing=timing,
                   epochs_stage1=epochs1, epochs_stage2=epochs2,
                   max_train_progs=a.max_train_progs, max_val_progs=a.max_val_progs),
              open(out / "train_run.json", "w"), indent=2)
    print(f"[train] done: {final if a.stage != '1' else stage1_ckpt}  timing={timing}", flush=True)


if __name__ == "__main__":
    main()
