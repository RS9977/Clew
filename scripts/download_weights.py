#!/usr/bin/env python3
"""Download Clew's trained weights (safetensors + config JSON) from the Hugging Face model repo RS9977/Clew.

  python scripts/download_weights.py [--dir weights] [--revision main]

Writes <dir>/cost_model/seed{0..4}.*, <dir>/encoder/encoder_adapters.* (2.6 GB) and <dir>/prior/hier_prior_code.*.
The default <dir> is weights/ in this repository, where predict.py and smoke_test.py look; elsewhere, pass --weights DIR to them or set
CLEW_WEIGHTS=DIR.  An HF_TOKEN in the environment, if set, is passed to Hugging Face.
The base model Qwen/Qwen2.5-Coder-1.5B is not part of this download; transformers fetches it on first use.
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_ID = "RS9977/Clew"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "weights"), help="target directory (default: <repo>/weights)")
    ap.add_argument("--revision", default=None, help="branch, tag or commit of the Hugging Face repo (default: main)")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo_id=REPO_ID, repo_type="model", revision=a.revision, local_dir=a.dir,
                             allow_patterns=["cost_model/*", "encoder/*", "prior/*"],
                             token=os.environ.get("HF_TOKEN") or None)
    print(f"Clew weights from {REPO_ID} in {path}")


if __name__ == "__main__":
    main()
