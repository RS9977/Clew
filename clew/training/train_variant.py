"""Stage 1 of the Clew cost-model training: train one member of the multi-head cost-model ensemble on frozen program
embeddings (4608-d) and the labeled configurations of the training programs.

Loss: per-metric masked Huber loss in log space, combined with fixed weights (eight jointly weighted metrics share one
unit of weight; compile_cpu_s and n_div get one unit each).  Each member trains on its own bootstrap resample of the
training programs; the checkpoint kept is the epoch with the lowest weighted validation loss.  Recipe of the released
models: bootstrap seed m for member m, 100 epochs (AdamW lr 3e-4, 5% warm-up + cosine per step, grad clip 1.0).
Run it with scripts/train.py, which passes the settings of configs/train.json.
"Member" is one of the five trained cost models; member m (seed{m}) is the paper's f_{m+1}. At inference,
`predict.py --run k` (the paper's run k+1) picks model k for the searches.

Data paths are repo-relative: data/labels and data/embeddings (not included in this release).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .ensemble import bootstrap_resample_programs
from clew.flags import ActionSpace
from clew.cost_model import MultiHeadCostModelV3
from .multihead_data import (build_master_table, check_against_space, check_code_labels, check_embedding_split,
                             check_embeddings, check_finite_loss)

_REPO = Path(__file__).resolve().parents[2]
_SRC_KEY = re.compile(r'[^/]+/projects/')


def _rel_src(s) -> str:
    """Normalise an embedding source path to the repo-relative '<data root>/projects/...' key used by the labels and
    the split manifest (the embedding files may store absolute paths): the path from the directory that holds
    projects/ onward."""
    s = str(s)
    m = _SRC_KEY.search(s)
    return s[m.start():] if m and m.start() > 0 else s

METRICS = [
    'alloc', 'berkeley_text', 'code', 'compile_cpu_s', 'compile_wall_s',
    'n_branch', 'n_div', 'n_insn', 'n_mem', 'w_count'
]

# Loss weights: these eight jointly weighted metrics share one unit; compile_cpu_s and n_div get one unit each.
SHARED_WEIGHT_METRICS = ['alloc', 'berkeley_text', 'code', 'compile_wall_s', 'n_branch', 'n_insn', 'n_mem', 'w_count']
LOSS_WEIGHTS = {m: 1.0 / len(SHARED_WEIGHT_METRICS) if m in SHARED_WEIGHT_METRICS else 1.0 for m in METRICS}


def per_head_losses(
    predictions: dict[str, torch.Tensor],
    targets: torch.Tensor,
    mask: torch.Tensor,
    sigmas_log: dict[str, float],
    metrics: list[str],
    delta: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Per-metric masked Huber loss (log-space, sigma-normalized), as a dict of scalars
    (still attached to the graph). Rows with zero coverage are omitted."""
    losses = {}
    for metric_idx, metric in enumerate(metrics):
        if metric not in predictions:
            continue
        pred_m = predictions[metric]
        target_m = targets[:, metric_idx]
        mask_m = mask[:, metric_idx]
        n_present = mask_m.sum().item()
        if n_present == 0:
            continue
        pred_present = pred_m[mask_m]
        target_present = target_m[mask_m]
        target_present = torch.clamp(target_present, min=1e-6)
        log_target_present = torch.log(target_present)
        sigma_log_m = sigmas_log.get(metric, 1.0)
        residual = (pred_present - log_target_present) / sigma_log_m
        loss_m = F.huber_loss(residual, torch.zeros_like(residual), delta=delta, reduction="mean")
        losses[metric] = loss_m
    return losses


def combine_losses_weighted(head_losses: dict[str, torch.Tensor], lambdas: dict[str, float]) -> torch.Tensor:
    num = sum(lambdas.get(m, 1.0) * l for m, l in head_losses.items())
    denom = sum(lambdas.get(m, 1.0) for m in head_losses)
    return num / denom


def train_one_member(args, dev: torch.device) -> dict:
    torch.manual_seed(args.seed + args.member)
    np.random.seed(args.seed + args.member)

    metrics = METRICS

    mt = build_master_table(args.compiler, metrics, args.labels_dir)
    space = ActionSpace.load(Path(args.space))
    check_against_space(mt, space.dims)
    src_to_prog_idx = {src: i for i, src in enumerate(mt.prog_srcs)}

    manifest = json.load(open(args.split_manifest))
    train_prog_indices, val_prog_indices = [], []
    n_no_labels = 0
    for info in manifest.values():
        src = info["src"]
        if src not in src_to_prog_idx:
            n_no_labels += 1
            continue
        prog_idx = src_to_prog_idx[src]
        if info["split"] == "train":
            train_prog_indices.append(prog_idx)
        elif info["split"] == "val":
            val_prog_indices.append(prog_idx)

    # Bootstrap resample of the training programs, one per member.
    train_prog_indices = bootstrap_resample_programs(train_prog_indices, args.bootstrap_seed)
    print(f"[member {args.member}] bootstrap resampled to {len(train_prog_indices)} "
          f"train programs (seed={args.bootstrap_seed}, {len(set(train_prog_indices))} unique)", flush=True)
    if args.max_train_progs > 0:  # smoke tests only
        train_prog_indices = train_prog_indices[:args.max_train_progs]
    if args.max_val_progs > 0:  # smoke tests only
        val_prog_indices = val_prog_indices[:args.max_val_progs]
    check_code_labels(mt, train_prog_indices, val_prog_indices)

    train_embed_data = np.load(args.train_embed, allow_pickle=False)
    train_embeddings_arr = train_embed_data["embeddings"].astype(np.float32)
    train_srcs_exported = [_rel_src(s) for s in train_embed_data["srcs"]]
    val_embed_data = np.load(args.val_embed, allow_pickle=False)
    val_embeddings_arr = val_embed_data["embeddings"].astype(np.float32)
    val_srcs_exported = [_rel_src(s) for s in val_embed_data["srcs"]]
    check_embeddings(train_embed_data["embeddings"], train_srcs_exported, "training")
    check_embeddings(val_embed_data["embeddings"], val_srcs_exported, "validation")
    check_embedding_split(train_srcs_exported, val_srcs_exported, manifest, mt.prog_srcs)
    embed_of = dict(zip(train_srcs_exported, train_embeddings_arr))
    embed_of.update(zip(val_srcs_exported, val_embeddings_arr))
    print(f"[member {args.member}] manifest: {len(manifest)} entries, {n_no_labels} without labels; using "
          f"{len(set(train_prog_indices))} train and {len(val_prog_indices)} val programs", flush=True)

    model = MultiHeadCostModelV3(
        prog_dim=4608, dims=space.dims, metrics=metrics,
        d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
        n_shared_layers=args.n_shared_layers,
    ).to(dev)

    optimizer_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(optimizer_params, lr=args.lr)
    sched = None
    if args.lr_schedule == "cosine":
        total_steps = args.epochs * len(train_prog_indices)
        warmup_steps = max(1, int(0.05 * total_steps))
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    X_tensor = torch.from_numpy(mt.X).float().to(dev)
    Y_tensor = torch.from_numpy(mt.Y).float().to(dev)
    Mask_tensor = torch.from_numpy(mt.Mask).bool().to(dev)

    def head_losses_of(prog_idx):
        """Per-head losses of the model over all labeled configurations of one program."""
        rows = np.where(mt.prog_id == prog_idx)[0]
        emb = torch.tensor(embed_of[mt.prog_srcs[prog_idx]], device=dev, dtype=torch.float32).unsqueeze(0)
        preds = model.all_heads(emb.expand(len(rows), -1), X_tensor[rows])
        return per_head_losses(preds, Y_tensor[rows], Mask_tensor[rows], mt.sigma_log, metrics, delta=args.huber_delta)

    best_val_loss = float("inf")
    best_state_dict = None
    best_epoch = -1
    best_per_metric_val = None

    for epoch in range(args.epochs):
        model.train()
        shuffled = np.random.permutation(train_prog_indices)
        epoch_loss, n_batches = 0.0, 0

        for prog_idx in shuffled:
            total_loss = combine_losses_weighted(head_losses_of(prog_idx), LOSS_WEIGHTS)
            step_loss = check_finite_loss(total_loss.item(), f"a training loss in epoch {epoch + 1}")
            optimizer.zero_grad()
            total_loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(optimizer_params, max_norm=args.grad_clip)
            optimizer.step()
            if sched is not None:
                sched.step()

            epoch_loss += step_loss
            n_batches += 1

        train_loss = check_finite_loss(epoch_loss / n_batches, f"the training loss of epoch {epoch + 1}")

        # Validation
        model.eval()
        val_loss_sum, n_val = 0.0, 0
        per_metric_val_sum: dict[str, float] = {m: 0.0 for m in metrics}
        per_metric_val_n: dict[str, int] = {m: 0 for m in metrics}
        with torch.no_grad():
            for prog_idx in val_prog_indices:
                head_losses = head_losses_of(prog_idx)
                total = combine_losses_weighted(head_losses, LOSS_WEIGHTS)
                val_loss_sum += float(total.item())
                n_val += 1
                for m, l in head_losses.items():
                    per_metric_val_sum[m] += float(l.item())
                    per_metric_val_n[m] += 1

        val_loss = check_finite_loss(val_loss_sum / n_val, f"the validation loss of epoch {epoch + 1}")
        per_metric_val = {m: per_metric_val_sum[m] / per_metric_val_n[m] for m in metrics if per_metric_val_n[m] > 0}

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state_dict = copy.deepcopy({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            best_per_metric_val = dict(per_metric_val)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"[member {args.member} epoch {epoch+1:3d}/{args.epochs}] "
                  f"train_loss={train_loss:.6f} val_loss={val_loss:.6f}", flush=True)

        if args.early_stop_patience > 0 and epoch + 1 >= best_epoch + args.early_stop_patience and best_epoch >= 0:
            print(f"[early-stop] stopping at epoch {epoch+1}", flush=True)
            break

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    member_path = out_dir / f"member{args.member}.pt"
    torch.save({
        "cost_model": best_state_dict,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "best_per_metric_val": best_per_metric_val,
        "metrics": metrics,
        "flags": space.feature_names(),
        "member": args.member,
        "bootstrap_seed": args.bootstrap_seed,
        "arch": {"d_model": args.d_model, "layers": args.layers, "heads": args.heads, "n_shared_layers": args.n_shared_layers},
    }, member_path)
    print(f"[checkpoint] saved member {args.member} to {member_path} "
          f"(epoch {best_epoch}, val_loss={best_val_loss:.6f})", flush=True)

    summary = {
        "member": args.member,
        "bootstrap_seed": args.bootstrap_seed,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "best_per_metric_val": best_per_metric_val,
        "n_train_progs_resampled": len(train_prog_indices),
        "n_train_progs_unique": len(set(train_prog_indices)),
    }
    with open(out_dir / f"member{args.member}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def build_parser():
    ap = argparse.ArgumentParser(description="Stage 1 of the Clew cost-model training")
    ap.add_argument("--compiler", default="gcc14")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--member", type=int, required=True, help="ensemble member (cost model) index; we trained 0-4")
    ap.add_argument("--bootstrap-seed", type=int, required=True)
    ap.add_argument("--labels-dir", default=str(_REPO / "data/labels"))
    ap.add_argument("--split-manifest", default=str(_REPO / "data/labels/split_manifest_train_val.json"),
                     help="train/val split of the training programs (1,094 train / 193 val programs)")
    ap.add_argument("--space", default=str(_REPO / "data/flags/action_space_gcc14.json"))
    ap.add_argument("--train-embed", default=str(_REPO / "data/embeddings/train_4608.npz"),
                     help="frozen program embeddings of the training programs")
    ap.add_argument("--val-embed", default=str(_REPO / "data/embeddings/val_4608.npz"),
                     help="frozen program embeddings of the validation programs")
    ap.add_argument("--max-train-progs", type=int, default=0, help="smoke tests only; 0 = all")
    ap.add_argument("--max-val-progs", type=int, default=0, help="smoke tests only; 0 = all")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--n-shared-layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--lr-schedule", choices=["none", "cosine"], default="cosine")
    ap.add_argument("--early-stop-patience", type=int, default=0)
    ap.add_argument("--save-dir", required=True)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    dev = torch.device(args.device)
    return train_one_member(args, dev)
