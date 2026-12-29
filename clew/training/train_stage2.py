"""Stage 2 of the Clew cost-model training: continue training each stage-1 member on the same labeled data for 30
epochs (AdamW lr 5e-5, cosine annealing per epoch), with the same bootstrap resample and weighted loss.  The
checkpoint kept is the epoch with the lowest mean validation `code` loss over the validation programs; epoch 0 (the
stage-1 weights) can be selected.  This stage produced the released cost models seed{0-4}.

Data paths are repo-relative: data/labels and data/embeddings (not included in this release).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch

from clew.flags import ActionSpace
from clew.cost_model import MultiHeadCostModelV3
from .multihead_data import (build_master_table, check_against_space, check_code_labels, check_embedding_split,
                             check_embeddings, check_finite_loss)
from .ensemble import bootstrap_resample_programs
from .train_variant import LOSS_WEIGHTS, METRICS, per_head_losses, combine_losses_weighted
from .train_variant import _rel_src

_REPO = Path(__file__).resolve().parents[2]
# Data paths (scripts/train.py overrides them from configs/train.json).
SPACE_PATH = _REPO / 'data/flags/action_space_gcc14.json'
LABELS_DIR = str(_REPO / 'data/labels')
SPLIT_MANIFEST = _REPO / 'data/labels/split_manifest_train_val.json'
TRAIN_EMBED = _REPO / 'data/embeddings/train_4608.npz'
VAL_EMBED = _REPO / 'data/embeddings/val_4608.npz'

FT_EPOCHS = 30
FT_LR = 5e-5


def load_table():
    """The labeled training table (all metrics)."""
    mt = build_master_table('gcc14', METRICS, LABELS_DIR)
    print(f"[stage2] training table: {len(mt.X)} rows", flush=True)
    return mt


def finetune_member(member, mt, dev, stage1_path, save_path,
                    FT_EPOCHS=FT_EPOCHS, FT_LR=FT_LR, max_train_progs=0, max_val_progs=0):
    torch.manual_seed(2000 + member)
    np.random.seed(2000 + member)
    space = ActionSpace.load(SPACE_PATH)
    check_against_space(mt, space.dims)

    ck = torch.load(stage1_path, map_location='cpu', weights_only=True)
    # stage 2 continues the same member, on the same bootstrap resample, heads and flags
    for key, want in (("member", member), ("bootstrap_seed", member), ("metrics", METRICS),
                      ("flags", space.feature_names())):
        if ck.get(key) != want:
            raise ValueError(f"{stage1_path} is not a stage-1 checkpoint of member {member}: {key!r} is missing or "
                             f"does not match")
    arch = ck["arch"]
    model = MultiHeadCostModelV3(
        prog_dim=4608, dims=space.dims, metrics=ck["metrics"],
        d_model=arch["d_model"], n_layers=arch["layers"], n_heads=arch["heads"],
        n_shared_layers=arch["n_shared_layers"],
    ).to(dev)
    model.load_state_dict(ck["cost_model"])
    print(f"[m{member}] loaded stage-1 checkpoint {stage1_path}, continuing", flush=True)

    manifest = json.load(open(SPLIT_MANIFEST))
    src_to_pidx = {s: i for i, s in enumerate(mt.prog_srcs)}
    train_prog_indices, val_prog_indices = [], []
    n_no_labels = 0
    for info in manifest.values():
        if info['src'] not in src_to_pidx:
            n_no_labels += 1
            continue
        pidx = src_to_pidx[info['src']]
        if info['split'] == 'train':
            train_prog_indices.append(pidx)
        elif info['split'] == 'val':
            val_prog_indices.append(pidx)

    train_resampled = bootstrap_resample_programs(train_prog_indices, member)
    if max_train_progs > 0:  # smoke tests only
        train_resampled = train_resampled[:max_train_progs]
    if max_val_progs > 0:  # smoke tests only
        val_prog_indices = val_prog_indices[:max_val_progs]
    check_code_labels(mt, train_resampled, val_prog_indices)

    train_embed = np.load(TRAIN_EMBED, allow_pickle=False)  # no Python objects: srcs must be a fixed-width string array
    val_embed = np.load(VAL_EMBED, allow_pickle=False)
    check_embeddings(train_embed['embeddings'], train_embed['srcs'], "training")
    check_embeddings(val_embed['embeddings'], val_embed['srcs'], "validation")
    check_embedding_split([_rel_src(s) for s in train_embed['srcs']], [_rel_src(s) for s in val_embed['srcs']],
                          manifest, mt.prog_srcs)
    embed_lookup = {_rel_src(s): e for s, e in zip(train_embed['srcs'], train_embed['embeddings'])}
    embed_lookup.update({_rel_src(s): e for s, e in zip(val_embed['srcs'], val_embed['embeddings'])})
    print(f"[m{member}] manifest: {len(manifest)} entries, {n_no_labels} without labels; using "
          f"{len(set(train_resampled))} train and {len(val_prog_indices)} val programs", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=FT_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FT_EPOCHS)

    X_t = torch.from_numpy(mt.X).float().to(dev)
    Y_t = torch.from_numpy(mt.Y).float().to(dev)
    M_t = torch.from_numpy(mt.Mask).bool().to(dev)

    def dev_val_code_loss():
        model.eval()
        losses = []
        with torch.no_grad():
            for pidx in val_prog_indices:
                src = mt.prog_srcs[pidx]
                rows = np.where(mt.prog_id == pidx)[0]
                emb = torch.tensor(embed_lookup[src].astype(np.float32), device=dev).unsqueeze(0).expand(len(rows), -1)
                preds = model.all_heads(emb, X_t[rows])
                l = per_head_losses(preds, Y_t[rows], M_t[rows], mt.sigma_log, METRICS, delta=1.0)
                if 'code' in l:
                    losses.append(float(l['code'].item()))
        return check_finite_loss(np.mean(losses), "the validation code loss")

    # Evaluate the loaded stage-1 checkpoint before the epoch loop, so epoch 0 can be selected.
    best_val = dev_val_code_loss()
    best_state = copy.deepcopy({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    print(f"[m{member}] epoch 0 (stage-1 weights) val_code={best_val:.6f}", flush=True)

    for epoch in range(FT_EPOCHS):
        model.train()
        shuffled = np.random.permutation(train_resampled)
        for pidx in shuffled:
            src = mt.prog_srcs[pidx]
            rows = np.where(mt.prog_id == pidx)[0]
            emb = torch.tensor(embed_lookup[src].astype(np.float32), device=dev).unsqueeze(0).expand(len(rows), -1)
            preds = model.all_heads(emb, X_t[rows])
            head_losses = per_head_losses(preds, Y_t[rows], M_t[rows], mt.sigma_log, METRICS, delta=1.0)
            loss = combine_losses_weighted(head_losses, LOSS_WEIGHTS)
            check_finite_loss(loss.item(), f"a training loss in epoch {epoch + 1}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            opt.step()
        sched.step()

        val_loss = dev_val_code_loss()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"[m{member}] epoch {epoch+1}/{FT_EPOCHS} val_code={val_loss:.6f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cost_model": best_state, "metrics": METRICS, "arch": arch, "flags": space.feature_names()}, save_path)
    summary = {"member": member, "best_val_code_loss": float(best_val),
               "ft_epochs": FT_EPOCHS, "ft_lr": FT_LR}
    json.dump(summary, open(save_path.with_name(save_path.stem + "_summary.json"), "w"), indent=2)
    print(f"[m{member}] done: best_val_code_loss={best_val:.6f}", flush=True)
    return summary


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Stage 2 of the Clew cost-model training")
    ap.add_argument("--member", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stage1", required=True, help="stage-1 checkpoint (member{m}.pt)")
    ap.add_argument("--save", required=True, help="output checkpoint (seed{m}.pt)")
    ap.add_argument("--epochs", type=int, default=FT_EPOCHS)
    ap.add_argument("--lr", type=float, default=FT_LR)
    ap.add_argument("--max-train-progs", type=int, default=0, help="smoke tests only; 0 = all")
    ap.add_argument("--max-val-progs", type=int, default=0, help="smoke tests only; 0 = all")
    a = ap.parse_args(argv)

    mt = load_table()
    return finetune_member(a.member, mt, torch.device(a.device), a.stage1, a.save,
                           FT_EPOCHS=a.epochs, FT_LR=a.lr,
                           max_train_progs=a.max_train_progs, max_val_progs=a.max_val_progs)
