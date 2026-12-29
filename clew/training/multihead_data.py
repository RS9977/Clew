"""Data pipeline for multi-head training.

Builds a master row table where:
- X, prog_id, prog_srcs come from the union of all metric program sets
- Y and Mask are per-metric, with Mask indicating which (program, metric) pairs have labels
- sigma and sigma_log are stored per metric; sigma_log (the scale of the training loss) is the standard deviation of
  log(y_rel) over every row of the label file in labels_dir, computed before the train/val split manifest is applied
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np



@dataclass
class MasterTable:
    """Union row table for multi-head training."""

    X: np.ndarray  # [N_rows, cfg_dim] float32
    prog_id: np.ndarray  # [N_rows] int64 - index into prog_srcs
    prog_srcs: list[str]  # [N_progs] - the union program list
    Y: np.ndarray  # [N_rows, n_metrics] float32 - per-metric y_rel, 0.0 where absent
    Mask: np.ndarray  # [N_rows, n_metrics] bool - True where (prog, metric) pair has a label
    sigma: dict[str, float]  # per-metric std(y_rel) from label files
    sigma_log: dict[str, float]  # per-metric std(log y_rel) from label files
    metrics: list[str]  # metric names in order
    coverage: dict[str, dict]  # per-metric coverage stats
    feature_names: Optional[list[str]] = None  # configuration column names of the first metric's file, if stored
    metric_feature_names: Optional[dict[str, list[str]]] = None  # configuration column names of each metric's file


def build_master_table(compiler: str, metrics: list[str], labels_dir: str) -> MasterTable:
    """Build the union row table from per-metric label files.

    All metrics must be subsets of the first metric's program set.

    Args:
        compiler: 'gcc14'
        metrics: List of metric names
        labels_dir: Path to labels directory (contains gcc14_*.npz)

    Returns:
        MasterTable with union X, per-metric Y/Mask, and coverage stats
    """
    labels_dir = Path(labels_dir)

    # Load all metric files
    metric_data = {}
    for metric in metrics:
        fname = labels_dir / f'{compiler}_{metric}.npz'
        if not fname.exists():
            raise FileNotFoundError(f"Label file not found: {fname}")
        # no Python objects: source keys and feature names must be fixed-width string arrays
        data = np.load(fname, allow_pickle=False)
        X_raw = data['X']
        if X_raw.ndim != 2:
            raise ValueError(f"{fname}: X must be a 2-d array (one row per configuration), got shape {X_raw.shape}")
        if 'feature_names' in data.files:
            n_flags = len(data['feature_names'])
            n_packed = (n_flags + 7) // 8
            if X_raw.shape[1] == n_flags:
                pass  # one 0/1 column per flag
            elif X_raw.dtype == np.uint8 and X_raw.shape[1] == n_packed:
                # the label tables store the 0/1 configuration bits with np.packbits
                X_raw = np.unpackbits(X_raw, axis=-1)[:, :n_flags]
            else:
                raise ValueError(f"{fname}: X has {X_raw.shape[1]} columns of dtype {X_raw.dtype}; expected {n_flags} "
                                 f"columns (one per flag) or {n_packed} uint8 columns (np.packbits)")
        check_label_file(fname, X_raw, data['prog_id'], data['prog_srcs'], data['y_rel'])
        metric_data[metric] = {
            'X': X_raw.astype(np.float32),
            'prog_id': data['prog_id'].astype(np.int64),
            'prog_srcs': list(data['prog_srcs']),
            'y_rel': data['y_rel'].astype(np.float32),
            'sigma': float(data['sigma']),
            'feature_names': [str(f) for f in data['feature_names']] if 'feature_names' in data.files else None,
        }

    # Verify the first metric is the base (largest program set)
    base_metric = metrics[0]
    base_data = metric_data[base_metric]
    base_prog_srcs = set(base_data['prog_srcs'])
    base_X = base_data['X']
    base_prog_id = base_data['prog_id']
    n_rows_base = len(base_X)
    n_progs_base = len(base_data['prog_srcs'])

    print(f"Base metric '{base_metric}': {n_progs_base} programs, {n_rows_base} rows")

    # Verify all other metrics are subsets of base
    for metric in metrics[1:]:
        data = metric_data[metric]
        prog_set = set(data['prog_srcs'])
        if not prog_set.issubset(base_prog_srcs):
            missing = prog_set - base_prog_srcs
            raise ValueError(
                f"Metric '{metric}' has programs not in '{base_metric}': {missing}"
            )
        print(f"  '{metric}': {len(prog_set)} programs ⊆ base")

    # Per-program row-block verification: for each metric and each program,
    # assert that the row block's X is bit-identical to the base's row block for that program
    print(f"\nVerifying per-program row-block alignment...")
    base_rows_per_prog = {}
    for i, prog_id in enumerate(base_prog_id):
        if prog_id not in base_rows_per_prog:
            base_rows_per_prog[prog_id] = []
        base_rows_per_prog[prog_id].append(i)

    for metric in metrics[1:]:
        data = metric_data[metric]
        prog_srcs_m = data['prog_srcs']
        prog_id_m = data['prog_id']

        # Build prog_id -> row_indices for this metric
        rows_per_prog_m = {}
        for i, pid in enumerate(prog_id_m):
            if pid not in rows_per_prog_m:
                rows_per_prog_m[pid] = []
            rows_per_prog_m[pid].append(i)

        # For each program in this metric, verify X is identical
        for prog_idx in range(len(prog_srcs_m)):
            prog_name = prog_srcs_m[prog_idx]

            # Find this program in the base
            base_prog_idx = base_data['prog_srcs'].index(prog_name)

            base_rows = base_rows_per_prog[base_prog_idx]
            metric_rows = rows_per_prog_m[prog_idx]

            if len(base_rows) != len(metric_rows):
                raise ValueError(
                    f"Metric '{metric}', program {prog_name}: "
                    f"row count mismatch (base {len(base_rows)} vs {len(metric_rows)})"
                )

            # Check X is identical
            base_X_block = base_X[base_rows]
            metric_X_block = data['X'][metric_rows]

            if not np.array_equal(base_X_block, metric_X_block):
                raise ValueError(
                    f"Metric '{metric}', program {prog_name}: "
                    f"X block mismatch (row blocks are not bit-identical)"
                )

    print(f"✓ All {len(metrics)-1} metrics verified as subsets with identical row blocks\n")

    # Build the master table: use base X/prog_id/prog_srcs, add per-metric Y/Mask
    n_metrics = len(metrics)
    Y = np.zeros((n_rows_base, n_metrics), dtype=np.float32)
    Mask = np.zeros((n_rows_base, n_metrics), dtype=bool)

    sigma = {}
    sigma_log = {}
    coverage = {}

    for metric_idx, metric in enumerate(metrics):
        data = metric_data[metric]
        sigma[metric] = data['sigma']

        # Compute sigma_log
        y_rel_metric = data['y_rel']
        y_log_rel = np.log(np.clip(y_rel_metric, 1e-6, None))
        # The training loss divides by sigma_log.  Compare the values themselves: rounding can give a constant metric a
        # tiny positive standard deviation.
        if y_log_rel.size == 0 or y_log_rel.min() == y_log_rel.max():
            raise ValueError(f"metric '{metric}': log(y_rel) is empty or constant over its label file; the training "
                             f"loss is scaled by its standard deviation, which must be positive")
        sigma_log[metric] = float(np.std(y_log_rel))

        # Map this metric's rows into the master table
        prog_srcs_m = data['prog_srcs']
        y_rel_m = data['y_rel']
        prog_id_m = data['prog_id']

        # Build prog_id -> row_indices for this metric
        rows_per_prog_m = {}
        for i, pid in enumerate(prog_id_m):
            if pid not in rows_per_prog_m:
                rows_per_prog_m[pid] = []
            rows_per_prog_m[pid].append(i)

        # Build a mapping from prog_name to prog_idx in metric's numbering
        prog_name_to_idx_m = {name: idx for idx, name in enumerate(prog_srcs_m)}

        # For each program in the metric, find its rows in the base and fill in Y/Mask
        for base_prog_idx, base_prog_name in enumerate(base_data['prog_srcs']):
            if base_prog_name in prog_name_to_idx_m:
                # This program is in the metric
                metric_prog_idx = prog_name_to_idx_m[base_prog_name]

                # Find rows for this program in both base and metric
                base_rows_for_prog = base_rows_per_prog[base_prog_idx]
                rows_for_prog_m = rows_per_prog_m[metric_prog_idx]

                # Fill Y and Mask
                for row_idx, metric_row_idx in zip(base_rows_for_prog, rows_for_prog_m):
                    Y[row_idx, metric_idx] = y_rel_m[metric_row_idx]
                    Mask[row_idx, metric_idx] = True

        # Coverage stats
        unique_progs_with_metric = len(prog_srcs_m)
        n_rows_with_metric = np.sum(Mask[:, metric_idx])

        coverage[metric] = {
            'n_progs': unique_progs_with_metric,
            'n_rows': int(n_rows_with_metric),
            'coverage_frac': float(unique_progs_with_metric / n_progs_base),
            'sigma': sigma[metric],
            'sigma_log': sigma_log[metric],
        }

        print(f"{metric:20s}: {unique_progs_with_metric:4d} progs, {n_rows_with_metric:6d} rows, "
              f"{coverage[metric]['coverage_frac']*100:5.1f}%")

    # Sanity check: Y should never be nonzero where Mask is False
    stray = (Y * ~Mask).sum()
    if stray > 1e-10:
        raise ValueError(f"Sanity check failed: Y nonzero where Mask is False (sum={stray})")

    print(f"\n✓ Master table built: {n_progs_base} programs, {n_rows_base} rows, {n_metrics} metrics")

    return MasterTable(
        X=base_X,
        prog_id=base_prog_id,
        prog_srcs=base_data['prog_srcs'],
        Y=Y,
        Mask=Mask,
        sigma=sigma,
        sigma_log=sigma_log,
        metrics=metrics,
        coverage=coverage,
        feature_names=base_data['feature_names'],
        metric_feature_names={m: metric_data[m]['feature_names'] for m in metrics
                              if metric_data[m]['feature_names'] is not None},
    )


def check_label_file(fname, X, prog_id, prog_srcs, y_rel) -> None:
    """Stop unless one label file is well formed: X a 2-D table of 0/1 configuration bits, prog_id and y_rel one entry
    per row of X, prog_id integer indices into prog_srcs with at least one row for every program, unique prog_srcs
    keys, and y_rel finite and not negative (values below 1e-6, such as zeros, are raised to 1e-6 before the
    logarithm)."""
    X, prog_id, y_rel = np.asarray(X), np.asarray(prog_id), np.asarray(y_rel)
    srcs = [str(s) for s in np.asarray(prog_srcs).reshape(-1)]
    if X.ndim != 2:
        raise ValueError(f"{fname}: X has shape {X.shape}; expected one row per labeled configuration")
    n = X.shape[0]
    if X.dtype == bool or np.issubdtype(X.dtype, np.number):
        bad = int(np.count_nonzero(~np.isin(X, (0, 1))))
    else:
        raise ValueError(f"{fname}: X has dtype {X.dtype}; expected 0/1 configuration bits")
    if bad:
        raise ValueError(f"{fname}: X has {bad} entries that are not 0 or 1 (the columns are 0/1 flag states)")
    if prog_id.shape != (n,) or y_rel.shape != (n,):
        raise ValueError(f"{fname}: prog_id has shape {prog_id.shape} and y_rel shape {y_rel.shape}; expected one "
                         f"entry per row of X ({n})")
    if not np.issubdtype(prog_id.dtype, np.integer):
        raise ValueError(f"{fname}: prog_id has dtype {prog_id.dtype}; expected integer program indices")
    if n and (prog_id.min() < 0 or prog_id.max() >= len(srcs)):
        raise ValueError(f"{fname}: prog_id has values outside 0..{len(srcs) - 1} (the indices of prog_srcs)")
    if len(set(srcs)) != len(srcs):
        dup = sorted({s for s in srcs if srcs.count(s) > 1})
        raise ValueError(f"{fname}: prog_srcs has {len(dup)} duplicate source key(s), for example {dup[0]!r}")
    no_rows = sorted(set(range(len(srcs))) - set(np.unique(prog_id).tolist()))
    if no_rows:
        raise ValueError(f"{fname}: {len(no_rows)} program(s) of prog_srcs have no rows, for example "
                         f"{srcs[no_rows[0]]!r}")
    if not np.issubdtype(y_rel.dtype, np.number) or np.issubdtype(y_rel.dtype, np.complexfloating):
        raise ValueError(f"{fname}: y_rel has dtype {y_rel.dtype}; expected real ratios")
    bad = int(np.count_nonzero(~np.isfinite(y_rel)))
    if bad:
        raise ValueError(f"{fname}: y_rel has {bad} non-finite entries (NaN or inf)")
    if n and y_rel.min() < 0:
        raise ValueError(f"{fname}: y_rel has {int(np.count_nonzero(y_rel < 0))} negative entries; it is the metric "
                         f"divided by its value at -Oz and cannot be negative")


def check_embeddings(emb, srcs, label: str, dim: int = 4608) -> None:
    """Stop unless an embedding file holds one finite dim-entry vector for each of its source keys."""
    emb = np.asarray(emb)
    if emb.ndim != 2 or emb.shape[1] != dim:
        raise ValueError(f"the {label} embedding file has embeddings of shape {emb.shape}; expected ({len(srcs)}, {dim})")
    if emb.shape[0] != len(srcs):
        raise ValueError(f"the {label} embedding file has {emb.shape[0]} embeddings and {len(srcs)} source keys")
    if not np.issubdtype(emb.dtype, np.floating):
        raise ValueError(f"the {label} embedding file has embeddings of dtype {emb.dtype}; expected floating point")
    bad = int(np.count_nonzero(~np.isfinite(emb)))
    if bad:
        raise ValueError(f"the {label} embedding file has {bad} non-finite entries (NaN or inf)")


def check_finite_loss(value, what: str) -> float:
    """Stop unless a loss is finite (a non-finite loss cannot select a checkpoint)."""
    value = float(value)
    if not np.isfinite(value):
        raise RuntimeError(f"{what} is {value!r}; refusing to select a checkpoint")
    return value


def check_code_labels(mt: MasterTable, train_progs, val_progs) -> None:
    """Stop unless at least one program of the training resample and one validation program have `code` labels."""
    labeled = set(mt.prog_id[mt.Mask[:, mt.metrics.index("code")]].tolist())
    for label, progs in (("training resample", train_progs), ("validation set", val_progs)):
        if labeled.isdisjoint(progs):
            raise ValueError(f"no program of the {label} has `code` labels; Clew uses the code-size head, so both the "
                             f"training resample and the validation set need them")


def check_against_space(mt: MasterTable, dims: list[dict]) -> None:
    """Stop unless the configuration columns of the label table match the action space (one column per flag, in the
    order of data/flags/action_space_gcc14.json).  The feature names stored in each metric's label file, if any, must be
    the action-space flag names in that order."""
    if mt.X.ndim != 2 or mt.X.shape[1] != len(dims):
        raise ValueError(f"label table has configurations of shape {mt.X.shape}; expected one column per flag of the "
                         f"action space ({len(dims)})")
    names = [d["name"] for d in dims]
    stored = dict(mt.metric_feature_names or {})
    if not stored and mt.feature_names is not None:
        stored = {mt.metrics[0] if mt.metrics else "labels": mt.feature_names}
    for metric, fn in stored.items():
        fn = list(fn)
        if len(fn) != len(names):
            raise ValueError(f"label file of metric {metric!r} stores {len(fn)} feature names; the action space has "
                             f"{len(names)} flags")
        if fn != names:
            bad = [i for i, (a, b) in enumerate(zip(fn, names)) if a != b]
            raise ValueError(f"label file of metric {metric!r}: {len(bad)} feature names differ from the action-space "
                             f"flag names (first at column {bad[0]}: {fn[bad[0]]!r} vs {names[bad[0]]!r}); the "
                             f"configuration columns must follow data/flags/action_space_gcc14.json")


def check_embedding_split(train_srcs: list[str], val_srcs: list[str], manifest: dict,
                          labeled_srcs: list[str]) -> None:
    """Stop unless every program has at most one embedding and its embedding file agrees with the split manifest:
    normalised source keys are unique within each embedding file, no key is in both files, no manifest source has more
    than one 'train' or 'val' entry (the same split repeated would weight it twice), and every 'train' ('val') program of
    the manifest that has labels has its embedding in the training (validation) file.  Both training stages then use
    the same programs, and no program is skipped during training."""
    for label, srcs in (("training", train_srcs), ("validation", val_srcs)):
        seen, dup = set(), []
        for s in srcs:
            if s in seen:
                dup.append(s)
            seen.add(s)
        if dup:
            raise ValueError(f"the {label} embedding file has {len(dup)} duplicate source key(s), for example {dup[0]!r}")
    tr, va = set(train_srcs), set(val_srcs)
    both = tr & va
    if both:
        raise ValueError(f"{len(both)} source key(s) are in both the training and the validation embedding file, "
                         f"for example {sorted(both)[0]!r}")
    split_of = {}
    for info in manifest.values():
        s, sp = info["src"], info["split"]
        if sp not in ("train", "val"):  # other splits are ignored by training
            continue
        if s in split_of:
            if split_of[s] != sp:
                raise ValueError(f"the split manifest gives {s!r} both the {split_of[s]!r} and the {sp!r} split")
            raise ValueError(f"the split manifest lists {s!r} more than once in the {sp!r} split")
        split_of[s] = sp
    wrong = [s for s, sp in split_of.items() if (sp == "train" and s in va) or (sp == "val" and s in tr)]
    if wrong:
        raise ValueError(f"{len(wrong)} program(s) of the split manifest have their embedding in the other split's "
                         f"file, for example {wrong[0]!r}")
    labeled = set(labeled_srcs)
    for split, srcs in (("train", tr), ("val", va)):
        needed = [s for s, sp in split_of.items() if sp == split and s in labeled]
        if not needed:
            raise ValueError(f"no {split!r} program of the split manifest has labels; check that their 'src' keys agree")
        missing = [s for s in needed if s not in srcs]
        if missing:
            raise ValueError(f"{len(missing)} of {len(needed)} labeled {split!r} programs have no embedding, for example "
                             f"{missing[0]!r}")
