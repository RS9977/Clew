# Training the cost models

`scripts/train.py` trains one cost model. Our labeled data is not part of this release, so you need to supply your own in the format below.

```bash
python scripts/train.py --member 0 --out runs/m0
```

`--member` selects one of the five cost models, 0 to 4. The command writes the checkpoint `runs/m0/seed0.pt`. To use it in place of the released model 0, convert it as follows. This overwrites the released `seed0` files in `weights/`:

```bash
cp runs/m0/seed0.pt weights/cost_model/seed0.pt
python scripts/convert_to_safetensors.py --src weights --out weights --cost-models-only --members 0
```

The prior and the encoder adapters stay as released.

## Data format

The paths below are set in `configs/train.json`. Store text arrays as fixed-width strings (`np.array(keys, dtype=str)`), because the files are loaded without pickle.

### Labels: `data/labels/gcc14_<metric>.npz`

One file per metric: `alloc`, `berkeley_text`, `code`, `compile_cpu_s`, `compile_wall_s`, `n_branch`, `n_div`, `n_insn`, `n_mem` and `w_count`. Clew selects flags with `code`, but the training loss uses all ten.

| Array | Content |
|---|---|
| `X` | one row per labeled configuration, one 0/1 column per flag in the order of `action_space_gcc14.json` |
| `prog_id` | the program of each row, as an index into `prog_srcs` |
| `prog_srcs` | a unique key for each program |
| `y_rel` | the metric divided by its value at `-Oz`, not negative |
| `sigma` | one number (we stored the standard deviation of `y_rel`) |

`X` can also be packed with `np.packbits`. The file then needs `feature_names`, the 115 flag names in order.

- Every metric file must hold the same rows of `X`, in the same order, for each program it shares with another file. Its programs must be a subset of those in `alloc`.
- A metric must not be constant, because the loss is scaled by its standard deviation over the whole file.
- The model learns the logarithm of `y_rel`. Values below 1e-6 are raised to 1e-6.
- At least one training program and one validation program need `code` labels.

### Split: `data/labels/split_manifest_train_val.json`

A JSON object whose values are `{"src": <program key>, "split": "train" or "val"}`. A key may appear in only one `train` or `val` entry. Each model is trained on a bootstrap resample of the training programs, which depends on the order of the `train` entries. Programs outside both splits are not trained on, but they still count toward the scale of the loss.

### Embeddings: `data/embeddings/train_4608.npz` and `val_4608.npz`

| Array | Content |
|---|---|
| `embeddings` | one 4,608-entry program embedding per row (the vector that `predict.py --save-embedding` saves) |
| `srcs` | the program key of each row |

Every labeled training and validation program needs an embedding in the file of its split. A key that contains `/projects/` is shortened to start at the directory before `projects/`, so absolute paths match the keys of the labels.

Training checks most of these rules and stops if the data breaks one. It also stops if a value or a loss is not finite.
