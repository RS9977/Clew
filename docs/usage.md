# Using Clew

`python scripts/predict.py --help` lists every option. The most useful ones are:

| Option | Effect |
|---|---|
| `--cflags="..."` | flags needed to parse your sources, such as `-I` and `-D` |
| `--std=-std=c11` | language standard (default `-std=gnu89`, or `--std ''` for clang's default) |
| `--first-only` | print the first configuration and skip the searches |
| `--device cpu` or `cuda` | where to run (default: the GPU if there is one) |
| `--run k` | one of the paper's five runs, counted from 0 (default 0) |
| `--json out.json` | also write the result as JSON |
| `--save-embedding F.npy`, `--embedding F.npy` | save the program embedding, or reuse a saved one |
| `--weights DIR` | folder with the weights (default `$CLEW_WEIGHTS` if set, otherwise `weights/`) |
| `--clang PATH` | the clang that reads your program (default `$CLEW_CLANG` if set, otherwise `clang`) |

## Flags for your sources

- Write `--cflags` with `=`, so that its flags are not read as options of `predict.py`.
- Leave out optimization flags such as `-O2`. They would override the `-O0` at which Clew reads the program, so the prediction would change.
- Relative paths start from the directory where you run the command.

## Runs

The paper reports the mean of five runs. There are five cost models, `seed0` to `seed4`, and each one guides the searches in one run. In run `k` that model is `seed{k}`, and the first configuration comes from the other four models and the prior. The paper counts from 1, so `--run 0` is its run 1 and `--run 4` its run 5.

## Speed

On a CPU, the first configuration of a small program takes a few minutes, and the full list takes longer. A GPU is faster. The frozen language model runs in float16 on a GPU and in float32 on a CPU, which `--qwen-dtype` changes.

## Reproducing a result

The program name matters, because it seeds the searches. For a program outside our benchmark it also seeds the 2,000 random configurations to which the additive model is fitted. The name comes from the first source file unless you set it with `--name`, so renaming that file can change the result.

`--save-embedding F.npy` stores these settings next to the embedding, in `F.embedding.json`:

- the program name and the benchmark
- the pool, that is, which configurations the additive model is fitted to (`--pool`)
- the run (`--run`) and the search budget (`--search-pool`, default 2000)

`--embedding F.npy` then reuses them. You can still override the run and the search budget one at a time. If you pass `--name` or `--benchmark`, however, the saved name, benchmark and pool are all dropped, so repeat each of `--name`, `--benchmark` and `--pool` that you used.

The remaining settings are not saved. To get the same result, keep `--first-only`, the weights, the device, `--threads` and the library versions the same.

## Files

- `predict.py` never overwrites an output file. Delete the old one first.
- Temporary files go to the system's temporary directory and are removed at the end. Set `CLEW_SCRATCH` to use another directory.

## Short lists

The list has fewer than 20 entries when the model-guided search finds fewer than 18 distinct configurations, for example with a small `--search-pool`. `predict.py` tells you when this happens.

## Checking the installation

```bash
python scripts/smoke_test.py --device cpu --clang ./llvm22/bin/clang
```

Add `--first-only` for a quick check. We used GCC 14.4.0, LLVM 22.1.8, Python 3.11 and the package versions in the install command, on Linux with an NVIDIA L40S GPU. The encoder calls the layers of the language model directly, so other versions of `transformers` may not work.
