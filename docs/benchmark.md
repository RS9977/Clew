# Benchmark

91 C programs, each with 2,000 configurations of the 115 GCC 14 flags, built with GCC 14.4.0. The code calls these measurements FlagPool.

| Path | Content |
|---|---|
| `data/flags/action_space_gcc14.json` | the 115 flags and their state under `-Oz` |
| `data/flagpool/flagpool_gcc14.npz` | the configurations, their status and their code size |
| `data/benchmarks/src/` | program sources and inputs |
| `data/benchmarks/registry_91.json` | how to build, run and check each program |
| `data/benchmarks/downloads.json` | files fetched by `scripts/download_benchmark_files.py` |

## Measurements

The same measurements are on [Hugging Face](https://huggingface.co/datasets/RS9977/clew-benchmark) as a table with one row per configuration, which you can browse online or load with `datasets`. This section describes the file in this repository.

Load `flagpool_gcc14.npz` with `np.load(path, allow_pickle=False)`. Its main arrays are:

| Array | Content |
|---|---|
| `programs` | the 91 program names |
| `x` | the configurations, stored with `np.packbits` over the 115 flags in the order of `flags` |
| `oz_x` | the state of each flag under `-Oz` |
| `achieved` | the code size in bytes, or NaN if the configuration did not pass |
| `status` | the outcome, as listed below |

The file does not hold the code size at `-Oz` itself, so build each program once at `-Oz` to compute a reduction.

| `status` | Meaning |
|---|---|
| 1 | passed the output check |
| 2 | failed to build or failed the output check |
| 3 | timed out |
| 4 | error |
| 5 | passed, reusing an earlier checked measurement |

The output check is described [below](#checking-the-output).

## Building a program

Make a fresh copy of the program's folder and build it there:

```
gcc -Oz -w <std> <cflags> <sources> -o <binary> <flags> <link>
```

The values come from the program's registry entry. `std` is `-std=gnu89` if the entry has none, and an empty string adds no flag.

You need Linux on x86-64 and GCC 14.4.0 (`conda install -c conda-forge gcc=14.4.0`). `mibench-network-patricia` also needs the header `rpc/rpc.h`, which glibc no longer installs since version 2.32.

## Measuring code size

Code size is the total size of the executable sections of the linked binary, that is, the sections marked `X` by `llvm-readelf -S`. Other tools, such as `size`, can count different sections.

## Checking the output

Execute the entry's `runs` in order, in the same folder, as `./<binary> <args>` without a shell. Standard input comes from `stdin_from`, or is empty. Standard output is also written to `stdout_to` if it is set.

`golden.gcc14` is a SHA-1 digest over these parts:

1. For each run, the text `rc=<exit code>`, followed by standard output if `use_stdout` is true.
2. For each file the runs created, in name order, its name and the hexadecimal SHA-1 of its content.

A configuration passes when its digest equals `golden.gcc14`.

Before hashing, decimal numbers on lines that contain `time`, `sec`, `elapsed`, `clock` or `duration` (in any case) are replaced by `<N>`, because timings differ from run to run. The reference output is the same at `-O0`, `-O2` and `-Oz`.

## Known limits

- `llvmts-ms-OptimizerEval`, `llvmts-ms-g721encode` and `llvmts-ms-sgefa` have no output that the check compares. It only tests that they exit with status 0.
- `mibench-telecomm-CRC32` reads an input file that is not included, so its output check cannot be repeated, but its code size does not depend on the input.
