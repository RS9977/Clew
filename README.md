# Clew

Clew selects GCC flags predicted to make a C program smaller than `-Oz`, before the program is built even once.

GCC's `-Oz` applies the same flags to every program, although flags selected for the individual program can produce smaller code. Finding them by search takes tens to hundreds of builds. A trained model can skip these builds by picking the set of flags it rates best, but that pick inherits the model's errors.

Clew instead decides each flag on its own. This is possible because flag changes from `-Oz` have nearly additive effects on code size. Cost models trained on other programs predict the effect of each flag, and Clew changes only the flags predicted to reduce code size.

| Size reduction over `-Oz` (geometric mean, 91 C programs) | First build | Best of 20 builds |
|---|---|---|
| **Clew** | **1.03%** | **6.25%** |
| Random search | -14.27% | 4.63% |

Clew's numbers are means of five runs. A negative value means larger code than `-Oz`.

This repository holds the code, the 115 GCC 14 flags Clew selects from, and our benchmark. The [trained weights](https://huggingface.co/RS9977/Clew) and the [benchmark measurements](https://huggingface.co/datasets/RS9977/clew-benchmark) are on Hugging Face, and the method is described in [our paper](https://arxiv.org/abs/2612.47047).

## Install

You need Linux, Python 3.11, conda and [Git LFS](https://git-lfs.com). A GPU is optional. To build with the selected flags you also need GCC 14 (we used 14.4.0).

```bash
git lfs install
git clone https://github.com/RS9977/Clew.git && cd Clew
pip install numpy==2.0.2 torch==2.5.1 transformers==5.14.1 -r requirements.txt
conda create -p ./llvm22 -c conda-forge clang=22.1.8   # Clew reads LLVM IR
python scripts/download_weights.py                     # about 2.6 GB
```

The first run also downloads the base language model, Qwen2.5-Coder-1.5B, from Hugging Face.

## Use

```bash
# your own program
python scripts/predict.py prog.c util.c --cflags="-Iinclude -DNDEBUG" --clang ./llvm22/bin/clang

# a program from our benchmark
python scripts/predict.py --benchmark mibench-automotive-qsort --clang ./llvm22/bin/clang
```

Clew prints two things. In both, a configuration is a set of flag changes relative to `-Oz`, which you build with `gcc -Oz <flags>`.

- **First configuration.** The one to use if you want to build only once.
- **Candidate list.** Up to 20 configurations, starting with the first one. Build them in order and keep the smallest that passes your tests, or `-Oz` if none is smaller.

If you need only the first configuration, `--first-only` skips the rest and is faster. The other options are in [docs/usage.md](docs/usage.md).

## How it works

1. **Read the program.** Clang turns the source into LLVM IR. A frozen code language model with two trained adapters turns the IR into an embedding, one vector that describes the program.
2. **Predict code size.** From this vector, cost models predict the code size of 2,000 configurations.
3. **Get one effect per flag.** An additive model fitted to these predictions gives the effect of each flag.
4. **Decide each flag.** Clew averages these effects over the models and with a prior, which was learned across programs and holds one effect per flag. Averaging can partly cancel the error of each estimate. If the result is negative, the flag is changed. We call this the sign rule, and it gives the first configuration.
5. **Fill the list.** Two searches guided by a cost model add the other candidates.

## Benchmark

The benchmark has 91 C programs from the LLVM test suite, cBench and MiBench, with 2,000 measured configurations each. To use only the measurements, load them from [Hugging Face](https://huggingface.co/datasets/RS9977/clew-benchmark). Four of the programs need source files that we are not allowed to redistribute, so this command downloads them from public repositories:

```bash
python scripts/download_benchmark_files.py
```

The data format and the build rules are in [docs/benchmark.md](docs/benchmark.md). To train the cost models on your own data, see [docs/training.md](docs/training.md).

## Citation

If you use Clew or its benchmark, please cite [our paper](https://arxiv.org/abs/2612.47047):

```bibtex
@misc{sajjadinasab2026clew,
  title         = {Clew: Using Predicted Flag Effects to Reduce Code Size},
  author        = {Sajjadinasab, Reza and Yao, Xiteng and Arora, Sanjay and Drepper, Ulrich and Herbordt, Martin},
  year          = {2026},
  eprint        = {2612.47047},
  archivePrefix = {arXiv},
  primaryClass  = {cs.PL},
  doi           = {10.48550/arXiv.2612.47047},
  url           = {https://arxiv.org/abs/2612.47047}
}
```

The code and benchmark are also archived on Zenodo, under [10.5281/zenodo.25792937](https://doi.org/10.5281/zenodo.25792937).

## License

The code and weights are under the [Apache License 2.0](LICENSE). The benchmark programs keep their own licenses, and some restrict commercial use. See [THIRD_PARTY.md](THIRD_PARTY.md) before you redistribute them.
