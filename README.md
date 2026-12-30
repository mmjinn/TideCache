# TideCache

Code for **"TideCache: Training-Free KV Caching for Insertion-Deletion Editing
in Diffusion Language Models"** (AAAI 2027).

The extended version of the paper, with appendices, is on arXiv:
[arXiv:2612.26137](https://arxiv.org/abs/2612.26137).

Variable-length diffusion language models insert and delete tokens in the
middle of the sequence, which shifts every later token and invalidates
position-bound KV caches. TideCache keeps the cache usable without any
training:

- **DisCo (displacement correction).** A cached key is re-rotated by the net
  displacement of its token since the snapshot, which is exact for RoPE up to
  content drift (Proposition 1).
- **DriCo (drift correction).** Tokens within a window `w` of an edit are
  recomputed, and a full forward pass every `K` steps rebuilds the snapshot.

This repository contains the infilling experiments on DreamOn (Table 1 of the
paper). The model code of DreamOn is used unchanged. The editing experiments on
ME-DLM (Table 2) are not included yet.

## Contents

```
dreamon/tidecache_dreamon.py   cache classes and the infilling loop
dreamon/run_infill.py          Table 1: HumanEval-Infilling, SantaCoder-FIM
```

All runs use batch size one and greedy decoding, so they are deterministic.
FLOPs are counted analytically per forward pass, including the re-rotation of
served keys.

## Setup

The versions below are the ones we ran (Python 3.12, PyTorch 2.12,
transformers 4.49.0, datasets 4.8); a single GPU with 48 GB is enough.

```bash
git clone https://github.com/DreamLM/DreamOn
git -C DreamOn checkout 8a0a54918412eda9402a327646f7f067f7160ec8
git clone https://github.com/openai/human-eval-infilling
pip install -e human-eval-infilling        # see its README for the benchmark data and code execution
export DREAMON_ROOT=$PWD/DreamOn
```

The checkpoint (`Dream-org/DreamOn-v0-7B`) is fetched from the Hugging Face
Hub; pass `--model` to use a local copy.

## Table 1: infilling with DreamOn

```bash
for method in nocache prefix full_reuse tidecache; do
  python dreamon/run_infill.py --bench single-line    --init_len 8  --method $method --out results/single_$method.jsonl
  python dreamon/run_infill.py --bench multi-line     --init_len 64 --method $method --out results/multi_$method.jsonl
  python dreamon/run_infill.py --bench santacoder-fim --init_len 8  --method $method --out results/santa_$method.jsonl
done
```

| `--method` | Description |
|---|---|
| `nocache` | full recomputation at every step |
| `prefix` | prefix-only caching: the prefix K/V are reused, the rest is recomputed |
| `full_reuse` | shift-unaware reuse of the prefix and suffix K/V |
| `tidecache` | DisCo + DriCo, with refresh period `--K` (default 16) and window `--w` (default 0) |

Each run writes one JSON row per problem and ends with a `SUMMARY` line.
Numbers reported in the paper (accuracy / TFLOPs per problem):

| Method | HE-Infill single-line | HE-Infill multi-line | SantaCoder-FIM |
|---|---|---|---|
| no-cache | 86.45 / 62.6 | 54.17 / 336.2 | 74.02 / 58.7 |
| prefix-only | 86.64 / 16.3 | 54.39 / 99.3 | 73.92 / 14.7 |
| full reuse | 69.60 / 12.5 | 44.25 / 77.4 | 64.14 / 13.0 |
| TideCache | 86.93 / 7.5 | 54.24 / 52.6 | 72.87 / 6.9 |

HumanEval-Infilling is scored by pass@1. SantaCoder-FIM is scored by exact
match of the whole completion, which is stricter than the first-line match of
the original protocol: a variable-length model chooses where to stop, and
generating past the target line counts as an error.

## Citation

```bibtex
@inproceedings{lee2027tidecache,
  title     = {TideCache: Training-Free KV Caching for Insertion-Deletion Editing in Diffusion Language Models},
  author    = {Lee, Dongjin and Lee, Che Hyun and Yoon, Sungroh},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and acknowledgments

This code is released under the Apache License 2.0. It builds on
[DreamOn](https://github.com/DreamLM/DreamOn) (Apache 2.0): the sampling loop in
`dreamon/tidecache_dreamon.py` follows DreamOn's sampler so that only the
caching differs, and the DreamOn repository is required to run the code.
