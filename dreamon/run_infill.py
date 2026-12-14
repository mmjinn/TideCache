# Copyright 2026 The TideCache authors.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Infilling with DreamOn-7B under one caching method (Table 1 of the paper).

  python dreamon/run_infill.py --dreamon_root /path/to/DreamOn \
      --bench single-line --init_len 8 --method tidecache --out results/single_tidecache.jsonl

Writes one JSON row per problem (correctness, analytic FLOPs, wall-clock, edit
counts) and prints accuracy and FLOPs per problem at the end. Decoding is greedy
(temperature 0), so a run is deterministic.

Benchmarks
  single-line, multi-line   HumanEval-Infilling, pass@1 by unit tests
  santacoder-fim            SantaCoder-FIM (Python), exact match of the whole
                            completion against the reference
"""
import argparse, json, os, sys, time
from types import SimpleNamespace

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ap = argparse.ArgumentParser()
ap.add_argument("--dreamon_root", default=os.environ.get("DREAMON_ROOT"),
                help="checkout of https://github.com/DreamLM/DreamOn (or set DREAMON_ROOT)")
ap.add_argument("--model", default="Dream-org/DreamOn-v0-7B")
ap.add_argument("--bench", default="single-line", choices=["single-line", "multi-line", "santacoder-fim"])
ap.add_argument("--method", default="tidecache", choices=["nocache", "prefix", "full_reuse", "tidecache"])
ap.add_argument("--init_len", type=int, default=8, help="initial number of mask tokens in the gap")
ap.add_argument("--max_len", type=int, default=128, help="maximum gap length")
ap.add_argument("--steps", type=int, default=256)
ap.add_argument("--K", type=int, default=16, help="refresh period")
ap.add_argument("--w", type=int, default=0, help="recomputation window around edits (tidecache)")
ap.add_argument("--n", type=int, default=None, help="only the first n problems")
ap.add_argument("--out", required=True)
args = ap.parse_args()
if not args.dreamon_root:
    ap.error("--dreamon_root (or DREAMON_ROOT) is required")
sys.path.insert(0, os.path.abspath(args.dreamon_root))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import AutoModel, AutoTokenizer
from eval.evaluate import HFTokenizerWrapper                 # DreamOn repository
from tidecache_dreamon import InfillGenerator

# ---------------------------------------------------------------- problems
if args.bench == "santacoder-fim":
    from datasets import load_dataset
    fim = [d for d in load_dataset("bigcode/santacoder-fim-task", split="train") if d["language"] == "py"]
    problems = {i: {"prompt": d["prompt"] + "\n", "suffix": d["suffix"], "canonical_solution": d["canonical_solution"]}
                for i, d in enumerate(fim)}
else:
    from human_eval_infilling.data import read_problems
    from human_eval_infilling.execution import check_correctness
    problems = read_problems(benchmark_name=args.bench)

# ---------------------------------------------------------------- model
tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
wrapper = HFTokenizerWrapper(tok)
cfg = SimpleNamespace(
    temperature=0.0, top_p=0.9, top_k=None, show_progress=False, dtype="bf16", device="cuda",
    max_tokens=2048, min_gen_len=args.init_len, max_prompt_len=2048, max_gen_len=args.max_len,
    pad_to_max_len=False, pad_eos_to_right=True, delete_eos_token=True,
    batch_size=1, eps=1e-3, steps=args.steps, alg="entropy", alg_temp=0.0,
)
gen = InfillGenerator(cfg, model, wrapper)
gen.method, gen.refresh_every, gen.window = args.method, args.K, args.w

items = []
for task_id in list(problems.keys())[:args.n]:
    p = problems[task_id]
    prefix = wrapper.encode(p["prompt"], add_bos=True, add_eos=False)
    suffix = wrapper.encode(p["suffix"], add_bos=False, add_eos=True)
    full = (prefix + [wrapper.mask_id] * args.init_len + suffix)[-cfg.max_prompt_len:]
    prefix_len = len(full) - args.init_len - len(suffix)
    if prefix_len < 2:
        continue
    items.append((task_id, torch.LongTensor([full]).to("cuda"), prefix_len))
print(f"{len(items)} problems | {args.bench} | method={args.method} K={args.K} w={args.w} "
      f"init_len={args.init_len} max_len={args.max_len} steps={args.steps}", flush=True)

# ---------------------------------------------------------------- run
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.manual_seed(0)
rows = []
with open(args.out, "w") as fout:
    for j, (task_id, x, prefix_len) in enumerate(items):
        gen.prefix_len = prefix_len
        torch.cuda.synchronize(); t0 = time.perf_counter()
        seq, gap_len = gen.infill(x)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        completion = wrapper.decode(seq[0, prefix_len:prefix_len + gap_len].tolist(), skip_special_tokens=True)
        if args.bench == "santacoder-fim":
            passed = completion.strip() == problems[task_id]["canonical_solution"].strip()
        else:
            passed = bool(check_correctness(problems[task_id], completion, timeout=10.0).get("passed", False))
        row = {"task_id": task_id, "method": args.method, "passed": passed,
               "tflops": gen.flops / 1e12, "tflops_rerot": gen.flops_rerot / 1e12,
               "time": dt, "prefix_len": prefix_len, "out_len": int(gap_len),
               "n_full": gen.n_full, "n_cached": gen.n_cached,
               "n_insert": gen.n_insert, "n_delete": gen.n_delete, "completion": completion}
        rows.append(row)
        fout.write(json.dumps(row) + "\n"); fout.flush()
        if (j + 1) % 100 == 0:
            print(f"  {j + 1}/{len(items)}  acc={100 * sum(r['passed'] for r in rows) / len(rows):.2f}", flush=True)

n = len(rows)
metric = "EM" if args.bench == "santacoder-fim" else "pass@1"
print(f"SUMMARY {args.bench} {args.method}: n={n}  {metric}={100 * sum(r['passed'] for r in rows) / n:.2f}  "
      f"TFLOPs/problem={sum(r['tflops'] for r in rows) / n:.1f}  "
      f"latency={1e3 * sum(r['time'] for r in rows) / n:.0f} ms  "
      f"TPS={sum(r['out_len'] for r in rows) / sum(r['time'] for r in rows):.2f}", flush=True)
