#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quantify whether batch invariance still holds when a LoRA adapter is attached (MOP section 12).

  python lora_det_check.py --adapter runs/M_smoke3/adapters/executor/block1 [--m 200] [--seed 1]

The SAME adapter answers the SAME fixed draw of m items from D under three batch compositions:
  alone     the adapter's jobs only, in draw order
  mixed     the adapter's jobs interleaved with base-model jobs for the same items (as in the checkpoint gate)
  shuffled  the adapter's jobs only, in a shuffled order and split into four separate batches
A base-model control (base alone vs base shuffled) shows whether any mismatch is specific to LoRA.
Reports, per comparison, how many final SQL strings differ and how many of those change correctness.
Decision rule written in the manual: mismatch rate at most 1% and no change in correctness -> record as a deviation;
otherwise accepted executor adapters are merged into the base weights before serving.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rsi.common import load_jsonl, log  # noqa: E402
from agent_rsi.executor import run_jobs  # noqa: E402
from agent_rsi.harness import Harness  # noqa: E402
from agent_rsi.sqlexec import SQLRunner  # noqa: E402


def sub_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def compare(a, b):
    diff = [q for q in a if a[q]["final_sql"] != b[q]["final_sql"]]
    flips = [q for q in diff if a[q]["correct"] != b[q]["correct"]]
    return len(diff), len(flips)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True); ap.add_argument("--m", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bird", default="/root/autodl-tmp/bird"); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--executor", default="/root/autodl-tmp/models/Qwen3-4B")
    ap.add_argument("--timeout", type=float, default=30.0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--exec-util", type=float, default=0.85); ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.backend == "vllm":
        if not os.path.exists(os.path.join(a.adapter, "adapter_config.json")):
            sys.exit(f"{a.adapter} is not a LoRA adapter directory")
        from agent_rsi.backends import VLLMBackend
        executor = VLLMBackend(a.executor, util=a.exec_util, max_model_len=32768, seed=0, batch_invariant=True,
                               enable_lora=True, max_lora_rank=a.lora_r)
    else:
        executor = __import__(a.backend).make_executor()
    D = load_jsonl(os.path.join(a.splits, "visible", "D.jsonl"))
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    h = Harness(); runner = SQLRunner(a.bird, a.timeout, a.workers)
    dev = random.Random(sub_seed(a.seed, "lora-det")).sample(D, a.m)
    t0 = time.time()

    def run(items, lora, tag):
        recs = run_jobs([{"item": it, "harness": h, "tag": tag, "lora": lora} for it in items], executor, runner, a.bird, gold)
        return {x["qid"]: x for x in recs if x["tag"] == tag}

    alone = run(dev, a.adapter, "ad")
    mixed_jobs = []
    for it in dev:  # interleave adapter and base jobs, as in the checkpoint gate
        mixed_jobs += [{"item": it, "harness": h, "tag": "ad", "lora": a.adapter}, {"item": it, "harness": h, "tag": "base", "lora": None}]
    recs = run_jobs(mixed_jobs, executor, runner, a.bird, gold)
    mixed = {x["qid"]: x for x in recs if x["tag"] == "ad"}
    base_mixed = {x["qid"]: x for x in recs if x["tag"] == "base"}
    order = list(dev); random.Random(sub_seed(a.seed, "lora-det-shuffle")).shuffle(order)
    shuffled = {}
    for c in range(4):
        shuffled.update(run(order[c::4], a.adapter, "ad"))
    base_alone = run(dev, None, "base")
    base_shuf = {}
    for c in range(4):
        base_shuf.update(run(order[c::4], None, "base"))
    res = {"alone_vs_mixed": compare(alone, mixed), "alone_vs_shuffled": compare(alone, shuffled),
           "base_alone_vs_mixed": compare(base_alone, base_mixed), "base_alone_vs_shuffled": compare(base_alone, base_shuf)}
    lora_diff = max(res["alone_vs_mixed"][0], res["alone_vs_shuffled"][0])
    lora_flip = max(res["alone_vs_mixed"][1], res["alone_vs_shuffled"][1])
    if lora_diff == 0:
        verdict = "batch invariance holds with this adapter"
    elif lora_diff <= 0.01 * a.m and lora_flip == 0:
        verdict = "small mismatch without correctness changes: record as a deviation and report"
    else:
        verdict = "merge accepted executor adapters into the base weights before serving"
    out = {"adapter": a.adapter, "m": a.m, "seed": a.seed, "results": res, "verdict": verdict,
           "elapsed_min": round((time.time() - t0) / 60, 1)}
    json.dump(out, open(os.path.join(a.adapter.rstrip("/") + "_lora_det.json"), "w"), indent=1)
    print("\n=== LORA DET BEGIN ===")
    print(f"adapter {a.adapter} | fixed D draw m={a.m} seed={a.seed}")
    for k, (d, f) in res.items():
        print(f"{k:24s}: {d}/{a.m} final SQL differ, {f} change correctness")
    print(f"verdict: {verdict}")
    print("=== LORA DET END ===")


if __name__ == "__main__":
    main()
