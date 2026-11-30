#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Retrain a proposer LoRA adapter by DPO on the reliable pairs a run accumulated up to a block, in a chosen format.
Diagnostic for the format question (MOP section 10): python dpo_retrain.py --run runs/P_M_s101 --upto-block 3 \\
       --out runs/probe_s101/dpo_think [--fmt think|plain]
Starts from the base proposer (no initial adapter); same beta, learning rate and LoRA settings as the loop."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rsi.common import log  # noqa: E402
from agent_rsi.dpodata import build_pairs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--upto-block", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--fmt", default="think", choices=["think", "plain"])
    ap.add_argument("--rounds-per-block", type=int, default=10)
    ap.add_argument("--proposer", default="/root/autodl-tmp/models/Qwen3-8B")
    ap.add_argument("--dpo-lr", type=float, default=5e-6); ap.add_argument("--dpo-beta", type=float, default=0.1)
    ap.add_argument("--lora-r", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.backend == "vllm":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.proposer)
    else:
        tok = __import__(a.backend).make_tokenizer()
    from agent_rsi.trainproc import subprocess_trainers
    dpo = subprocess_trainers()[1]
    pairs = build_pairs(a.run, tok, fmt=a.fmt, upto_round=a.upto_block * a.rounds_per_block)
    if not pairs:
        sys.exit("no reliable pairs in that range")
    seed = int(hashlib.sha256(f"{a.seed}|retrain|{a.fmt}".encode()).hexdigest()[:8], 16)
    stats = dpo(a.proposer, None, [{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in pairs], a.out,
                beta=a.dpo_beta, lr=a.dpo_lr, seed=seed, r=a.lora_r, log=log)
    summary = {"run": a.run, "upto_block": a.upto_block, "fmt": a.fmt, "pairs": len(pairs), "stats": stats}
    json.dump(summary, open(a.out.rstrip("/") + "_summary.json", "w"), ensure_ascii=False, indent=1)
    print(f"DPO retrain ({a.fmt}) on {len(pairs)} pairs from {a.run} up to block {a.upto_block}: {stats}")


if __name__ == "__main__":
    main()
