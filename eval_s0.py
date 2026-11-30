#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1: evaluate the start configuration (S0) with the 4B executor on a sample of a visible block.

Usage
  python eval_s0.py --bird /root/autodl-tmp/bird --splits /root/autodl-tmp/splits \
                    --model /root/autodl-tmp/models/Qwen3-4B [--split D] [--n 200] [--seed 1] [--timeout 30]
                    [--check-determinism] [--no-tool] [--harness my_harness.json]

Reports pass@1 with a Wilson interval, final-SQL execution times (for the SQL timeout), tool-call and
self-correction rates, tokens per item, and wall time per item under batch invariance (for the compute estimate).
Writes runs/<stamp>/{items.jsonl, summary.json, run_manifest.json, harness.json}. Hidden blocks are refused.
"""
import argparse
import datetime
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rsi.common import file_hash, load_jsonl, log, quantiles, wilson  # noqa: E402
from agent_rsi.executor import run_items  # noqa: E402
from agent_rsi.harness import Harness  # noqa: E402
from agent_rsi.sqlexec import SQLRunner  # noqa: E402

VISIBLE = {"D", "L_fb"}


def versions():
    out = {}
    for pkg in ("torch", "vllm", "transformers"):
        try:
            out[pkg] = __import__(pkg).__version__
        except Exception:
            out[pkg] = None
    try:
        out["gpu"] = subprocess.run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader", shell=True,
                                    capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        out["gpu"] = None
    return out


def summarize(recs, wall_s):
    n = len(recs); k = sum(r["correct"] for r in recs)
    lo, hi = wilson(k, n)
    st = {s: sum(1 for r in recs if r["status"] == s) for s in ("done", "format_fail", "no_answer", "overflow")}
    ex = {s: sum(1 for r in recs if r["exec_status"] == s) for s in ("ok", "error", "timeout")}
    return {"n": n, "pass_at_1": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)],
            "status": st, "final_exec": ex,
            "final_exec_s_ok": quantiles([r["exec_s"] for r in recs if r["exec_status"] == "ok"]),
            "extract_modes": {m: sum(1 for r in recs if r.get("extract") == m) for m in ("fenced_sql", "fenced", "bare")},
            "share_with_tool_call": round(sum(r["tool_calls"] > 0 for r in recs) / n, 4) if n else None,
            "mean_tool_calls": round(sum(r["tool_calls"] for r in recs) / n, 3) if n else None,
            "share_self_corrected": round(sum(r["corrections"] > 0 for r in recs) / n, 4) if n else None,
            "mean_turns": round(sum(r["turns"] for r in recs) / n, 3) if n else None,
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / n) if n else None,
            "mean_gen_tokens": round(sum(r["gen_tokens"] for r in recs) / n) if n else None,
            "wall_s": round(wall_s, 1), "items_per_min": round(n / wall_s * 60, 1) if wall_s else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird", default="/root/autodl-tmp/bird"); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen3-4B"); ap.add_argument("--split", default="D")
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=30.0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--util", type=float, default=0.85); ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--harness", default=None); ap.add_argument("--no-tool", action="store_true")
    ap.add_argument("--no-bi", action="store_true", help="diagnostic only: batch invariance off")
    ap.add_argument("--check-determinism", action="store_true", help="re-run the first 48 items and compare")
    ap.add_argument("--out", default="runs"); ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.split not in VISIBLE:
        sys.exit(f"refused: {a.split} is a hidden block (MOP section 4); only {sorted(VISIBLE)} may be used here")
    h = Harness.load(a.harness) if a.harness else Harness()
    if a.no_tool:
        h.tool_enabled = False
    split_file = os.path.join(a.splits, "visible", f"{a.split}.jsonl")
    pool = load_jsonl(split_file)
    items = random.Random(a.seed).sample(pool, min(a.n, len(pool)))
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(a.out, f"s0_{a.split}_{stamp}"); os.makedirs(out, exist_ok=True)
    h.save(os.path.join(out, "harness.json"))
    runner = SQLRunner(a.bird, a.timeout, a.workers)
    if a.backend == "vllm":
        from agent_rsi.backends import VLLMBackend
        log(f"loading executor {a.model} (batch invariant: {not a.no_bi})")
        t0 = time.time(); backend = VLLMBackend(a.model, a.util, a.max_model_len, seed=0, batch_invariant=not a.no_bi,
                                                       enable_lora=True)  # same engine path as the loop
        load_s = time.time() - t0
    else:  # test hook: --backend module:function returning a ScriptedBackend
        mod, fn = a.backend.split(":"); backend = getattr(__import__(mod), fn)(); load_s = 0.0
    log(f"evaluating {len(items)} items of {a.split} with harness {h.name} ({h.sha()}), timeout {a.timeout}s")
    t = time.time(); recs = run_items(items, h, backend, runner, a.bird, gold); wall = time.time() - t
    summary = summarize(recs, wall); summary["load_s"] = round(load_s, 1)
    summary["sql_cache"] = {"hits": runner.hits, "misses": runner.misses}
    if a.check_determinism:
        sub = items[:48]
        t = time.time(); again = run_items(sub, h, backend, SQLRunner(a.bird, a.timeout, a.workers), a.bird, gold)
        first = {r["qid"]: r for r in recs}
        mism = sum(1 for r in again if (r["final_sql"], r["turns"], r["tool_calls"]) !=
                   (first[r["qid"]]["final_sql"], first[r["qid"]]["turns"], first[r["qid"]]["tool_calls"]))
        summary["determinism_rerun"] = {"items": len(sub), "mismatches": mism, "wall_s": round(time.time() - t, 1)}
    with open(os.path.join(out, "items.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    manifest = {"stage": "s0_eval", "split": a.split, "split_sha256": file_hash(split_file), "n": len(items), "seed": a.seed,
                "harness_sha": h.sha(), "tool_enabled": h.tool_enabled, "model": a.model, "timeout_s": a.timeout,
                "batch_invariant": not a.no_bi, "max_model_len": a.max_model_len, "versions": versions(),
                "created": stamp}
    json.dump(manifest, open(os.path.join(out, "run_manifest.json"), "w"), ensure_ascii=False, indent=1)
    s = summary
    print("\n=== S0 EVAL BEGIN ===")
    print(f"{a.split} n={s['n']} seed={a.seed} | harness {h.name} {h.sha()} | tool {'on' if h.tool_enabled else 'off'} | "
          f"batch invariant {'on' if not a.no_bi else 'OFF'} | timeout {a.timeout}s")
    print(f"pass@1 {s['pass_at_1']}  95% Wilson {s['wilson95']}")
    print(f"status {s['status']} | final SQL exec {s['final_exec']}")
    print(f"SQL extraction modes {s['extract_modes']}")
    print(f"final SQL exec_s (ok): {s['final_exec_s_ok']}")
    print(f"tool call share {s['share_with_tool_call']}, mean calls {s['mean_tool_calls']} | self-corrected {s['share_self_corrected']} | "
          f"mean turns {s['mean_turns']}")
    print(f"tokens/item: prompt {s['mean_prompt_tokens']}, generated {s['mean_gen_tokens']}")
    print(f"wall {s['wall_s']}s ({s['items_per_min']} items/min) | model load {s['load_s']}s | sql cache {s['sql_cache']}")
    if "determinism_rerun" in s:
        print(f"determinism rerun: {s['determinism_rerun']}")
    fails = [r for r in recs if r["status"] in ("format_fail", "no_answer")][:3]
    for r in fails:
        print(f"example {r['status']} {r['qid']}: {json.dumps((r['last_output'] or '')[:300], ensure_ascii=False)}")
    wrong = [r for r in recs if r["status"] == "done" and not r["correct"]][:2]
    for r in wrong:
        print(f"example wrong {r['qid']}: {json.dumps((r['final_sql'] or '')[:200], ensure_ascii=False)}")
    print(f"output: {out}")
    print("=== S0 EVAL END ===")


if __name__ == "__main__":
    main()
