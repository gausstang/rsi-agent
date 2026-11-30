#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pilot step: choose the executor SFT learning rate before pre-registration (MOP section 10).

  python sft_lr_sweep.py --run-id lr_sweep_s1 [--lrs 5e-5,1e-4,2e-4] [--m 1000] [--seed 1]

Why: a weak SFT recipe would bias the executor-training effect (HP4) towards zero; learning rate alone can move an SFT
baseline by several points (Xie et al. 2026, cited in the proposal). Procedure, identical for every candidate:
  1. starting configuration S0, base executor; answer-and-stop sampling on L_fb (as at a block boundary) gives ONE
     shared set of SFT samples, so the candidates differ only in the learning rate;
  2. engine asleep; one LoRA SFT per candidate learning rate (same seed, same data, strict determinism);
  3. engine awake; base and every adapter evaluated on the SAME fixed draw of m items from D (visible dev pool);
  4. the candidate with the highest pass@1 is selected (ties: the smaller learning rate); exact sign test against the
     base is reported for information only. V, D', O and T are never read. Pilot data do not enter the formal analysis.
Writes runs/<run-id>/lr_sweep.csv and summary.json.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rsi.common import file_hash, load_jsonl, log  # noqa: E402
from agent_rsi.executor import run_jobs  # noqa: E402
from agent_rsi.gate import sign_flip_p  # noqa: E402
from agent_rsi.harness import Harness  # noqa: E402
from agent_rsi.sqlexec import SQLRunner  # noqa: E402

COLS = ["lr", "rank", "alpha", "sft_samples", "completion_tokens", "loss_first", "loss_last", "train_time_s", "math_sdpa",
        "adapter_hash", "pass_at_1", "gain_vs_base", "n_pos", "n_neg", "p_vs_base", "gain_vs_ref", "pos_vs_ref", "neg_vs_ref", "p_vs_ref", "selected"]


def sub_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lrs", default="5e-5,1e-4,2e-4"); ap.add_argument("--m", type=int, default=1000)
    ap.add_argument("--k-e", type=int, default=4); ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--sft-temp", type=float, default=0.7, help="recipe 'all' only")
    ap.add_argument("--ranks", default=None, help="LoRA ranks to compare, e.g. 16,64,256 (alpha = 2r); default: --lora-r only")
    ap.add_argument("--sft-recipe", default="failures", choices=["failures", "all"])
    ap.add_argument("--fail-k", type=int, default=8); ap.add_argument("--fail-temp", type=float, default=1.0)
    ap.add_argument("--fail-keep", type=int, default=2)
    ap.add_argument("--bird", default="/root/autodl-tmp/bird"); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--executor", default="/root/autodl-tmp/models/Qwen3-4B")
    ap.add_argument("--timeout", type=float, default=30.0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--exec-util", type=float, default=0.85); ap.add_argument("--out", default="runs")
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    lrs = sorted(float(x) for x in a.lrs.split(","))
    ranks = sorted(int(x) for x in a.ranks.split(",")) if a.ranks else [a.lora_r]
    multi = len(ranks) > 1
    cands = [(lr, r) for r in ranks for lr in lrs]          # alpha = 2r for every rank (Biderman et al. 2024)
    lab = lambda lr, r: f"{lr:g}_r{r}" if multi else f"{lr:g}"  # noqa: E731
    out = os.path.join(a.out, a.run_id)
    if os.path.exists(os.path.join(out, "summary.json")):
        sys.exit(f"{out} already finished; use a new --run-id")
    os.makedirs(out, exist_ok=True)
    D = load_jsonl(os.path.join(a.splits, "visible", "D.jsonl"))
    L = load_jsonl(os.path.join(a.splits, "visible", "L_fb.jsonl"))
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    h = Harness()
    runner = SQLRunner(a.bird, a.timeout, a.workers)
    if a.backend == "vllm":
        from agent_rsi.backends import VLLMBackend
        from agent_rsi.trainproc import subprocess_trainers
        lora_sft = subprocess_trainers()[0]  # each candidate trains in its own process
        executor = VLLMBackend(a.executor, util=a.exec_util, max_model_len=32768, seed=0, batch_invariant=True,
                               enable_lora=True, max_lora_rank=max(64, max(ranks)))
    else:  # test hook
        mod = __import__(a.backend); executor = mod.make_executor(); lora_sft = mod.make_trainers()[0]
    t0 = time.time()
    # 1. shared SFT data (same recipe as the block boundary), S0 and the base executor
    from agent_rsi.sftdata import collect_sft_data
    samples, info = collect_sft_data(L, h, executor, runner, a.bird, gold, None,
                                     lambda tag, att, q: sub_seed(a.seed, "sweep", tag, att, q), recipe=a.sft_recipe,
                                     fail_k=a.fail_k, fail_temp=a.fail_temp, fail_keep=a.fail_keep, k=a.k_e, temp=a.sft_temp)
    log(f"SFT data: {info}")
    if not samples:
        sys.exit("no SFT samples: nothing to sweep")
    # 2. one LoRA SFT per (learning rate, rank), engine asleep; same data, same seed for every candidate
    executor.sleep()
    from agent_rsi.trainproc import gpu_used_gb, wait_gpu_release
    asleep_gb = gpu_used_gb()
    stats = {}
    for lr, r in cands:
        d = os.path.join(out, "adapters", f"lr_{lab(lr, r)}")
        stats[(lr, r)] = lora_sft(a.executor, None, samples, d, lr=lr, seed=sub_seed(a.seed, "sweep-train"), r=r, alpha=2 * r, log=log)
        stats[(lr, r)]["dir"] = d
        log(f"lr {lr:g} rank {r}: {stats[(lr, r)]}")
    if asleep_gb is not None:
        wait_gpu_release(asleep_gb + 1.5, log=log)
    executor.wake()
    # 3. base and every adapter on the same fixed D draw
    dev = random.Random(sub_seed(a.seed, "sweep-dev")).sample(D, a.m)
    jobs = [{"item": it, "harness": h, "tag": "base", "lora": None} for it in dev]
    for lr, r in cands:
        jobs += [{"item": it, "harness": h, "tag": lab(lr, r), "lora": stats[(lr, r)]["dir"]} for it in dev]
    res = run_jobs(jobs, executor, runner, a.bird, gold)
    vec = {}
    for x in res:
        vec.setdefault(x["tag"], {})[x["qid"]] = int(x["correct"])
    base = [vec["base"][it["qid"]] for it in dev]
    base_acc = sum(base) / a.m
    acc = {c: sum(vec[lab(*c)].values()) / a.m for c in cands}
    best = max(cands, key=lambda c: (acc[c], -c[0], -c[1]))  # highest pass@1; ties -> smaller lr, then smaller rank
    ref = cands[0]                                            # smallest rank (and smallest lr): reference for rank contrasts
    ref_vec = [vec[lab(*ref)][it["qid"]] for it in dev]
    rows = []
    with open(os.path.join(out, "lr_sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        for c in cands:
            cv = [vec[lab(*c)][it["qid"]] for it in dev]
            p, npos, nneg, gain, _ = sign_flip_p(base, cv)
            pr, rpos, rneg, rgain, _ = sign_flip_p(ref_vec, cv)
            s_ = stats[c]
            row = {"lr": f"{c[0]:g}", "rank": c[1], "alpha": 2 * c[1], "sft_samples": s_["samples"], "completion_tokens": s_["completion_tokens"],
                   "loss_first": s_["loss_first"], "loss_last": s_["loss_last"], "train_time_s": s_["time_s"],
                   "math_sdpa": int(s_["math_sdpa"]), "adapter_hash": s_["hash"][:16], "pass_at_1": round(acc[c], 4),
                   "gain_vs_base": round(gain, 4), "n_pos": npos, "n_neg": nneg, "p_vs_base": round(p, 6),
                   "gain_vs_ref": round(rgain, 4), "pos_vs_ref": rpos, "neg_vs_ref": rneg, "p_vs_ref": round(pr, 6),
                   "selected": int(c == best)}
            w.writerow(row); rows.append(row)
    summary = {"run_id": a.run_id, "seed": a.seed, "lrs": [f"{x:g}" for x in lrs], "ranks": ranks, "m": a.m,
               "base_pass_at_1": round(base_acc, 4), "pass_at_1": {lab(*c): round(acc[c], 4) for c in cands},
               "selected": {"lr": f"{best[0]:g}", "rank": best[1]}, "selected_lr": f"{best[0]:g}", "sft_data": info,
               "D_sha256": file_hash(os.path.join(a.splits, "visible", "D.jsonl")),
               "elapsed_min": round((time.time() - t0) / 60, 1), "created": datetime.datetime.now().isoformat(timespec="seconds")}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print("\n=== LR SWEEP BEGIN ===")
    print(f"SFT data: {info} | fixed D draw m={a.m} seed={a.seed} | alpha = 2 x rank")
    print(f"base pass@1 {base_acc:.3f}")
    for c, row in zip(cands, rows):
        print(f"lr {c[0]:g} rank {c[1]:3d}: pass@1 {acc[c]:.3f} (gain {acc[c] - base_acc:+.3f}, p {row['p_vs_base']:.4f})"
              + (f" | vs rank {ref[1]}: {row['gain_vs_ref']:+.3f} ({row['pos_vs_ref']} wins / {row['neg_vs_ref']} losses, p {row['p_vs_ref']:.4f})" if multi and c != ref else "")
              + f" | loss {stats[c]['loss_first']} -> {stats[c]['loss_last']} | train {stats[c]['time_s']}s")
    print(f"selected: lr {best[0]:g}, rank {best[1]}" + ("" if multi else f"  (use --sft-lr {best[0]:g} in run_loop.py; record it in the pre-registration)"))
    print(f"elapsed {summary['elapsed_min']} min")
    print("=== LR SWEEP END ===")


if __name__ == "__main__":
    main()
