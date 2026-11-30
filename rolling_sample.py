#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rolling truth sample for HS8 (pre-registered 2026-11-03): prospective validity of the single-step gate metric.

  python rolling_sample.py build --out runs/rolling            # samples from the four factorial conditions, blocks 1-3
  python rolling_sample.py eval  --out runs/rolling --chunk 5  # O only; resumable; reuses tier-1 results

build: for every run of M, M-noP, M-noE and M-h (F_M_s*, F_MnoP_s*, F_MnoE_s*, F_Mh_s*), blocks 1-3, draws k = 6 valid,
non-duplicate candidates per (run, block) without replacement, with a seed derived from (--seed, run, block); fewer
than k valid candidates -> all of them. Units ("harness + executor adapter at that round") and the round parents are
built exactly as in tier1_pool.build, so unit keys coincide with the tier-1 pool. Each sampled candidate keeps the
gate decision the run actually made (gate_pass), whether it was accepted, and its dev gain, read from candidates.csv.
eval: evaluates each needed unit on O only (D is not needed: the gate decision is already logged). Units already
evaluated in the tier-1 pool (runs/tier1/pool_eval.jsonl.gz) are copied, not re-run. Output: rolling_eval.jsonl.gz,
one row per unit {"unit", "O": {"correct", "state"}, "source": "tier1" | "eval"}."""
import argparse
import csv
import glob
import gzip
import hashlib
import json
import os
import random
import time

from tier1_pool import Harness, STATE_CODE, _jsonl, resolve_adapter, unit_key

CONDITION_PREFIXES = ("F_M_s", "F_MnoP_s", "F_MnoE_s", "F_Mh_s")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _seed(base, run, block):
    return int(hashlib.sha256(f"{base}|{os.path.basename(run.rstrip('/'))}|{block}".encode()).hexdigest()[:12], 16)


def _runs(a):
    if a.runs:
        return [r.rstrip("/") for r in a.runs.split(",")]
    runs = sorted(d for p in CONDITION_PREFIXES for d in glob.glob(os.path.join(a.root, p + "*"))
                  if os.path.exists(os.path.join(d, "final_harness.json")))
    return runs


def build(a):
    blocks = {int(b) for b in a.blocks.split(",")}
    samples, units, per_rb, short = [], {}, {}, []
    runs = _runs(a)
    for run in runs:
        man = json.load(open(os.path.join(run, "run_manifest.json"), encoding="utf-8"))
        rpb = man["args"]["rounds"]
        props = {}
        for p in _jsonl(os.path.join(run, "proposals.jsonl")):
            props.setdefault(p["round"], []).append(p)
        rows = {(int(r["round"]), r["candidate_id"]): r
                for r in csv.DictReader(open(os.path.join(run, "candidates.csv"), encoding="utf-8"))}
        accepted = {int(r["round"]): r["accepted_id"] for r in csv.DictReader(open(os.path.join(run, "rounds.csv"), encoding="utf-8"))}
        parent = Harness().to_dict()
        pool_by_block = {}
        for rnd in sorted(props):
            block = (rnd - 1) // rpb + 1
            ps = props[rnd]
            any_row = next((rows[(rnd, p["id"])] for p in ps if (rnd, p["id"]) in rows), {})
            ex_ad = resolve_adapter(run, "executor", any_row.get("executor_ckpt"))
            if block in blocks:
                pk = unit_key(parent, ex_ad)
                for p in ps:
                    if not p["valid"] or p.get("dup_of"):
                        continue
                    row = rows.get((rnd, p["id"]), {})
                    pool_by_block.setdefault(block, []).append({
                        "run": run, "condition": man["condition"], "seed": man["seed"], "block": block, "round": rnd,
                        "id": p["id"], "slot": p["slot"], "unit": unit_key(p["harness"], ex_ad), "harness": p["harness"],
                        "parent": pk, "parent_harness": parent, "adapter": ex_ad,
                        "gate_pass": int(row.get("gate_pass") or 0), "accepted": int(row.get("accepted") or 0),
                        "dev_gain": float(row["dev_gain"]) if row.get("dev_gain") not in (None, "") else None})
            acc = accepted.get(rnd)
            if acc:
                parent = next(p["harness"] for p in ps if p["id"] == acc)
        for block in sorted(blocks):
            cands = pool_by_block.get(block, [])
            rng = random.Random(_seed(a.seed, run, block))
            pick = rng.sample(cands, a.k) if len(cands) > a.k else list(cands)
            per_rb[(run, block)] = len(pick)
            if len(pick) < a.k:
                short.append((os.path.basename(run), block, len(pick)))
            for c in pick:
                units.setdefault(c["unit"], {"harness": c.pop("harness"), "adapter": c["adapter"]})
                units.setdefault(c["parent"], {"harness": c.pop("parent_harness"), "adapter": c["adapter"]})
                c.pop("harness", None); c.pop("parent_harness", None)
                samples.append(c)
    os.makedirs(a.out, exist_ok=True)
    reuse = set()
    t1 = os.path.join(a.tier1, "pool_eval.jsonl.gz")
    if os.path.exists(t1):
        have = {json.loads(l)["unit"] for l in gzip.open(t1, "rt", encoding="utf-8")}
        reuse = set(units) & have
    json.dump({"samples": samples, "units": units, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(a)},
              open(os.path.join(a.out, "rolling.json"), "w", encoding="utf-8"), ensure_ascii=False)
    to_eval = len(units) - len(reuse)
    print(f"rolling sample: {len(runs)} runs x {len(blocks)} blocks, {len(samples)} sampled candidates "
          f"(k = {a.k} per run and block; {len(short)} run-blocks had fewer), {len(units)} distinct units incl. parents, "
          f"{len(reuse)} reused from tier 1, {to_eval} to evaluate on O -> about {to_eval * a.sec_per_unit / 3600:.1f} GPU-hours")
    for r, b, n in short:
        print(f"   short: {r} block {b}: {n} valid candidates")


def evaluate(a):
    from signal_audit import state
    from agent_rsi.executor import run_jobs
    from agent_rsi.sqlexec import SQLRunner
    from tier1_pool import _executor
    from agent_rsi.common import load_jsonl
    R = json.load(open(os.path.join(a.out, "rolling.json"), encoding="utf-8"))
    out = os.path.join(a.out, "rolling_eval.jsonl.gz")
    done = {json.loads(l)["unit"] for l in gzip.open(out, "rt", encoding="utf-8")} if os.path.exists(out) else set()
    t1 = os.path.join(a.tier1, "pool_eval.jsonl.gz")
    copied = 0
    if os.path.exists(t1):
        with gzip.open(out, "at", encoding="utf-8") as f:
            for l in gzip.open(t1, "rt", encoding="utf-8"):
                row = json.loads(l)
                if row["unit"] in R["units"] and row["unit"] not in done:
                    f.write(json.dumps({"unit": row["unit"], "O": row["O"], "source": "tier1"}) + "\n")
                    done.add(row["unit"]); copied += 1
    todo = [k for k in R["units"] if k not in done]
    log(f"{len(R['units'])} units, {copied} copied from tier 1 now, {len(todo)} still to evaluate on O")
    if not todo:
        return
    O = load_jsonl(os.path.join(a.splits, "hidden", "O.jsonl"))
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    executor = _executor(a)
    runner = SQLRunner(a.bird, a.timeout, a.workers)
    for i in range(0, len(todo), a.chunk):
        chunk = todo[i:i + a.chunk]; t0 = time.time(); jobs = []
        for k in chunk:
            u = R["units"][k]
            jobs += [{"item": it, "harness": Harness(**u["harness"]), "tag": k, "lora": u["adapter"]} for it in O]
        by = {}
        for x in run_jobs(jobs, executor, runner, a.bird, gold):
            by.setdefault(x["tag"], {})[x["qid"]] = x
        secs = (time.time() - t0) / len(chunk)
        with gzip.open(out, "at", encoding="utf-8") as f:
            for k in chunk:
                rec = by[k]
                f.write(json.dumps({"unit": k, "source": "eval", "sec": round(secs, 2),
                                    "O": {"correct": "".join("1" if rec[it["qid"]]["correct"] else "0" for it in O),
                                          "state": "".join(STATE_CODE[state(rec[it["qid"]])] for it in O)}}) + "\n")
        log(f"evaluated {min(i + a.chunk, len(todo))}/{len(todo)} ({secs:.0f} s per unit)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval"])
    ap.add_argument("--out", required=True); ap.add_argument("--root", default="runs"); ap.add_argument("--runs", default=None)
    ap.add_argument("--tier1", default="runs/tier1"); ap.add_argument("--blocks", default="1,2,3")
    ap.add_argument("--k", type=int, default=6); ap.add_argument("--seed", default="HS8-2026-11-03")
    ap.add_argument("--sec-per-unit", type=float, default=80.0, help="O-only seconds per unit, for the build estimate")
    ap.add_argument("--bird", default="/root/autodl-tmp/bird"); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--executor", default="/root/autodl-tmp/models/Qwen3-4B"); ap.add_argument("--exec-util", type=float, default=0.85)
    ap.add_argument("--timeout", type=float, default=30.0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    {"build": build, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
