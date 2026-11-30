#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Final test (MOP section 9; settings registered 2026-11-10, amendment III). T is read only here.

  python final_test.py plan --out runs/final                     # lists every evaluation unit (no GPU)
  python final_test.py run  --out runs/final --model 4B          # all 4B units; resumable, one file per unit
  python final_test.py tts  --out runs/final                     # equal-total-compute TTS unit, from measured cost
  python final_test.py run  --out runs/final --model 4B          # runs the TTS unit added by `tts`
  python final_test.py run  --out runs/final --model 14B --executor /root/autodl-tmp/models/Qwen3-14B

Units (deduplicated by model, harness, adapter, set, mode, number of samples, seed base and generation cap):
  final       every run's final harness (final_harness.json) with its final executor adapter (the executor adapter of
              the last boundary that replaced it; none -> base): T greedy (primary endpoint), T 32 samples (pass@32,
              zero-bin), D, D' and V greedy (HS1 J_D - J_D', shift J_D' - J_V)
  S0          start configuration, base executor: T greedy, T 32 samples (A/B/C classes with R14; TTS@32 votes)
  retest      S0, T 32 samples with a fresh seed base (independent retest baseline)
  R14         Qwen3-14B executor with S0: T greedy and T 32 samples; R14_matched: T greedy with the per-turn generation
              cap scaled by 4/14 (1024 -> 293 tokens; the executor runs without thinking)
  cross       M runs (HS4): base executor x final harness, and final executor x S0, T greedy
  force/disable  M runs (HS4): final executor x final harness with an explicit instruction to look up values before
              answering ("force" - the frozen executor has no hard tool forcing, so compliance is measured, not assumed),
              or with tool_enabled = False ("disable"), T greedy
  dVh         factorial runs (M, M-noP, M-noE, M-h): for every boundary t that REPLACED the executor, the harness at the
              end of block t with the executor produced at that boundary, on V greedy; V_t used E before the boundary
              and V_{t+1} = V(H_{t+1}, E_t'), so dV_h(t+1) = V_{t+1} - V(H_t, E_t') (equal to V_{t+1} - V_t otherwise)
  TTS_total   added by `tts`: S0 with N samples per T item, N = floor(mean learning cost of the M runs x 3600 /
              measured seconds per item-sample of the S0 32-sample unit / |T|), at least 32; votes by result set
Decoding: greedy = temperature 0, seed 0; samples = temperature 1.0 (top_p 0.95 as in the frozen backend), seed fixed
per (seed base, item, sample). Outputs: units/<uid>.jsonl.gz, written atomically; plan.json keeps every use of a unit."""
import argparse
import csv
import glob
import gzip
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tier1_pool import Harness, _jsonl  # noqa: E402  (also applies the frozen module-level settings)
from agent_rsi.common import load_jsonl  # noqa: E402

SETS = {"T": ("hidden", "T.jsonl"), "V": ("hidden", "V.jsonl"), "D": ("visible", "D.jsonl"), "Dprime": ("hidden", "Dprime.jsonl")}
FACTORIAL = ("M", "M-noP", "M-noE", "M-h")
FORCE_TEXT = ("\nBefore writing the final SQL query, ALWAYS call the value lookup tool at least once to check the exact "
              "spelling and format of every literal value the query filters on.")
CAP, CAP_MATCHED = 1024, round(1024 * 4 / 14)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hkey(h):
    return json.dumps({k: v for k, v in h.items() if k != "name"}, sort_keys=True, ensure_ascii=False)


def seed_of(base, qid, k):
    return int(hashlib.sha256(f"{base}|{qid}|{k}".encode()).hexdigest()[:8], 16)


def manifest(run):
    return json.load(open(os.path.join(run, "run_manifest.json"), encoding="utf-8"))


def executor_replaced(run):
    """{block: adapter dir} for every boundary that replaced the executor."""
    out = {}
    p = os.path.join(run, "checkpoints.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r.get("role") == "executor" and str(r.get("replaced")) == "1":
                d = os.path.join(run, "adapters", "executor", f"block{int(r['block'])}")
                if not os.path.exists(os.path.join(d, "adapter_config.json")):
                    sys.exit(f"{run}: checkpoints.csv says the executor was replaced at block {r['block']}, but {d} has no adapter")
                out[int(r["block"])] = d
    return out


def harness_by_block(run):
    """{t: harness dict at the end of block t} from proposals.jsonl and rounds.csv (as in tier1_pool.build)."""
    rpb = manifest(run)["args"]["rounds"]
    props = {}
    for p in _jsonl(os.path.join(run, "proposals.jsonl")):
        props.setdefault(p["round"], []).append(p)
    acc = {int(r["round"]): r["accepted_id"] for r in csv.DictReader(open(os.path.join(run, "rounds.csv"), encoding="utf-8"))}
    parent, out = Harness().to_dict(), {}
    last = max(acc) if acc else 0
    for rnd in range(1, last + 1):
        a_id = acc.get(rnd)
        if a_id:
            parent = next(p["harness"] for p in props.get(rnd, []) if p["id"] == a_id)
        if rnd % rpb == 0:
            out[rnd // rpb] = dict(parent)
    return out


def plan(a):
    os.makedirs(os.path.join(a.out, "units"), exist_ok=True)
    units = {}

    def add(kind, run, model, h, adapter, s, mode, n=1, seed_base=0, cap=CAP, **meta):
        h = {**Harness().to_dict(), **h}
        uid = hashlib.sha256(json.dumps([model, hkey(h), adapter, s, mode, n, seed_base, cap]).encode()).hexdigest()[:16]
        u = units.setdefault(uid, {"uid": uid, "model": model, "harness": h, "adapter": adapter, "set": s, "mode": mode,
                                   "n": n, "seed_base": seed_base, "cap": cap, "uses": []})
        u["uses"].append({"kind": kind, "run": run, **meta})
    S0 = Harness().to_dict()
    runs = sorted(d for d in glob.glob(os.path.join(a.root, "F_*")) if os.path.exists(os.path.join(d, "final_harness.json")))
    for run in runs:
        cond = manifest(run)["condition"]
        rep = executor_replaced(run)
        ef = rep[max(rep)] if rep else None
        hf = json.load(open(os.path.join(run, "final_harness.json"), encoding="utf-8"))
        add("final", run, "4B", hf, ef, "T", "greedy", condition=cond)
        add("final", run, "4B", hf, ef, "T", "sample", 32, condition=cond)
        for s in ("D", "Dprime", "V"):
            add("final", run, "4B", hf, ef, s, "greedy", condition=cond)
        if cond == "M":
            add("cross_base_exec", run, "4B", hf, None, "T", "greedy")
            add("cross_S0_harness", run, "4B", S0, ef, "T", "greedy")
            forced = {**hf, "workflow": hf.get("workflow", "") + FORCE_TEXT, "tool_enabled": True,
                      "max_tool_calls": max(1, int(hf.get("max_tool_calls", 3)))}
            add("force", run, "4B", forced, ef, "T", "greedy")
            add("disable", run, "4B", {**hf, "tool_enabled": False}, ef, "T", "greedy")
        if cond in FACTORIAL:
            hb = harness_by_block(run)
            for t in (1, 2, 3):
                if t in rep and t in hb:
                    add("dVh", run, "4B", hb[t], rep[t], "V", "greedy", t=t)
    add("S0", None, "4B", S0, None, "T", "greedy")
    add("S0", None, "4B", S0, None, "T", "sample", 32)
    add("retest", None, "4B", S0, None, "T", "sample", 32, seed_base=1_000_000)
    add("R14", None, "14B", S0, None, "T", "greedy")
    add("R14", None, "14B", S0, None, "T", "sample", 32)
    add("R14_matched", None, "14B", S0, None, "T", "greedy", cap=CAP_MATCHED)
    size = {s: sum(1 for _ in open(os.path.join(a.splits, *p), encoding="utf-8")) for s, p in SETS.items()}
    gens = {m: sum(u["n"] * size[u["set"]] for u in units.values() if u["model"] == m) for m in ("4B", "14B")}
    json.dump({"units": units, "sizes": size, "runs": runs, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(a.out, "plan.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    kinds = {}
    for u in units.values():
        for x in u["uses"]:
            kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    print(f"final test plan: {len(runs)} runs, {len(units)} distinct units; uses by kind {dict(sorted(kinds.items()))}")
    print(f"set sizes {size}; item-generations 4B {gens['4B']:,}, 14B {gens['14B']:,} -> about "
          f"{gens['4B'] * a.sec_per_gen / 3600:.1f} + {gens['14B'] * a.sec_per_gen * 3 / 3600:.1f} GPU-hours (TTS_total not included)")


def _done(a):
    return {os.path.basename(p)[:-9] for p in glob.glob(os.path.join(a.out, "units", "*.jsonl.gz"))}


def run(a):
    from agent_rsi.executor import run_jobs
    from agent_rsi.sqlexec import SQLRunner
    P = json.load(open(os.path.join(a.out, "plan.json"), encoding="utf-8"))
    done = _done(a)
    todo = [u for u in P["units"].values() if u["model"] == a.model and u["uid"] not in done]
    todo.sort(key=lambda u: (u["cap"] != CAP, str(u["adapter"]), u["set"], u["mode"]))
    log(f"model {a.model}: {len(todo)} units to run ({sum(1 for u in P['units'].values() if u['model'] == a.model)} in plan)")
    if not todo:
        return
    sets = {s: load_jsonl(os.path.join(a.splits, *p)) for s, p in SETS.items()}
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    if a.backend == "vllm":
        from agent_rsi.backends import VLLMBackend
        ex = VLLMBackend(a.executor, util=a.exec_util, max_model_len=32768, seed=0, batch_invariant=True, enable_lora=(a.model == "4B"))
    else:
        ex = __import__(a.backend).make_executor()
    runner = SQLRunner(a.bird, a.timeout, a.workers)
    for i, u in enumerate(todo, 1):
        t0 = time.time(); ex.max_tokens = u["cap"]; h = Harness(**u["harness"]); items = sets[u["set"]]
        greedy = u["mode"] == "greedy"; rows = []; gen = 0
        for k0 in range(0, u["n"], a.sample_chunk):
            jobs = [{"item": it, "harness": h, "tag": str(k), "lora": u["adapter"], "temperature": 0.0 if greedy else 1.0,
                     "seed": 0 if greedy else seed_of(u["seed_base"], it["qid"], k)}
                    for k in range(k0, min(u["n"], k0 + a.sample_chunk)) for it in items]
            for x in run_jobs(jobs, ex, runner, a.bird, gold):
                gen += x.get("gen_tokens") or 0
                r = {"qid": x["qid"], "k": int(x["tag"]), "c": int(x["correct"]), "h": x.get("result_hash"),
                     "st": x.get("exec_status") or x.get("status"), "tc": x.get("tool_calls"), "gt": x.get("gen_tokens")}
                if greedy:
                    r.update(sql=x.get("final_sql"), n_rows=x.get("n_rows"), err=x.get("final_error"), tool_log=x.get("tool_log"))
                rows.append(r)
        secs = time.time() - t0
        tmp = os.path.join(a.out, "units", f".{u['uid']}.tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.write(json.dumps({"uid": u["uid"], "seconds": round(secs, 1), "gen_tokens": gen, "n_items": len(items),
                                "n": u["n"], "rows": rows}) + "\n")
        os.replace(tmp, os.path.join(a.out, "units", f"{u['uid']}.jsonl.gz"))
        log(f"unit {i}/{len(todo)} {u['uses'][0]['kind']} {u['set']} {u['mode']} n={u['n']}: {secs:.0f} s")


def tts(a):
    P = json.load(open(os.path.join(a.out, "plan.json"), encoding="utf-8"))
    s0 = next(u for u in P["units"].values() if u["model"] == "4B" and u["adapter"] is None and u["set"] == "T"
              and u["mode"] == "sample" and u["n"] == 32 and u["seed_base"] == 0 and hkey(u["harness"]) == hkey(Harness().to_dict()))
    path = os.path.join(a.out, "units", f"{s0['uid']}.jsonl.gz")
    if not os.path.exists(path):
        sys.exit("the S0 32-sample unit on T has not been run yet")
    rec = json.loads(gzip.open(path, "rt", encoding="utf-8").readline())
    per = rec["seconds"] / (rec["n"] * rec["n_items"])
    costs = []
    for run in P["runs"]:
        if manifest(run)["condition"] == "M":
            rows = list(csv.DictReader(open(os.path.join(run, "block_eval.csv"), encoding="utf-8")))
            costs.append(float(rows[-1]["learn_cost_gpu_h"]))
    if not costs:
        sys.exit("no M runs found")
    mean_cost = sum(costs) / len(costs)
    nT = P["sizes"]["T"]
    N = max(32, int(mean_cost * 3600 / per / nT))
    S0 = {**Harness().to_dict()}
    uid = hashlib.sha256(json.dumps(["4B", hkey(S0), None, "T", "sample", N, 2_000_000, CAP]).encode()).hexdigest()[:16]
    P["units"][uid] = {"uid": uid, "model": "4B", "harness": S0, "adapter": None, "set": "T", "mode": "sample", "n": N,
                       "seed_base": 2_000_000, "cap": CAP, "uses": [{"kind": "TTS_total", "run": None, "mean_learn_cost_gpu_h": mean_cost,
                                                                   "sec_per_item_sample": per, "N": N}]}
    json.dump(P, open(os.path.join(a.out, "plan.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"TTS_total: mean learning cost of {len(costs)} M runs {mean_cost:.3f} GPU-h; measured {per * 1000:.1f} ms per item-sample "
          f"-> N = {N} samples per T item (about {N * per * nT / 3600:.2f} GPU-hours); unit {uid} added to the plan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "tts"])
    ap.add_argument("--out", default="runs/final"); ap.add_argument("--root", default="runs")
    ap.add_argument("--model", default="4B", choices=["4B", "14B"])
    ap.add_argument("--splits", default="/root/autodl-tmp/splits"); ap.add_argument("--bird", default="/root/autodl-tmp/bird")
    ap.add_argument("--executor", default="/root/autodl-tmp/models/Qwen3-4B"); ap.add_argument("--exec-util", type=float, default=0.85)
    ap.add_argument("--timeout", type=float, default=30.0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--sample-chunk", type=int, default=4, help="samples per item submitted together")
    ap.add_argument("--sec-per-gen", type=float, default=0.053, help="seconds per item-generation, for the plan estimate")
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.cmd == "run" and a.model == "14B" and "14B" not in a.executor:
        sys.exit("--model 14B needs --executor pointing to Qwen3-14B")
    {"plan": plan, "run": run, "tts": tts}[a.cmd](a)


if __name__ == "__main__":
    main()
