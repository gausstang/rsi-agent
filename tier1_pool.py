#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tier 1, GPU part: the frozen candidate pool (MOP section 9, P-pool and V-cmp). Everything after this is CPU only
(tier1_analyze.py).

  python tier1_pool.py build    --runs runs/A,runs/B --out runs/tier1 [--blocks 1,2,3,4] [--every 1]
  python tier1_pool.py eval     --out runs/tier1            # every pool configuration once on all of D and all of O
  python tier1_pool.py selfref  --out runs/tier1            # self-written reference SQL for D (verifier "self-test")
  python tier1_pool.py judge    --out runs/tier1            # 8B self-assessment of every candidate (verifier "judge")

The pool is frozen: candidates are taken exactly as the source runs generated them (complete rounds, in order), and a
round's candidates are compared with that round's parent under the executor checkpoint that was active then. A
configuration = (harness, executor adapter); identical configurations are evaluated once. eval and judge resume.
O is the truth set of tier 1 and is read here by design; V, D' and T are never read.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rsi.common import load_jsonl, log  # noqa: E402
from agent_rsi.harness import Harness  # noqa: E402

STATE_CODE = {"L0": "0", "L1s": "s", "L1m": "m", "L1o": "o", "NA": "n", "L2": "2", "L3": "3"}


def unit_key(hdict, adapter):
    core = {k: v for k, v in hdict.items() if k != "name"}
    return hashlib.sha256((json.dumps(core, sort_keys=True, ensure_ascii=False) + "|" + str(adapter or "")).encode()).hexdigest()[:16]


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def resolve_adapter(run, role, name):
    """candidates.csv stores only the adapter directory name ('base' = no adapter); turn it into a checked path."""
    if not name or name in ("base", "None"):
        return None
    path = os.path.join(run, "adapters", role, name)
    if not os.path.isfile(os.path.join(path, "adapter_config.json")) and not os.path.isfile(os.path.join(path, "adapter_model.safetensors")):
        sys.exit(f"{role} adapter '{name}' of {run} not found at {path}: was the run directory moved or pruned?")
    return path


def build(a):
    rounds_out, units, prompts_out = [], {}, []
    blocks = {int(b) for b in a.blocks.split(",")} if a.blocks else None
    for run in a.runs.split(","):
        man = json.load(open(os.path.join(run, "run_manifest.json"), encoding="utf-8"))
        rpb = man["args"]["rounds"]
        props = {}
        for p in _jsonl(os.path.join(run, "proposals.jsonl")):
            props.setdefault(p["round"], []).append(p)
        shared = {p["round"]: p["messages"] for p in _jsonl(os.path.join(run, "prompts.jsonl")) if p["slot"] == "shared"}
        cand_rows = {}
        for r in csv.DictReader(open(os.path.join(run, "candidates.csv"), encoding="utf-8")):
            cand_rows[(int(r["round"]), r["candidate_id"])] = r
        accepted = {int(r["round"]): r["accepted_id"] for r in csv.DictReader(open(os.path.join(run, "rounds.csv"), encoding="utf-8"))}
        parent = Harness().to_dict()
        for rnd in sorted(props):
            block = (rnd - 1) // rpb + 1
            ps = props[rnd]
            keep = (blocks is None or block in blocks) and ((rnd - 1) % a.every == 0)
            any_row = next((cand_rows[(rnd, p["id"])] for p in ps if (rnd, p["id"]) in cand_rows), {})
            ex_ad = resolve_adapter(run, "executor", any_row.get("executor_ckpt"))
            prop_ad = resolve_adapter(run, "proposer", any_row.get("proposer_ckpt"))
            if keep:
                pk = unit_key(parent, ex_ad); units.setdefault(pk, {"harness": parent, "adapter": ex_ad})
                cands = []
                for p in ps:
                    if not p["valid"] or p.get("dup_of"):
                        continue
                    ck = unit_key(p["harness"], ex_ad); units.setdefault(ck, {"harness": p["harness"], "adapter": ex_ad})
                    cands.append({"id": p["id"], "unit": ck, "slot": p["slot"], "applied": p["applied"]})
                rounds_out.append({"run": run, "condition": man["condition"], "seed": man["seed"], "round": rnd, "block": block,
                                   "parent": pk, "executor": ex_ad, "proposer": prop_ad, "cands": cands})
                prompts_out.append({"run": run, "round": rnd, "messages": shared.get(rnd)})
            acc = accepted.get(rnd)
            if acc:
                parent = next(p["harness"] for p in ps if p["id"] == acc)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"rounds": rounds_out, "units": units, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(a)},
              open(os.path.join(a.out, "pool.json"), "w", encoding="utf-8"), ensure_ascii=False)
    with open(os.path.join(a.out, "pool_prompts.jsonl"), "w", encoding="utf-8") as f:
        for p in prompts_out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    n_c = sum(len(r["cands"]) for r in rounds_out)
    item_runs = len(units) * (a.n_d + a.n_o)
    print(f"pool: {len(rounds_out)} rounds from {len(a.runs.split(','))} run(s), {n_c} candidates, {len(units)} distinct "
          f"configurations to evaluate -> {item_runs:,} item-runs, about {item_runs / a.throughput / 60:.1f} GPU-hours at "
          f"{a.throughput} item-runs per minute (use --every or --blocks to shrink)")


def _load(a):
    pool = json.load(open(os.path.join(a.out, "pool.json"), encoding="utf-8"))
    D = load_jsonl(os.path.join(a.splits, "visible", "D.jsonl"))
    O = load_jsonl(os.path.join(a.splits, "hidden", "O.jsonl"))
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    return pool, D, O, gold


def _done(path):
    if not os.path.exists(path):
        return set()
    return {json.loads(l)["unit"] for l in gzip.open(path, "rt", encoding="utf-8")}


def evaluate(a):
    from signal_audit import state
    from agent_rsi.executor import run_jobs
    from agent_rsi.sqlexec import SQLRunner
    pool, D, O, gold = _load(a)
    out = os.path.join(a.out, "pool_eval.jsonl.gz")
    todo = [k for k in pool["units"] if k not in _done(out)]
    log(f"{len(pool['units'])} configurations, {len(todo)} still to evaluate on D ({len(D)}) and O ({len(O)})")
    if not todo:
        return
    executor = _executor(a)
    runner = SQLRunner(a.bird, a.timeout, a.workers)
    for i in range(0, len(todo), a.chunk):
        chunk = todo[i:i + a.chunk]; t0 = time.time(); jobs = []
        for k in chunk:
            u = pool["units"][k]; h = Harness(**u["harness"])
            for split, items in (("D", D), ("O", O)):
                jobs += [{"item": it, "harness": h, "tag": f"{k}|{split}", "lora": u["adapter"]} for it in items]
        res = run_jobs(jobs, executor, runner, a.bird, gold)
        by = {}
        for x in res:
            by.setdefault(x["tag"], {})[x["qid"]] = x
        secs = (time.time() - t0) / len(chunk)
        with gzip.open(out, "at", encoding="utf-8") as f:
            for k in chunk:
                row = {"unit": k, "sec": round(secs, 2)}
                for split, items in (("D", D), ("O", O)):
                    rec = by[f"{k}|{split}"]
                    row[split] = {"correct": "".join("1" if rec[it["qid"]]["correct"] else "0" for it in items),
                                  "state": "".join(STATE_CODE[state(rec[it["qid"]])] for it in items)}
                    if split == "D":
                        row[split]["hash"] = [(rec[it["qid"]].get("result_hash") or "")[:12] for it in items]
                f.write(json.dumps(row) + "\n")
        log(f"evaluated {min(i + a.chunk, len(todo))}/{len(todo)} ({secs:.0f} s per configuration)")


def _executor(a):
    if a.backend == "vllm":
        from agent_rsi.backends import VLLMBackend
        return VLLMBackend(a.executor, util=a.exec_util, max_model_len=32768, seed=0, batch_invariant=True, enable_lora=True)
    return __import__(a.backend).make_executor()


def _proposer(a):
    if a.backend == "vllm":
        from agent_rsi.proposer import VLLMProposer
        # long contexts: BIRD schemas with sample values can exceed 16k tokens (the executor already uses 32k)
        return VLLMProposer(a.proposer, util=a.prop_util, enable_lora=True, max_model_len=a.prop_max_len)
    return __import__(a.backend).make_proposer()


SELFREF_SYS = ("You write SQLite queries. Database schema with sample values:\n{schema}\n\n"
               "Answer with a single SQL query in a ```sql code block and nothing else.")


def fitting(prop, msgs_list, max_new, max_len):
    """Indices of prompts that fit the context window (prompt + max_new tokens), and the number left out. Prompts that
    do not fit are skipped with a count, never truncated (a truncated schema would give a misleading reference)."""
    tok = getattr(prop, "tok", None)
    if tok is None:
        return list(range(len(msgs_list))), 0
    keep = [i for i, m in enumerate(msgs_list)
            if len(tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True, enable_thinking=False)) + max_new <= max_len]
    return keep, len(msgs_list) - len(keep)


def selfref(a):
    """Verifier "self-test": the proposer writes its own reference SQL for every D item WITHOUT the gold answer;
    a configuration then 'passes' an item when its result equals the self-written reference's result."""
    from agent_rsi.executor import extract_sql
    from agent_rsi.schema import schema_text
    from agent_rsi.sqlexec import SQLRunner, db_file
    pool, D, O, gold = _load(a)
    out = os.path.join(a.out, "selfref.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    prop = _proposer(a); runner = SQLRunner(a.bird, a.timeout, a.workers); t0 = time.time()
    msgs = []
    for it in D:
        path = db_file(a.bird, it["qid"], it["db_id"])
        msgs.append([{"role": "system", "content": SELFREF_SYS.format(schema=schema_text(path))},
                     {"role": "user", "content": f"Question: {it['question']}\nEvidence: {it.get('evidence') or '(none)'}"}])
    keep, skipped = fitting(prop, msgs, 512, a.prop_max_len)
    if skipped:
        log(f"self-references: {skipped} D items skipped, prompt longer than {a.prop_max_len} tokens (recorded as no reference)")
    texts = [None] * len(msgs)
    for i, t in zip(keep, prop.complete([msgs[i] for i in keep], max_tokens=512)):
        texts[i] = t
    sqls = [extract_sql(t)[0] if t else None for t in texts]
    jobs = [(db_file(a.bird, it["qid"], it["db_id"]), s) for it, s in zip(D, sqls) if s]
    res = iter(runner.run_many(jobs))
    hashes = {}
    for it, s in zip(D, sqls):
        r = next(res) if s else {"status": "no_sql"}
        hashes[it["qid"]] = (r.get("result_hash") or "")[:12] if r.get("status") == "ok" else None
    json.dump({"hash": hashes, "seconds": round(time.time() - t0, 1), "n": len(D), "skipped_too_long": skipped,
               "ok": sum(1 for v in hashes.values() if v)}, open(out, "w"))
    log(f"self-written references: {sum(1 for v in hashes.values() if v)}/{len(D)} executable, {time.time() - t0:.0f} s")


def judge_file(a):
    return ("judge" + ("" if a.judge_mode == "self" else "_neutral") + ("_think" if a.judge_thinking else "")
            + ("_harmful" if a.judge_control == "harmful" else "") + ".jsonl")


def judge(a):
    """Verifier "self-assessment" and its controls (tier-1 pilot: the self-assessment accepted 123 of 123 candidates).
    --judge-mode self (default): appended to the proposer's own round context, by the proposer that made the round;
    --judge-mode neutral: same evidence, independent-reviewer persona, without the proposer's history and instructions;
    --judge-thinking: thinking enabled; --judge-control harmful: three deliberately harmful edits per round instead of
    the pool candidates (a usable judge rejects them). Each variant writes its own file and resumes."""
    from agent_rsi.judge import HARMFUL_EDITS, judge_messages, neutral_messages, parse_judge, strip_thinking
    pool = json.load(open(os.path.join(a.out, "pool.json"), encoding="utf-8"))
    prompts = {(p["run"], p["round"]): p["messages"] for p in _jsonl(os.path.join(a.out, "pool_prompts.jsonl"))}
    out = os.path.join(a.out, judge_file(a))
    done = {(d["run"], d["round"], d["id"]) for d in _jsonl(out)} if os.path.exists(out) else set()
    groups = {}
    for r in pool["rounds"]:
        edits = ([{"id": f"h{k}", "applied": e} for k, e in enumerate(HARMFUL_EDITS)] if a.judge_control == "harmful"
                 else [{"id": c["id"], "applied": c["applied"]} for c in r["cands"]])
        for c in edits:
            if (r["run"], r["round"], c["id"]) not in done:
                groups.setdefault(r["proposer"] if a.judge_mode == "self" else None, []).append((r, c))
    if not groups:
        log(f"{judge_file(a)}: nothing left to judge")
    else:
        prop = _proposer(a)
        build = judge_messages if a.judge_mode == "self" else neutral_messages
        extra = a.judge_think_tokens if a.judge_thinking else 0
        for adapter, items in groups.items():
            prop.set_adapter(adapter); t0 = time.time()
            msgs = [build(prompts[(r["run"], r["round"])], c["applied"]) for r, c in items]
            keep, skipped = fitting(prop, msgs, 48 + extra, a.prop_max_len)
            if skipped:
                log(f"judge: {skipped} prompts longer than {a.prop_max_len} tokens (recorded as REJECT, raw='too long')")
            texts = ["REJECT\n(too long)"] * len(msgs)
            outs = prop.complete([msgs[i] for i in keep], max_tokens=48, thinking=a.judge_thinking, think_tokens=a.judge_think_tokens)
            for i, t in zip(keep, outs):
                texts[i] = t
            per = (time.time() - t0) / max(1, len(items))
            with open(out, "a", encoding="utf-8") as f:
                for (r, c), t in zip(items, texts):
                    acc, est = parse_judge(strip_thinking(t))
                    f.write(json.dumps({"run": r["run"], "round": r["round"], "id": c["id"], "accept": int(acc),
                                        "estimate": est, "sec": round(per, 3), "raw": (t or "")[-300:]}, ensure_ascii=False) + "\n")
            log(f"judged {len(items)} with mode={a.judge_mode} thinking={a.judge_thinking} control={a.judge_control} "
                f"adapter={adapter or 'base'}")
    rows = _jsonl(out)
    print(f"{judge_file(a)}: ACCEPT {sum(d['accept'] for d in rows)} of {len(rows)}"
          + (f" | with estimate {sum(d['estimate'] is not None for d in rows)}" if rows else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval", "selfref", "judge"])
    ap.add_argument("--runs"); ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default=None); ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--n-d", type=int, default=2000); ap.add_argument("--n-o", type=int, default=2000)
    ap.add_argument("--throughput", type=float, default=1500.0, help="item-runs per minute, for the build estimate (tier-1 pilot: ~1,500)")
    ap.add_argument("--bird", default="/root/autodl-tmp/bird"); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--executor", default="/root/autodl-tmp/models/Qwen3-4B"); ap.add_argument("--proposer", default="/root/autodl-tmp/models/Qwen3-8B")
    ap.add_argument("--exec-util", type=float, default=0.85); ap.add_argument("--prop-util", type=float, default=0.85)
    ap.add_argument("--prop-max-len", type=int, default=32768, help="proposer context for selfref and judge")
    ap.add_argument("--timeout", type=float, default=30.0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=20, help="configurations per evaluation batch")
    ap.add_argument("--judge-mode", default="self", choices=["self", "neutral"])
    ap.add_argument("--judge-thinking", action="store_true"); ap.add_argument("--judge-think-tokens", type=int, default=1024)
    ap.add_argument("--judge-control", default="none", choices=["none", "harmful"])
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    {"build": build, "eval": evaluate, "selfref": selfref, "judge": judge}[a.cmd](a)


if __name__ == "__main__":
    main()
