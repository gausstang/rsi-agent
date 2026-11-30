#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Closed-loop run for every training condition (MOP sections 6-8).

  python run_loop.py --run-id <id> --seed <s> --condition {M,M-noP,M-noE,M-h,M-E} [--no-tool]
                     [--blocks 4 --rounds 10 --k 8 --m 200] [--constrained --diversify] [--resume]

Condition   harness search   executor SFT   proposer DPO
M           yes              yes            yes
M-noP       yes              yes            no
M-noE       yes              no             yes
M-h         yes              no             no
M-E         no               yes            no      (pure LLM RSI: block boundaries only)

Round (MOP section 6): L_fb failures -> K proposals (slot directions, edit-size projection) -> fresh dev draw of m D
items -> parent + distinct candidates on the same items -> exact sign-flip test, BH, keep best passing candidate.
Block end (section 7): V evaluation; then, at blocks 1..B-1, the boundary: executor SFT data (answer-and-stop on L_fb),
engines sleep, executor LoRA SFT, proposer LoRA DPO on cumulative reliable pairs (if >= P_min), engines wake,
checkpoint gate for the new executor adapter (paired test on a fresh D draw), LoRA determinism check.
State is saved after every round and every block-end sub-step; --resume continues exactly where it stopped.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # strict determinism needs this before CUDA starts

import argparse  # noqa: E402
import gzip  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rsi.common import file_hash, load_jsonl, log  # noqa: E402
from agent_rsi.executor import run_jobs  # noqa: E402
from agent_rsi.gate import bh, choose, sign_flip_p  # noqa: E402
from agent_rsi.harness import Harness  # noqa: E402
from agent_rsi.proposer import SLOTS, build_prompt, changed_fields, parse_json, to_harness  # noqa: E402
from agent_rsi.dpodata import build_pairs  # noqa: E402
from agent_rsi.sftdata import collect_sft_data  # noqa: E402
from agent_rsi.sqlexec import SQLRunner  # noqa: E402

ROUND_COLS = ["run_id", "block", "round", "dev_seed", "m", "candidates_n", "accepted_id",
              "valid_n", "parent_acc", "t_propose_s", "t_eval_s", "t_fail_s"]
CAND_COLS = ["run_id", "block", "round", "candidate_id", "parent_id", "proposer_ckpt", "executor_ckpt", "diff_hash",
             "dev_gain", "dev_ci_low", "dev_ci_high", "accepted", "valid", "p_value", "bh_pass", "n_pos", "n_neg",
             "slot", "dup_of", "gate_pass"]
BLOCK_COLS = ["run_id", "block", "V_pass1", "accepted_n", "reliable_pairs", "ties", "executor_replaced",
              "learn_cost_gpu_h"]  # cumulative learning cost as in [78]: rounds + boundaries; V evaluation and loading excluded
PAIR_COLS = ["run_id", "block", "round", "cand_a", "cand_b", "diff", "ci_low", "ci_high", "label", "slot_a", "slot_b"]
CKPT_COLS = ["run_id", "role", "block", "ckpt_hash", "train_items_n", "replaced", "gate_p",
             "train_tokens_or_pairs", "loss_first", "loss_last", "time_s", "math_sdpa", "lora_det_mismatch", "note"]
CONDITIONS = {"M": (True, True, True), "M-noP": (True, True, False), "M-noE": (True, False, True),
              "M-h": (True, False, False), "M-E": (False, True, False),
              "M-judge": (True, True, True), "F-closed": (True, False, False)}  # search, train executor, train proposer
# harness gate per condition (MOP section 9 / proposal 5.2): "exec" = paired sign test on the dev draw + BH (default);
# "judge" = the round's proposer self-assesses each candidate (agent_rsi/judge.py, thinking off); the dev draw is still
# executed as a shadow log, used only for DPO pairs and analysis, never for acceptance; "blind" = no dev evaluation at
# all, one valid candidate accepted at random each round (with probability --blind-rate), no training
GATES = {"M-judge": "judge", "F-closed": "blind"}


def sub_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def append_csv(path, cols, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in cols})


def outcome(r):
    if r["status"] != "done":
        return {"format_fail": "no SQL produced", "no_answer": "ran out of turns", "overflow": "prompt too long"}.get(r["status"], r["status"])
    if r["exec_status"] != "ok":
        return f"execution {r['exec_status']}: {r['first_error'] or ''}"[:200]
    return "wrong result"


def gpu_used_gb():
    try:
        out = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True,
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.splitlines()[0]) / 1024
    except Exception:
        return None


DETAIL_KEYS = ("qid", "correct", "status", "exec_status", "n_rows", "final_error", "first_error", "tool_calls", "tool_log", "prompt_tokens",
               "corrections", "final_sql")


def write_detail(out, rows, **extra):
    """Per-item execution detail (signal audit: failure states, tool trigger and observation use). Gzip, appended."""
    with gzip.open(os.path.join(out, "items_detail.jsonl.gz"), "at", encoding="utf-8") as f:
        for x in rows:
            d = {k: x.get(k) for k in DETAIL_KEYS}
            d["final_sql"] = (d["final_sql"] or "")[:2000]
            d["first_error"] = (d["first_error"] or None) and str(d["first_error"])[:200]
            f.write(json.dumps({**extra, "tag": x.get("tag"), **d}, ensure_ascii=False, default=str) + "\n")


def edit_json(applied):
    return "```json\n" + json.dumps(applied, ensure_ascii=False, indent=1) + "\n```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--condition", default="M-h", choices=sorted(CONDITIONS))
    ap.add_argument("--bird", default="/root/autodl-tmp/bird"); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--executor", default="/root/autodl-tmp/models/Qwen3-4B"); ap.add_argument("--proposer", default="/root/autodl-tmp/models/Qwen3-8B")
    ap.add_argument("--blocks", type=int, default=4); ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--m", type=int, default=200); ap.add_argument("--q", type=float, default=0.10)
    ap.add_argument("--fail-sample", type=int, default=50); ap.add_argument("--fail-show", type=int, default=8)
    ap.add_argument("--bank", type=int, default=20); ap.add_argument("--think-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=30.0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--exec-util", type=float, default=0.55); ap.add_argument("--prop-util", type=float, default=0.30)
    ap.add_argument("--no-tool", action="store_true"); ap.add_argument("--no-v-eval", action="store_true")
    ap.add_argument("--max-fields", type=int, default=0); ap.add_argument("--example-delta", type=int, default=-1)
    ap.add_argument("--history-detail", action="store_true"); ap.add_argument("--discard-oversize", action="store_true")
    ap.add_argument("--constrained", action="store_true", help="--max-fields 2 --example-delta 1 --history-detail")
    ap.add_argument("--diversify", action="store_true", help="candidate j gets slot text/examples/settings/free (cycled)")
    ap.add_argument("--delta-pref", type=float, default=0.0)
    ap.add_argument("--k-e", type=int, default=4, help="executor SFT: max samples per L_fb item (answer-and-stop)")
    ap.add_argument("--sft-temp", type=float, default=0.7, help="recipe 'all' only: sampling temperature")
    ap.add_argument("--sft-recipe", default="failures", choices=["failures", "all"],
                    help="failures (default): train only on items the greedy pass gets wrong; all: earlier rule")
    ap.add_argument("--fail-k", type=int, default=8); ap.add_argument("--fail-temp", type=float, default=1.0)
    ap.add_argument("--fail-keep", type=int, default=2)
    ap.add_argument("--blind-rate", type=float, default=1.0, help="F-closed: probability of accepting a random candidate each round")
    ap.add_argument("--m-ckpt", type=int, default=1000,
                    help="executor checkpoint gate: fresh D items (pilot: +0.02 effects are invisible at 200)")
    ap.add_argument("--exec-lora-r", type=int, default=None, help="executor SFT LoRA rank (default --lora-r); alpha = 2r")
    ap.add_argument("--prop-lora-r", type=int, default=None, help="proposer DPO LoRA rank (default --lora-r); alpha = 2r")
    ap.add_argument("--sft-lr", type=float, default=2e-4); ap.add_argument("--dpo-lr", type=float, default=5e-6)
    ap.add_argument("--dpo-beta", type=float, default=0.1); ap.add_argument("--p-min", type=int, default=15)
    ap.add_argument("--dpo-format", default="think", choices=["think", "plain"],
                    help="think (default): pairs rendered as generated, reasoning included; plain: pilot rule")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--out", default="runs")
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.exec_lora_r = a.exec_lora_r or a.lora_r; a.prop_lora_r = a.prop_lora_r or a.lora_r
    if a.constrained:
        a.max_fields, a.example_delta, a.history_detail = 2, 1, True
    mf = a.max_fields or None; ed = a.example_delta if a.example_delta >= 0 else None
    search, train_exec, train_prop = CONDITIONS[a.condition]
    out = os.path.join(a.out, a.run_id); os.makedirs(out, exist_ok=True)
    state_path = os.path.join(out, "state.json")
    if os.path.exists(state_path) and not a.resume:
        sys.exit(f"{out} already has a state.json; use --resume to continue or a new --run-id")
    D = load_jsonl(os.path.join(a.splits, "visible", "D.jsonl"))
    L = load_jsonl(os.path.join(a.splits, "visible", "L_fb.jsonl"))
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    V_path = os.path.join(a.splits, "hidden", "V.jsonl")  # block-end evaluation only (MOP section 7, step 1)

    def save():
        json.dump(st, open(state_path + ".tmp", "w"), ensure_ascii=False); os.replace(state_path + ".tmp", state_path)

    if os.path.exists(state_path):
        st = json.load(open(state_path)); parent = Harness(**st["parent"])
        log(f"resuming {a.run_id} ({st.get('condition')}) after round {st['round_done']}")
    else:
        parent = Harness()
        if a.no_tool:
            parent.tool_enabled = False
        st = {"condition": a.condition, "round_done": 0, "parent": parent.to_dict(), "parent_id": "S0", "history": [],
              "accepted_n_block": 0, "pairs_block": 0, "ties_block": 0, "executor_adapter": None,
              "proposer_adapter": None, "be": {}}
        json.dump({"run_id": a.run_id, "seed": a.seed, "condition": a.condition + ("+C-tool0" if a.no_tool else ""),
                   "search": search, "train_executor": train_exec, "train_proposer": train_prop, "args": vars(a),
                   "s0_sha": parent.sha(), "D_sha256": file_hash(os.path.join(a.splits, "visible", "D.jsonl")),
                   "L_fb_sha256": file_hash(os.path.join(a.splits, "visible", "L_fb.jsonl")),
                   "code_version": __import__("agent_rsi").__version__,
                   "created": datetime.datetime.now().isoformat(timespec="seconds")},
                  open(os.path.join(out, "run_manifest.json"), "w"), ensure_ascii=False, indent=1)
    runner = SQLRunner(a.bird, a.timeout, a.workers)
    if a.backend == "vllm":
        from agent_rsi.backends import VLLMBackend
        from agent_rsi.proposer import VLLMProposer
        from agent_rsi.trainproc import subprocess_trainers
        lora_sft, lora_dpo = subprocess_trainers()  # each training runs in its own process: all GPU memory returned
        proposer = None
        if search:
            log("loading proposer (8B)")
            # LoRA is enabled in EVERY condition, trained or not: the pilot showed that the LoRA-enabled engine path
            # changes base-model numerics (S0 on V 0.504 vs 0.502), which made same-seed conditions diverge in round 1
            proposer = VLLMProposer(a.proposer, util=a.prop_util, think_tokens=a.think_tokens, enable_lora=True,
                                    max_lora_rank=max(64, a.prop_lora_r))
        log("loading executor (4B)")
        executor = VLLMBackend(a.executor, util=a.exec_util, max_model_len=32768, seed=0, batch_invariant=True,
                               enable_lora=True, max_lora_rank=max(64, a.exec_lora_r))  # same engine path in every condition
        from transformers import AutoTokenizer
        prop_tok = proposer.tok if proposer else AutoTokenizer.from_pretrained(a.proposer)
    else:  # test hook
        mod = __import__(a.backend)
        executor, proposer = mod.make_executor(), (mod.make_proposer() if search else None)
        lora_sft, lora_dpo = mod.make_trainers(); prop_tok = mod.make_tokenizer()
    if proposer is not None and st.get("proposer_adapter"):
        proposer.set_adapter(st["proposer_adapter"])
    ex_ad = lambda: st.get("executor_adapter")  # noqa: E731
    engines = {"asleep": False, "asleep_gb": None}  # process-local: after a restart the engines come up awake

    def ensure_asleep():
        if not engines["asleep"]:
            executor.sleep()
            if proposer is not None:
                proposer.sleep()
            engines["asleep"] = True
            engines["asleep_gb"] = gpu_used_gb()
            log(f"engines asleep, GPU used {engines['asleep_gb']} GB")

    def ensure_awake():
        if engines["asleep"]:
            if engines["asleep_gb"] is not None:  # training ran in a subprocess; make sure its memory is back
                from agent_rsi.trainproc import wait_gpu_release
                used = wait_gpu_release(engines["asleep_gb"] + 1.5, log=log)
                log(f"before wake-up: GPU used {used} GB (asleep baseline {engines['asleep_gb']:.1f} GB)")
            executor.wake()
            if proposer is not None:
                proposer.wake()
            engines["asleep"] = False
            log(f"engines awake, GPU used {gpu_used_gb()} GB")
        if proposer is not None:
            proposer.set_adapter(st["proposer_adapter"])

    # ------------------------------------------------------------------ block 0: S0 on V
    if st["round_done"] == 0 and not a.no_v_eval and not st.get("v0_done"):
        log("block 0: evaluating the starting configuration on V")
        V = load_jsonl(V_path)
        vr = run_jobs([{"item": it, "harness": parent, "tag": "V"} for it in V], executor, runner, a.bird, gold, lora=ex_ad())
        v0 = round(sum(x["correct"] for x in vr) / len(vr), 4)
        write_detail(out, vr, block=0, split="V")
        with open(os.path.join(out, "items.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"block": 0, "tag": "V", "qids": [x["qid"] for x in vr], "correct": [int(x["correct"]) for x in vr]}) + "\n")
        append_csv(os.path.join(out, "block_eval.csv"), BLOCK_COLS, {"run_id": a.run_id, "block": 0, "V_pass1": v0,
                                                                      "accepted_n": 0, "executor_replaced": 0,
                                                                      "learn_cost_gpu_h": 0.0})
        log(f"block 0: V pass@1 {v0}"); st["v0_done"] = True; save()

    # ------------------------------------------------------------------ one round of harness search
    def do_round(r, block):
        nonlocal parent
        log(f"round {r}/{total}: sampling failures on L_fb ({a.fail_sample} items)")
        t = time.time()
        fs = random.Random(sub_seed(a.seed, r, "fail")).sample(L, a.fail_sample)
        fr = run_jobs([{"item": it, "harness": parent, "tag": "fail"} for it in fs], executor, runner, a.bird, gold, lora=ex_ad())
        byq = {it["qid"]: it for it in fs}
        failures = [{"question": byq[x["qid"]]["question"], "evidence": byq[x["qid"]]["evidence"], "sql": x["final_sql"],
                     "outcome": outcome(x)} for x in fr if not x["correct"]][:a.fail_show]
        t_fail = time.time() - t
        bank = [{"id": it["qid"], "question": it["question"], "evidence": it["evidence"], "sql": it["SQL"]}
                for it in random.Random(sub_seed(a.seed, r, "bank")).sample(L, a.bank)]
        bank_by_id = {b["id"]: b for b in bank}
        slots = [SLOTS[j % len(SLOTS)] if a.diversify else ("free", None) for j in range(a.k)]
        msgs = [build_prompt(parent, st["history"], failures, bank, mf, ed, allowed=f, slot=n) for n, f in slots]
        shared = build_prompt(parent, st["history"], failures, bank, mf, ed)  # the DPO prompt: no slot line
        with open(os.path.join(out, "prompts.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"round": r, "slot": "shared", "messages": shared}, ensure_ascii=False) + "\n")
            for (n, _), m_ in zip(slots, msgs):
                f.write(json.dumps({"round": r, "slot": n, "messages": m_}, ensure_ascii=False) + "\n")
        log(f"round {r}/{total}: proposing {a.k} candidates ({len(failures)} failures shown)")
        t = time.time()
        seeds = [sub_seed(a.seed, r, "prop", j) for j in range(a.k)]
        props = proposer.propose(msgs, seeds); t_prop = time.time() - t
        cands = []
        for j, pr in enumerate(props):
            obj = parse_json(pr["answer"])
            h, notes = to_harness(parent, obj, bank_by_id, f"r{r}_c{j}", mf, ed, project=not a.discard_oversize,
                                  allowed=slots[j][1])
            if (pr.get("prompt_tokens") or 0) > 0.9 * (16384 - a.think_tokens - 1024):
                log(f"WARNING round {r} candidate {j}: proposer prompt {pr['prompt_tokens']} tokens, close to the context limit")
            cands.append({"id": f"r{r}_c{j}", "slot": slots[j][0], "h": h, "notes": notes, "dup_of": "",
                          "rationale": (obj or {}).get("rationale", ""), **pr})
        seen = {}
        for c in cands:
            if c["h"] is not None:
                key = json.dumps({k: v for k, v in c["h"].to_dict().items() if k != "name"}, sort_keys=True, ensure_ascii=False)
                if key in seen:
                    c["dup_of"] = seen[key]
                else:
                    seen[key] = c["id"]
        gate = GATES.get(a.condition, "exec")
        for c in cands:  # the edit as evaluated (needed by the judge gate and the logs)
            c["applied"] = None
            if c["h"] is not None:
                hd = c["h"].to_dict(); c["applied"] = {}
                for k in changed_fields(parent, c["h"]):
                    c["applied"][k] = [e.get("id") for e in hd[k]] if k == "examples" else hd[k]
                c["applied"]["rationale"] = c["rationale"]
        dev_seed = sub_seed(a.seed, r, "dev") if gate != "blind" else ""
        dev = random.Random(dev_seed).sample(D, a.m) if gate != "blind" else []
        jobs = [{"item": it, "harness": parent, "tag": "parent"} for it in dev]
        for c in cands:
            if c["h"] is not None and not c["dup_of"]:
                jobs += [{"item": it, "harness": c["h"], "tag": c["id"]} for it in dev]
        if gate == "blind":
            log(f"round {r}/{total}: F-closed: no dev evaluation")
            res, t_eval = [], 0.0
        else:
            log(f"round {r}/{total}: evaluating parent + {len(jobs) // a.m - 1} candidates on {a.m} dev items"
                + (" (shadow log: the judge decides)" if gate == "judge" else ""))
            t = time.time(); res = run_jobs(jobs, executor, runner, a.bird, gold, lora=ex_ad()); t_eval = time.time() - t
        write_detail(out, res, round=r, block=block, split="D")
        vec = {}
        for x in res:
            vec.setdefault(x["tag"], {})[x["qid"]] = int(x["correct"])
        pvec = [vec["parent"][it["qid"]] for it in dev]
        stats = []
        for c in cands:
            if c["h"] is None:
                stats.append((1.0, 0, 0, float("-inf"), (None, None)))
            elif gate == "blind":
                stats.append((1.0, 0, 0, 0.0, (None, None)))
            else:
                stats.append(sign_flip_p(pvec, [vec[c["dup_of"] or c["id"]][it["qid"]] for it in dev]))
        uniq = [j for j, c in enumerate(cands) if not c["dup_of"]]
        up = bh([stats[j][0] for j in uniq], a.q)
        passed = [False] * len(cands)
        for j, ok in zip(uniq, up):
            passed[j] = ok
        idx = {c["id"]: j for j, c in enumerate(cands)}
        for j, c in enumerate(cands):
            if c["dup_of"]:
                passed[j] = passed[idx[c["dup_of"]]]
        best = choose([s[3] for s in stats], passed, [s[0] for s in stats])
        if gate == "judge":  # 8B self-assessment decides; the execution-based decision above is only logged (bh_pass)
            from agent_rsi.judge import judge_messages, parse_judge
            uj = [j for j in uniq if cands[j]["h"] is not None]
            texts = proposer.complete([judge_messages(shared, cands[j]["applied"]) for j in uj], max_tokens=48) if uj else []
            verdict = {}
            with open(os.path.join(out, "judge_gate.jsonl"), "a", encoding="utf-8") as f:
                for j, t_ in zip(uj, texts):
                    acc_j, est_j = parse_judge(t_); verdict[j] = (acc_j, est_j)
                    f.write(json.dumps({"round": r, "id": cands[j]["id"], "accept": int(acc_j), "estimate": est_j,
                                        "raw": (t_ or "")[:200]}, ensure_ascii=False) + "\n")
            gpass = [False] * len(cands)
            for j, c in enumerate(cands):
                jj = idx[c["dup_of"]] if c["dup_of"] else j
                gpass[j] = verdict.get(jj, (False, None))[0]
            est = [verdict.get(idx[c["dup_of"]] if c["dup_of"] else j, (False, None))[1] or 0.0 for j, c in enumerate(cands)]
            best = choose(est, gpass)  # largest self-estimated gain among accepted, then lowest index
        elif gate == "blind":
            valid = [j for j in uniq if cands[j]["h"] is not None]
            rb = random.Random(sub_seed(a.seed, r, "blind"))
            best = rb.choice(valid) if valid and rb.random() < a.blind_rate else None
            gpass = [j == best for j in range(len(cands))]
        else:
            gpass = passed
        acc_id = cands[best]["id"] if best is not None else ""
        distinct = [c for c in cands if c["h"] is not None and not c["dup_of"]]
        n_rel = n_tie = 0
        for x in (range(len(distinct)) if gate != "blind" else []):
            for y in range(x + 1, len(distinct)):
                ca, cb = distinct[x], distinct[y]
                d = [vec[ca["id"]][it["qid"]] - vec[cb["id"]][it["qid"]] for it in dev]; mm = len(d); mean = sum(d) / mm
                sd = (sum((v - mean) ** 2 for v in d) / (mm - 1)) ** 0.5 if mm > 1 else 0.0
                lo_, hi_ = mean - 1.96 * sd / mm ** 0.5, mean + 1.96 * sd / mm ** 0.5
                if (lo_ > 0 or hi_ < 0) and abs(mean) >= a.delta_pref:
                    label = "a>b" if mean > 0 else "b>a"; n_rel += 1
                else:
                    label = "tie"; n_tie += 1
                append_csv(os.path.join(out, "pairs.csv"), PAIR_COLS, {
                    "run_id": a.run_id, "block": block, "round": r, "cand_a": ca["id"], "cand_b": cb["id"],
                    "diff": round(mean, 4), "ci_low": round(lo_, 4), "ci_high": round(hi_, 4), "label": label,
                    "slot_a": ca["slot"], "slot_b": cb["slot"]})
        st["pairs_block"] += n_rel; st["ties_block"] += n_tie
        p_ck = os.path.basename(st["proposer_adapter"] or "base"); e_ck = os.path.basename(ex_ad() or "base")
        for j, (c, s) in enumerate(zip(cands, stats)):
            append_csv(os.path.join(out, "candidates.csv"), CAND_COLS, {
                "run_id": a.run_id, "block": block, "round": r, "candidate_id": c["id"], "parent_id": st["parent_id"],
                "proposer_ckpt": p_ck, "executor_ckpt": e_ck, "diff_hash": c["h"].sha() if c["h"] else "",
                "dev_gain": round(s[3], 4) if c["h"] and gate != "blind" else "",
                "dev_ci_low": round(s[4][0], 4) if c["h"] and gate != "blind" else "",
                "dev_ci_high": round(s[4][1], 4) if c["h"] and gate != "blind" else "", "accepted": int(j == best),
                "valid": int(c["h"] is not None), "p_value": round(s[0], 6) if gate != "blind" else "",
                "bh_pass": int(passed[j]) if gate != "blind" else "", "n_pos": s[1], "n_neg": s[2],
                "slot": c["slot"], "dup_of": c["dup_of"], "gate_pass": int(gpass[j])})
            applied = c["applied"]
            with open(os.path.join(out, "proposals.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"round": r, "id": c["id"], "slot": c["slot"], "seed": seeds[j], "dup_of": c["dup_of"],
                                    "valid": c["h"] is not None, "notes": c["notes"], "applied": applied,
                                    "prompt_tokens": c.get("prompt_tokens"), "think_tokens": c["think_tokens"], "think_capped": c["think_capped"],
                                    "think": c.get("think", ""), "answer": c["answer"],
                                    "harness": c["h"].to_dict() if c["h"] else None}, ensure_ascii=False) + "\n")
        with open(os.path.join(out, "items.jsonl"), "a", encoding="utf-8") as f:
            for tag, dd in vec.items():
                f.write(json.dumps({"round": r, "tag": tag, "correct": [dd[it["qid"]] for it in dev]}) + "\n")
        append_csv(os.path.join(out, "rounds.csv"), ROUND_COLS, {
            "run_id": a.run_id, "block": block, "round": r, "dev_seed": dev_seed, "m": a.m, "candidates_n": a.k,
            "accepted_id": acc_id, "valid_n": len(distinct), "parent_acc": round(sum(pvec) / a.m, 4) if pvec else "",
            "t_propose_s": round(t_prop, 1), "t_eval_s": round(t_eval, 1), "t_fail_s": round(t_fail, 1)})
        if a.history_detail:
            for j, c in enumerate(cands):
                note = "; ".join(n for n in c["notes"] if n.startswith(("projected", "too many", "examples changed", "no effective", "fields outside")))
                st["history"].append({"round": r, "rationale": (c["rationale"] or "") + (f" [system: {note}]" if note else ""),
                                      "kept": j == best, "slot": c["slot"] if a.diversify else None,
                                      "changed": changed_fields(parent, c["h"]) if c["h"] else ["(invalid)"]})
        else:
            st["history"].append({"round": r, "rationale": cands[best]["rationale"] if best is not None else
                                  "; ".join(c["rationale"] for c in cands if c["rationale"])[:300], "kept": best is not None})
        if best is not None:
            parent = cands[best]["h"]; st["parent_id"] = acc_id; st["accepted_n_block"] += 1
        log(f"round {r}/{total}: parent {(sum(pvec) / a.m) if pvec else float('nan'):.3f} | distinct {len(distinct)}/{a.k} | pairs {n_rel} reliable / "
            f"{n_tie} ties | gains {[round(s[3], 3) if c['h'] else None for c, s in zip(cands, stats)]} | accepted {acc_id or '-'} | "
            f"t prop {t_prop:.0f}s eval {t_eval:.0f}s fail {t_fail:.0f}s")

    # ------------------------------------------------------------------ block boundary (MOP section 7, steps 2-8)
    def boundary(block):
        be = st["be"]; adir = os.path.join(out, "adapters")
        if train_exec and "sft_done" not in be:
            samples, info = collect_sft_data(L, parent, executor, runner, a.bird, gold, ex_ad(),
                                             lambda tag, att, q: sub_seed(a.seed, block, "sft", tag, att, q),
                                             recipe=a.sft_recipe, fail_k=a.fail_k, fail_temp=a.fail_temp,
                                             fail_keep=a.fail_keep, k=a.k_e, temp=a.sft_temp)
            log(f"block {block} boundary: executor SFT data: {info}")
            if not samples:  # nothing new to learn from: no training, no checkpoint gate
                log(f"block {block} boundary: no SFT samples; executor not trained")
                append_csv(os.path.join(out, "checkpoints.csv"), CKPT_COLS, {
                    "run_id": a.run_id, "role": "executor", "block": block, "replaced": 0, "train_items_n": 0,
                    "note": f"skipped: no SFT samples ({info})"})
                be.update(sft_done=True, sft_new=None, sft_stats=None, sft_items=0, gate_done=True, replaced=0); save()
            else:
                ensure_asleep()
                log(f"block {block} boundary: training executor")
                new = os.path.join(adir, "executor", f"block{block}")
                stats = lora_sft(a.executor, ex_ad(), samples, new, lr=a.sft_lr, seed=sub_seed(a.seed, block, "sft-train"),
                                 r=a.exec_lora_r, alpha=2 * a.exec_lora_r, log=log)
                log(f"block {block} boundary: executor SFT {stats}")
                be.update(sft_done=True, sft_new=new, sft_stats=stats, sft_items=info["items_with_samples"], sft_info=info); save()
        if train_prop and "dpo_done" not in be:
            pairs = [{k: p[k] for k in ("prompt", "chosen", "rejected")}  # cumulative over all blocks so far
                     for p in build_pairs(out, prop_tok, fmt=a.dpo_format)]
            if len(pairs) >= a.p_min:
                ensure_asleep()
                new = os.path.join(adir, "proposer", f"block{block}")
                stats = lora_dpo(a.proposer, st["proposer_adapter"], pairs, new, beta=a.dpo_beta, lr=a.dpo_lr,
                                 seed=sub_seed(a.seed, block, "dpo"), r=a.prop_lora_r, alpha=2 * a.prop_lora_r, log=log)
                log(f"block {block} boundary: proposer DPO on {len(pairs)} cumulative pairs {stats}")
                st["proposer_adapter"] = new
                append_csv(os.path.join(out, "checkpoints.csv"), CKPT_COLS, {
                    "run_id": a.run_id, "role": "proposer", "block": block, "ckpt_hash": stats["hash"][:16],
                    "train_items_n": stats["pairs"], "replaced": 1, "gate_p": "", "train_tokens_or_pairs": stats["pairs"],
                    "loss_first": stats["loss_first"], "loss_last": stats["loss_last"], "time_s": stats["time_s"],
                    "math_sdpa": int(stats["math_sdpa"]),
                    "note": f"no gate for the proposer (MOP section 7, step 7); pairs skipped as too long: {stats.get('skipped_too_long', 0)}"})
            else:
                log(f"block {block} boundary: only {len(pairs)} cumulative reliable pairs < P_min {a.p_min}: proposer not updated")
                append_csv(os.path.join(out, "checkpoints.csv"), CKPT_COLS, {
                    "run_id": a.run_id, "role": "proposer", "block": block, "replaced": 0,
                    "train_tokens_or_pairs": len(pairs), "note": f"skipped: pairs < P_min {a.p_min}"})
            be["dpo_done"] = True; save()
        ensure_awake()
        replaced = 0
        if train_exec and "gate_done" not in be and be.get("sft_new"):
            new = be["sft_new"]
            gseed = sub_seed(a.seed, block, "ckpt"); gdev = random.Random(gseed).sample(D, a.m_ckpt)
            jobs = [{"item": it, "harness": parent, "tag": "old", "lora": ex_ad()} for it in gdev]
            jobs += [{"item": it, "harness": parent, "tag": "new", "lora": new} for it in gdev]
            recs = run_jobs(jobs, executor, runner, a.bird, gold)
            v = {"old": {}, "new": {}}
            for x in recs:
                v[x["tag"]][x["qid"]] = int(x["correct"])
            p, npos, nneg, gain, _ = sign_flip_p([v["old"][it["qid"]] for it in gdev], [v["new"][it["qid"]] for it in gdev])
            replaced = int(p <= a.q)
            first = {x["qid"]: x["final_sql"] for x in recs if x["tag"] == "new"}
            alone = run_jobs([{"item": it, "harness": parent, "tag": "new", "lora": new} for it in gdev[:32]],
                             executor, SQLRunner(a.bird, a.timeout, a.workers), a.bird, gold)
            mism = sum(1 for x in alone if x["final_sql"] != first[x["qid"]])  # LoRA under batch invariance
            stats = be["sft_stats"]
            append_csv(os.path.join(out, "checkpoints.csv"), CKPT_COLS, {
                "run_id": a.run_id, "role": "executor", "block": block, "ckpt_hash": stats["hash"][:16],
                "train_items_n": be["sft_items"], "replaced": replaced, "gate_p": round(p, 6),
                "train_tokens_or_pairs": stats["completion_tokens"], "loss_first": stats["loss_first"],
                "loss_last": stats["loss_last"], "time_s": stats["time_s"], "math_sdpa": int(stats["math_sdpa"]),
                "lora_det_mismatch": f"{mism}/32",
                "note": f"gate on {a.m_ckpt} D items: gain {gain:+.3f} ({npos} wins / {nneg} losses); "
                        f"SFT samples skipped as too long: {stats.get('skipped_too_long', 0)}"})
            log(f"block {block} boundary: executor checkpoint gate gain {gain:+.3f} p={p:.4f} -> "
                f"{'REPLACED' if replaced else 'kept old'} | LoRA determinism mismatches {mism}/32")
            if replaced:
                st["executor_adapter"] = new
            be.update(gate_done=True, replaced=replaced); save()
        return be.get("replaced", 0)

    # ------------------------------------------------------------------ block end
    def block_end(block):
        be = st["be"]
        if be.get("block") != block:
            st["be"] = be = {"block": block}; save()
        if "v" not in be:
            vacc = ""
            if not a.no_v_eval:
                log(f"block {block} end: evaluating parent on V")
                V = load_jsonl(V_path)
                vr = run_jobs([{"item": it, "harness": parent, "tag": "V"} for it in V], executor, runner, a.bird, gold, lora=ex_ad())
                vacc = round(sum(x["correct"] for x in vr) / len(vr), 4)
                write_detail(out, vr, block=block, split="V")
                with open(os.path.join(out, "items.jsonl"), "a", encoding="utf-8") as f:  # V vectors: inflow / outflow
                    f.write(json.dumps({"block": block, "tag": "V", "qids": [x["qid"] for x in vr],
                                        "correct": [int(x["correct"]) for x in vr]}) + "\n")
            be["v"] = vacc; save()
            log(f"block {block} end: V pass@1 {vacc} | accepted in block {st['accepted_n_block']} | "
                f"reliable pairs {st['pairs_block']}, ties {st['ties_block']}")
        if block < a.blocks:
            tb = time.time()
            replaced = boundary(block)
            if "cost_added" not in be:  # boundary time counts as learning cost (once, even across a resume)
                st["cost_s"] = st.get("cost_s", 0.0) + (time.time() - tb); be["cost_added"] = True; save()
        else:
            replaced = 0
        if "row" not in be:
            append_csv(os.path.join(out, "block_eval.csv"), BLOCK_COLS, {
                "run_id": a.run_id, "block": block, "V_pass1": be["v"], "accepted_n": st["accepted_n_block"],
                "reliable_pairs": st["pairs_block"], "ties": st["ties_block"], "executor_replaced": replaced,
                "learn_cost_gpu_h": round(st.get("cost_s", 0.0) / 3600, 4)})
            st["accepted_n_block"] = st["pairs_block"] = st["ties_block"] = 0
            be["row"] = True; be["complete"] = True; save()

    total = a.blocks * a.rounds
    if st["be"] and not st["be"].get("complete"):
        block_end(st["be"]["block"])  # an interrupted block end
    while st["round_done"] < total:
        r = st["round_done"] + 1; block = (r - 1) // a.rounds + 1
        if search:
            tr = time.time()
            do_round(r, block)
            st["round_done"] = r
            st["cost_s"] = st.get("cost_s", 0.0) + (time.time() - tr)  # learning cost: the whole round
        else:  # M-E: no harness search; the round quota is not reallocated
            st["round_done"] = block * a.rounds; r = st["round_done"]
        st["parent"] = parent.to_dict(); save()
        if r % a.rounds == 0:
            block_end(block)
    parent.save(os.path.join(out, "final_harness.json"))
    log(f"learning cost {st.get('cost_s', 0.0) / 3600:.3f} GPU h (V evaluation and model loading excluded)")
    log(f"done: {total} rounds ({a.condition}); final harness {st['parent_id']} ({parent.sha()}); executor adapter "
        f"{st.get('executor_adapter')}; proposer adapter {st.get('proposer_adapter')}; SQL cache hits {runner.hits}, misses {runner.misses}")


if __name__ == "__main__":
    main()
