#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Same-start improver probe (proposal 5.2, MOP section 9), used here as a diagnostic.

  python proposer_probe.py --source-run runs/P_Mh_s101 --out runs/probe_s101 \\
         --variants "base=,old=runs/P_M_s101/adapters/proposer/block3,new=runs/probe_s101/dpo_think" \\
         [--rounds 25,27,29,31,33,35,37,39]

Every proposer variant answers EXACTLY the prompts the source run produced in those rounds (same parent, history,
failures, bank, slot lines and seeds); every candidate is evaluated with the BASE executor against the same parent, on O (default, as
pre-registered; --truth dev: on the source run's dev draw of that round, the earlier diagnostic). The source run must not have accepted any change before these rounds (the
parent is then S0). Reports, per variant: candidate gains, positive share, gate passes (BH within round), per-slot
means, the fields the free slot changed, and the per-round paired difference to the first variant."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse  # noqa: E402
import collections  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rsi.common import load_jsonl, log  # noqa: E402
from agent_rsi.executor import run_jobs  # noqa: E402
from agent_rsi.gate import bh, sign_flip_p  # noqa: E402
from agent_rsi.harness import Harness  # noqa: E402
from agent_rsi.proposer import SLOTS, changed_fields, parse_json, to_harness  # noqa: E402
from agent_rsi.sqlexec import SQLRunner  # noqa: E402


def sub_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--variants", required=True, help="name=adapter_dir pairs, comma separated; empty dir = base")
    ap.add_argument("--rounds", default="25,27,29,31,33,35,37,39")
    ap.add_argument("--bird", default="/root/autodl-tmp/bird"); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--executor", default="/root/autodl-tmp/models/Qwen3-4B"); ap.add_argument("--proposer", default="/root/autodl-tmp/models/Qwen3-8B")
    ap.add_argument("--timeout", type=float, default=30.0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--exec-util", type=float, default=0.55); ap.add_argument("--prop-util", type=float, default=0.30)
    ap.add_argument("--q", type=float, default=0.10); ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--truth", default="O", choices=["O", "dev"], help="O (pre-registered) or the source run's dev draws (diagnostic)")
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.source_run, "run_manifest.json"), encoding="utf-8"))
    src = man["args"]; seed, k, m = man["seed"], src["k"], src["m"]
    mf = 2 if src.get("constrained") else (src.get("max_fields") or None)
    ed = 1 if src.get("constrained") else (src["example_delta"] if src.get("example_delta", -1) >= 0 else None)
    rounds = [int(x) for x in a.rounds.split(",")]
    accepted = [int(r["round"]) for r in csv.DictReader(open(os.path.join(a.source_run, "rounds.csv"))) if r["accepted_id"]]
    if any(r < max(rounds) for r in accepted):
        sys.exit(f"the source run accepted a change in round(s) {accepted}: the parent is not S0 for the chosen rounds")
    variants = [(v.split("=", 1)[0], v.split("=", 1)[1] or None) for v in a.variants.split(",")]
    prompts = collections.defaultdict(list)
    for p in load_jsonl(os.path.join(a.source_run, "prompts.jsonl")):
        if p["slot"] != "shared" and p["round"] in rounds:
            prompts[p["round"]].append((p["slot"], p["messages"]))
    D = load_jsonl(os.path.join(a.splits, "visible", "D.jsonl")); L = load_jsonl(os.path.join(a.splits, "visible", "L_fb.jsonl"))
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    if a.backend == "vllm":
        from agent_rsi.backends import VLLMBackend
        from agent_rsi.proposer import VLLMProposer
        proposer = VLLMProposer(a.proposer, util=a.prop_util, think_tokens=src.get("think_tokens", 2048), enable_lora=True)
        executor = VLLMBackend(a.executor, util=a.exec_util, max_model_len=32768, seed=0, batch_invariant=True, enable_lora=True)
    else:
        mod = __import__(a.backend); proposer, executor = mod.make_proposer(), mod.make_executor()
    runner = SQLRunner(a.bird, a.timeout, a.workers); parent = Harness(); os.makedirs(a.out, exist_ok=True)
    slot_fields = dict(SLOTS)
    cands = []  # one row per (variant, round, j)
    for name, adapter in variants:
        proposer.set_adapter(adapter)
        msgs, seeds, meta = [], [], []
        for r in rounds:
            for j, (slot, mm) in enumerate(prompts[r]):
                msgs.append(mm); seeds.append(sub_seed(seed, r, "prop", j)); meta.append((r, j, slot))
        log(f"variant {name}: proposing {len(msgs)} candidates")
        outs = proposer.propose(msgs, seeds)
        for (r, j, slot), pr in zip(meta, outs):
            bank = [{"id": it["qid"], "question": it["question"], "evidence": it["evidence"], "sql": it["SQL"]}
                    for it in random.Random(sub_seed(seed, r, "bank")).sample(L, src.get("bank", 20))]
            obj = parse_json(pr["answer"])
            h, notes = to_harness(parent, obj, {b["id"]: b for b in bank}, f"{name}_r{r}_c{j}", mf, ed, project=True,
                                  allowed=slot_fields.get(slot) if src.get("diversify") else None)
            cands.append({"variant": name, "round": r, "j": j, "slot": slot, "h": h,
                          "changed": changed_fields(parent, h) if h else []})
    # truth set: O by default (proposal 5.2: the probe compares true gains on O); --truth dev reproduces the old
    # diagnostic on the source run's dev draws. On O every round shares the same items, so each distinct
    # configuration (the parent included) is evaluated once across all rounds.
    O = load_jsonl(os.path.join(a.splits, "hidden", "O.jsonl")) if a.truth == "O" else None
    jobs, devs, seen = [], {}, {}

    def tag_for(h, r):
        key = json.dumps({kk: v for kk, v in h.to_dict().items() if kk != "name"}, sort_keys=True, ensure_ascii=False)
        scope = "O" if a.truth == "O" else r
        if (scope, key) not in seen:
            seen[(scope, key)] = f"cfg|{scope}|{len(seen)}"
            jobs.extend({"item": it, "harness": h, "tag": seen[(scope, key)]} for it in devs[r])
        return seen[(scope, key)]
    for r in rounds:
        devs[r] = O if a.truth == "O" else random.Random(sub_seed(seed, r, "dev")).sample(D, m)
        ptag = tag_for(parent, r)
        for c in (c for c in cands if c["round"] == r):
            c["ptag"] = ptag
            if c["h"] is not None:
                c["tag"] = tag_for(c["h"], r)
    log(f"evaluating {len(jobs)} item-runs ({len(seen)} distinct configurations) on {'O' if a.truth == 'O' else 'the dev draws'} with the base executor")
    vec = collections.defaultdict(dict)
    for x in run_jobs(jobs, executor, runner, a.bird, gold):
        vec[x["tag"]][x["qid"]] = int(x["correct"])
    for c in cands:
        if c["h"] is None:
            continue
        items = devs[c["round"]]
        p, npos, nneg, gain, _ = sign_flip_p([vec[c["ptag"]][it["qid"]] for it in items], [vec[c["tag"]][it["qid"]] for it in items])
        c.update(p=p, gain=gain)
    rows_out = []
    with open(os.path.join(a.out, "probe_candidates.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["variant", "round", "j", "slot", "valid", "changed", "gain", "p", "passed"])
        for name, _ in variants:
            for r in rounds:
                cs = [c for c in cands if c["variant"] == name and c["round"] == r and c["h"] is not None]
                ok = bh([c["p"] for c in cs], a.q) if cs else []
                for c, o in zip(cs, ok):
                    c["passed"] = bool(o)
            for c in (c for c in cands if c["variant"] == name):
                w.writerow([name, c["round"], c["j"], c["slot"], int(c["h"] is not None), "+".join(c["changed"]),
                            round(c.get("gain", 0), 4) if c["h"] else "", round(c.get("p", 1), 6) if c["h"] else "",
                            int(c.get("passed", False))])
    print("\n=== PROBE BEGIN ===")
    print(f"source {a.source_run} | rounds {rounds} | {k} prompts per round | base executor | truth: "
          + (f"O ({len(O)} items)" if a.truth == "O" else f"dev draws (m={m})"))
    per_round = {}
    for name, adapter in variants:
        cs = [c for c in cands if c["variant"] == name and c["h"] is not None]
        g = [c["gain"] for c in cs]
        slots = collections.defaultdict(list)
        for c in cs:
            slots[c["slot"]].append(c["gain"])
        free = collections.Counter(f for c in cs if c["slot"] == "free" for f in c["changed"])
        per_round[name] = {r: sum(c["gain"] for c in cs if c["round"] == r) / max(1, sum(1 for c in cs if c["round"] == r)) for r in rounds}
        print(f"{name:6s} ({adapter or 'no adapter'}): valid {len(cs)}/{len(rounds) * k} | mean gain {sum(g)/max(1,len(g)):+.4f} | "
              f"positive {sum(x > 0 for x in g)}/{len(g)} | gate passes {sum(c.get('passed', False) for c in cs)}")
        print(f"        per slot: { {s: round(sum(v)/len(v), 4) for s, v in sorted(slots.items())} } | free slot changed: {dict(free)}")
    base = variants[0][0]; rng = random.Random(0)
    for name, _ in variants[1:]:
        d = [per_round[name][r] - per_round[base][r] for r in rounds]
        bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(a.boot))
        print(f"paired by round, {name} - {base}: mean {sum(d)/len(d):+.4f}, 95% bootstrap CI [{bs[int(0.025*a.boot)]:+.4f}, {bs[int(0.975*a.boot)]:+.4f}]")
    print("=== PROBE END ===")


if __name__ == "__main__":
    main()
