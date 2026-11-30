#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Second-tier extensions pre-registered 2026-11-03 (HS7, HS9), run in a SEPARATE directory so that the frozen
U-step analysis (tier2_ustep.py analyze on runs/ustep) never sees them.

  python tier2_extra.py prepare   --main runs/ustep --out runs/ustep_extra     # after the main U-step has finished
  python tier2_extra.py hs9       --out runs/ustep_extra                        # 14B proposes at the oracle level
  python tier2_extra.py shuffled  --out runs/ustep_extra --proposer-name 8B --proposer .../Qwen3-8B
  python tier2_extra.py shuffled  --out runs/ustep_extra --proposer-name 4B --proposer .../Qwen3-4B
  python tier2_extra.py recognize --out runs/ustep_extra --proposer-name 8B --proposer .../Qwen3-8B
  python tier2_extra.py recognize --out runs/ustep_extra --proposer-name 4B --proposer .../Qwen3-4B
  python tier2_ustep.py eval      --out runs/ustep_extra                        # the frozen evaluator, unchanged
  python tier2_extra.py analyze   --main runs/ustep --out runs/ustep_extra

prepare copies states, logs, diagnoses and the main O evaluations (so shared units are not re-run).
HS9: on the same states, the 14B model proposes at the "oracle" level (k proposals per state, same prompt builder
  and seeds scheme as the U-step); compared with the 8B proposals at the oracle level, paired by state.
Shuffled-log control (HS7): the "log" level with the same entries in a seeded random order - same content, same
  length - for the 8B and 4B proposers; compared with their "log" level, paired by state.
Recognition (HS7): the proposer reads the change and the per-item log (no gold) and names the main error type among
  A schema (table or column does not exist), B wrong non-empty result (join, aggregation or filter logic),
  C empty result (value or format mismatch), D other. Truth: the modal failure state of the BROKEN items in that log
  (signal audit: L1m -> A, L3 -> B, L2 -> C, L1s / L1o / NA -> D); ties broken in the order A, B, C, D and flagged.
Metrics as in the frozen analysis: true gain on O relative to the state's parent (invalid proposal = 0), improvement
  probability from empirical-Bayes soft labels (tier1_analyze.eb_soft, delta0 = 0.01) fitted on all main and extra
  proposals together. Intervals: bootstrap over states (2,000). Decisions: HS9 supported if the 95% lower bound of
  (14B - 8B) is above 0 for either metric (as HP6); recognition supported if the 95% lower bound of accuracy exceeds
  0.25 (the majority-class rate is reported alongside)."""
import argparse
import collections
import json
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tier2_ustep import LEVELS, _jsonl, feedback_messages, log_text, sub_seed, unit  # noqa: E402

CATS = "ABCD"
CAT_TEXT = {"A": "schema error: the SQL refers to a table or column that does not exist",
            "B": "wrong non-empty result: the SQL runs but joins, aggregates or filters incorrectly",
            "C": "empty result: the SQL runs but returns no rows (often a value or format mismatch)",
            "D": "other: syntax errors, other execution errors, or no SQL"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def entry_category(e):
    from signal_audit import SCHEMA
    if e.get("cand_status") == "ok":
        return "C" if (e.get("cand_rows") or 0) == 0 else "B"
    if not e.get("cand_sql"):
        return "D"
    return "A" if SCHEMA.search(e.get("cand_error") or "") else "D"


def truth_of(L):
    cats = [entry_category(e) for e in L["entries"] if e["kind"] == "broken"]
    if not cats:
        return None, False
    cnt = collections.Counter(cats); top = max(cnt.values())
    winners = [c for c in CATS if cnt.get(c, 0) == top]
    return winners[0], len(winners) > 1


def _model(a, think=True):
    if a.backend == "vllm":
        from agent_rsi.proposer import VLLMProposer
        return VLLMProposer(a.proposer, util=a.prop_util, think_tokens=a.think_tokens, enable_lora=True, max_model_len=32768)
    return __import__(a.backend).make_proposer()


def prepare(a):
    os.makedirs(a.out, exist_ok=True)
    for f in ("states.jsonl", "logs.jsonl", "diagnoses.jsonl", "o_eval.jsonl"):
        src = os.path.join(a.main, f)
        if not os.path.exists(src):
            sys.exit(f"{src} missing: finish the main U-step first")
        shutil.copyfile(src, os.path.join(a.out, f))
    log(f"copied states, logs, diagnoses and {sum(1 for _ in open(os.path.join(a.out, 'o_eval.jsonl')))} O evaluations into {a.out}")


def _propose(a, level_label, build_msgs, name):
    from agent_rsi.harness import Harness
    from agent_rsi.proposer import parse_json, to_harness, changed_fields
    from agent_rsi.common import load_jsonl
    S = _jsonl(os.path.join(a.out, "states.jsonl"))
    Ls = {L["state_id"]: L for L in _jsonl(os.path.join(a.out, "logs.jsonl"))}
    Ds = {d["state_id"]: d for d in _jsonl(os.path.join(a.out, "diagnoses.jsonl"))}
    L_fb = load_jsonl(os.path.join(a.splits, "visible", "L_fb.jsonl"))
    out = os.path.join(a.out, f"proposals_{name}.jsonl")
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    prop = _model(a)
    msgs, meta = [], []
    for s in S:
        for k in range(a.k):
            msgs.append(build_msgs(s, Ls[s["state_id"]], Ds[s["state_id"]])); meta.append((s, k))
    seeds = [sub_seed(a.seed, s["state_id"], level_label, k, name) for s, k in meta]
    t0 = time.time(); outs = prop.propose(msgs, seeds)
    with open(out, "w", encoding="utf-8") as f:
        for (s, k), pr in zip(meta, outs):
            bank = [{"id": it["qid"], "question": it["question"], "evidence": it["evidence"], "sql": it["SQL"]}
                    for it in random.Random(sub_seed(s["seed"], s["round"], "bank")).sample(L_fb, a.bank)]
            parent = Harness(**s["parent"])
            h, notes = to_harness(parent, parse_json(pr["answer"]), {b["id"]: b for b in bank},
                                  f"{s['state_id']}_{level_label}_{k}", a.max_fields, a.example_delta, project=True)
            f.write(json.dumps({"state_id": s["state_id"], "proposer": name, "level": level_label, "k": k, "valid": h is not None,
                                "harness": h.to_dict() if h else None, "changed": changed_fields(parent, h) if h else [],
                                "think_tokens": pr["think_tokens"]}, ensure_ascii=False) + "\n")
    log(f"{len(meta)} {level_label} proposals by {name} in {time.time() - t0:.0f} s -> {out}")


def hs9(a):
    a.proposer_name = a.proposer_name or "14B"
    _propose(a, "oracle", lambda s, L, dg: feedback_messages(s, "oracle", L, dg), a.proposer_name)


def shuffled(a):
    def build(s, L, dg):
        ents = list(L["entries"]); random.Random(sub_seed(a.seed, s["state_id"], "shuffle")).shuffle(ents)
        return feedback_messages(s, "log", {**L, "entries": ents}, dg)
    _propose(a, "log_shuffled", build, f"{a.proposer_name}-shuffled")


def recognize(a):
    S = {s["state_id"]: s for s in _jsonl(os.path.join(a.out, "states.jsonl"))}
    Ls = _jsonl(os.path.join(a.out, "logs.jsonl"))
    out = os.path.join(a.out, f"recognition_{a.proposer_name}.jsonl")
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    model = _model(a)
    opts = "\n".join(f"{c}) {CAT_TEXT[c]}" for c in CATS)
    msgs, keep = [], []
    for L in Ls:
        t, tie = truth_of(L)
        if t is None:
            continue
        edit = json.dumps({k: v for k, v in S[L["state_id"]]["failed_applied"].items() if k != "rationale"}, ensure_ascii=False)
        msgs.append([{"role": "system", "content": "You review a rejected configuration change for a text-to-SQL agent."},
                     {"role": "user", "content": f"The change:\n{edit}\n\n{log_text(L)}\n\nWhich option best describes the main way "
                      f"this change broke questions?\n{opts}\nAnswer with a single letter."}])
        keep.append((L, t, tie))
    texts = model.complete(msgs, max_tokens=8, thinking=False)
    with open(out, "w", encoding="utf-8") as f:
        for (L, t, tie), txt in zip(keep, texts):
            pred = next((ch for ch in txt.strip().upper() if ch in CATS), None)
            f.write(json.dumps({"state_id": L["state_id"], "proposer": a.proposer_name, "answer": txt.strip()[:40], "pred": pred,
                                "truth": t, "tie": tie}, ensure_ascii=False) + "\n")
    log(f"recognition by {a.proposer_name}: {len(keep)} states with broken items -> {out}")


def analyze(a):
    import numpy as np
    from tier1_analyze import eb_soft
    S = {s["state_id"]: s for s in _jsonl(os.path.join(a.out, "states.jsonl"))}
    ev = {}
    for d in _jsonl(os.path.join(a.main, "o_eval.jsonl")) + _jsonl(os.path.join(a.out, "o_eval.jsonl")):
        ev[d["unit"]] = np.array([c == "1" for c in d["O"]], dtype=np.int8)
    files = [os.path.join(a.main, f) for f in sorted(os.listdir(a.main)) if f.startswith("proposals_")] + \
            [os.path.join(a.out, f) for f in sorted(os.listdir(a.out)) if f.startswith("proposals_")]
    rows = []
    for p in (p for f in files for p in _jsonl(f)):
        s = S[p["state_id"]]; base = ev[unit(s["parent"], s["executor"])]
        if p["valid"]:
            d = ev[unit(p["harness"], s["executor"])].astype(np.int16) - base
            tg, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        else:
            tg, se = 0.0, 0.0
        rows.append({"state_id": p["state_id"], "proposer": p["proposer"], "level": p["level"], "true_gain": tg, "true_se": se})
    eb = eb_soft(np.array([r["true_gain"] for r in rows]), np.array([r["true_se"] for r in rows]), a.delta0)
    for r, pi in zip(rows, eb["p_imp"]):
        r["p_improve"] = float(pi)
    cell = collections.defaultdict(list)
    for r in rows:
        cell[(r["proposer"], r["level"], r["state_id"])].append(r)
    states = sorted(S)
    rng = np.random.default_rng(a.seed)

    def contrast(pa, la, pb, lb, key):
        d = np.array([np.mean([r[key] for r in cell[(pa, la, st)]]) - np.mean([r[key] for r in cell[(pb, lb, st)]])
                      for st in states if cell.get((pa, la, st)) and cell.get((pb, lb, st))])
        if not len(d):
            return {"n": 0}
        bs = [float(d[rng.integers(0, len(d), len(d))].mean()) for _ in range(a.boot)]
        return {"n": int(len(d)), "mean": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
    res = {"hs9": {}, "shuffled": {}, "recognition": {}}
    for key in ("true_gain", "p_improve"):
        res["hs9"][key] = contrast("14B", "oracle", "8B", "oracle", key)
        for name in ("8B", "4B"):
            res["shuffled"][f"{name}|{key}"] = contrast(f"{name}-shuffled", "log_shuffled", name, "log", key)
    res["hs9"]["supported"] = any(res["hs9"][k].get("lo", -1) > 0 for k in ("true_gain", "p_improve"))
    for name in ("8B", "4B"):
        path = os.path.join(a.out, f"recognition_{name}.jsonl")
        if not os.path.exists(path):
            continue
        R = _jsonl(path)
        ok = np.array([r["pred"] == r["truth"] for r in R], float)
        bs = [float(ok[rng.integers(0, len(ok), len(ok))].mean()) for _ in range(a.boot)]
        maj = collections.Counter(r["truth"] for r in R).most_common(1)[0]
        eff = {st: np.mean([r["true_gain"] for r in cell.get((name, "oracle", st), [])]) > 0 for st in states if cell.get((name, "oracle", st))}
        xt = collections.Counter((bool(r["pred"] == r["truth"]), bool(eff.get(r["state_id"], False))) for r in R if r["state_id"] in eff)
        res["recognition"][name] = {"n": len(R), "accuracy": float(ok.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                                    "majority_class": maj[0], "majority_rate": maj[1] / len(R), "ties": sum(r["tie"] for r in R),
                                    "supported": float(np.percentile(bs, 2.5)) > 0.25,
                                    "crosstab_recognised_x_oracle_effective": {f"{k[0]}|{k[1]}": v for k, v in sorted(xt.items())}}
    json.dump(res, open(os.path.join(a.out, "extra_results.json"), "w", encoding="utf-8"), indent=1)
    print("=== TIER2 EXTRA BEGIN ===")
    for key in ("true_gain", "p_improve"):
        c = res["hs9"][key]
        if c.get("n"):
            print(f"HS9 14B - 8B at oracle, {key}: {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] over {c['n']} states")
    print(f"HS9 supported: {res['hs9']['supported']}")
    for k, c in res["shuffled"].items():
        if c.get("n"):
            print(f"shuffled - log, {k}: {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] over {c['n']} states")
    for name, r in res["recognition"].items():
        print(f"recognition {name}: accuracy {r['accuracy']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] (chance 0.25; majority class "
              f"{r['majority_class']} {r['majority_rate']:.3f}; ties {r['ties']}) -> {'supported' if r['supported'] else 'not supported'}; "
              f"recognised|oracle-effective: {r['crosstab_recognised_x_oracle_effective']}")
    print("=== TIER2 EXTRA END ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "hs9", "shuffled", "recognize", "analyze"])
    ap.add_argument("--main", default="runs/ustep"); ap.add_argument("--out", default="runs/ustep_extra")
    ap.add_argument("--proposer", default="/root/autodl-tmp/models/Qwen3-14B"); ap.add_argument("--proposer-name", default=None)
    ap.add_argument("--k", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", default="/root/autodl-tmp/splits"); ap.add_argument("--prop-util", type=float, default=0.85)
    ap.add_argument("--think-tokens", type=int, default=2048); ap.add_argument("--bank", type=int, default=20)
    ap.add_argument("--max-fields", type=int, default=2); ap.add_argument("--example-delta", type=int, default=1)
    ap.add_argument("--delta0", type=float, default=0.01); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.cmd in ("shuffled", "recognize") and not a.proposer_name:
        sys.exit("--proposer-name and --proposer are required")
    {"prepare": prepare, "hs9": hs9, "shuffled": shuffled, "recognize": recognize, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
