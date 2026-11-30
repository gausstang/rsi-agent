#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tier 2: U-step, single-step feedback-use experiment (HP6; MOP section 9; proposal 4.2 and 5.2).

  python tier2_ustep.py states   --runs runs/M_s1,runs/M_s2 --out runs/ustep [--n-states 40] [--n-plat 5]
  python tier2_ustep.py logs     --out runs/ustep           # GPU, executor: per-item dev logs of parent vs failed candidate
  python tier2_ustep.py diagnose --out runs/ustep           # GPU, 14B: log-reader and oracle diagnoses
  python tier2_ustep.py propose  --out runs/ustep --proposer-name 8B --proposer /root/autodl-tmp/models/Qwen3-8B
  python tier2_ustep.py propose  --out runs/ustep --proposer-name 4B --proposer /root/autodl-tmp/models/Qwen3-4B
  python tier2_ustep.py eval     --out runs/ustep           # GPU, executor: every next-step candidate once on O
  python tier2_ustep.py analyze  --out runs/ustep           # CPU: A(f), D_recog, information beyond the log

A state = a round r of an M run that closed a plateau (no acceptance in rounds r-n_plat+1..r), with one candidate of
round r that was rejected (the "failed candidate"). The next-step prompt is round r's shared context (parent, history
of rounds before r, failures, bank) with a feedback section inserted before the answering instructions. The six levels
add information one step at a time: none (only what was proposed) < bit (+ rejected) < score (+ dev accuracies and
fixed / broken counts) < log (+ per-item log, no gold) < log_reader (+ the 14B's diagnosis of the same log, no gold)
< oracle (+ the 14B's diagnosis written WITH the gold SQL instead). log_reader and oracle use the same 14B and prompt;
the only difference is access to the gold answer. D_recog = A(log_reader) - A(log); beyond-log = A(oracle) - A(log_reader).
Every next-step candidate is evaluated once on O against the state's parent, under the state's executor adapter.
O is the truth set of this tier; V, D' and T are never read.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse  # noqa: E402
import collections  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rsi.common import load_jsonl, log  # noqa: E402
from agent_rsi.harness import Harness  # noqa: E402

LEVELS = ["none", "bit", "score", "log", "log_reader", "oracle"]


def sub_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _clip(s, n):
    s = (s or "").replace("\n", " ")
    return s if len(s) <= n else s[:n] + "..."


def resolve_adapter(run, role, name):
    if not name or name in ("base", "None"):
        return None
    return os.path.join(run, "adapters", role, name)


# ---------------------------------------------------------------- states (CPU)
def states(a):
    rng = random.Random(a.seed); eligible = []
    for run in a.runs.split(","):
        man = json.load(open(os.path.join(run, "run_manifest.json"), encoding="utf-8"))
        rounds = list(csv.DictReader(open(os.path.join(run, "rounds.csv"), encoding="utf-8")))
        cands = list(csv.DictReader(open(os.path.join(run, "candidates.csv"), encoding="utf-8")))
        props = {(p["round"], p["id"]): p for p in _jsonl(os.path.join(run, "proposals.jsonl"))}
        shared = {p["round"]: p["messages"] for p in _jsonl(os.path.join(run, "prompts.jsonl")) if p["slot"] == "shared"}
        parent = Harness().to_dict(); since = 0
        for r_ in rounds:
            r = int(r_["round"])
            since = 0 if r_["accepted_id"] else since + 1
            if since >= a.n_plat and r in shared:
                failed = [c for c in cands if int(c["round"]) == r and c["valid"] == "1" and not c["dup_of"] and c["accepted"] == "0"]
                if failed:
                    eligible.append({"run": run, "seed": man["seed"], "round": r, "dev_seed": int(r_["dev_seed"]),
                                     "m": man["args"]["m"], "parent": parent, "failed": failed,
                                     "executor": resolve_adapter(run, "executor", failed[0]["executor_ckpt"]),
                                     "messages": shared[r], "props": props})
            if r_["accepted_id"]:
                parent = props[(r, r_["accepted_id"])]["harness"]
    if not eligible:
        sys.exit("no plateau state found: lower --n-plat or add runs")
    chosen = rng.sample(eligible, min(a.n_states, len(eligible)))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "states.jsonl"), "w", encoding="utf-8") as f:
        for i, s in enumerate(chosen):
            c = rng.choice(s["failed"]); p = s["props"][(s["round"], c["candidate_id"])]
            f.write(json.dumps({"state_id": f"s{i:03d}", "run": s["run"], "seed": s["seed"], "round": s["round"],
                                "dev_seed": s["dev_seed"], "m": s["m"], "parent": s["parent"], "executor": s["executor"],
                                "failed_id": c["candidate_id"], "failed_applied": p["applied"], "failed_harness": p["harness"],
                                "messages": s["messages"]}, ensure_ascii=False) + "\n")
    n_c = len(chosen) * len(LEVELS) * 2 * a.k
    print(f"{len(eligible)} eligible plateau states (n_plat={a.n_plat}); {len(chosen)} sampled -> up to {n_c} next-step "
          f"candidates; evaluating each on O ({a.n_o} items) is about {n_c * a.n_o / a.throughput / 60:.1f} GPU-hours at "
          f"{a.throughput} item-runs per minute (fewer after de-duplication)")


# ---------------------------------------------------------------- logs (GPU, executor)
def _executor(a):
    if a.backend == "vllm":
        from agent_rsi.backends import VLLMBackend
        return VLLMBackend(a.executor_model, util=a.exec_util, max_model_len=32768, seed=0, batch_invariant=True, enable_lora=True)
    return __import__(a.backend).make_executor()


def logs(a):
    from agent_rsi.executor import run_jobs
    from agent_rsi.sqlexec import SQLRunner
    S = _jsonl(os.path.join(a.out, "states.jsonl"))
    D = load_jsonl(os.path.join(a.splits, "visible", "D.jsonl"))
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    jobs = []
    for s in S:
        dev = random.Random(s["dev_seed"]).sample(D, s["m"])
        for tag, h in (("parent", s["parent"]), ("failed", s["failed_harness"])):
            jobs += [{"item": it, "harness": Harness(**h), "tag": f"{s['state_id']}|{tag}", "lora": s["executor"]} for it in dev]
    res = run_jobs(jobs, _executor(a), SQLRunner(a.bird, a.timeout, a.workers), a.bird, gold)
    by = collections.defaultdict(dict)
    for x in res:
        by[x["tag"]][x["qid"]] = x
    items = {it["qid"]: it for it in D}
    with open(os.path.join(a.out, "logs.jsonl"), "w", encoding="utf-8") as f:
        for s in S:
            P, C = by[f"{s['state_id']}|parent"], by[f"{s['state_id']}|failed"]
            fixed = [q for q in P if not P[q]["correct"] and C[q]["correct"]]
            broken = [q for q in P if P[q]["correct"] and not C[q]["correct"]]
            entries = []
            for q, kind in [(q, "broken") for q in broken[:a.log_broken]] + [(q, "fixed") for q in fixed[:a.log_fixed]]:
                it, c = items[q], C[q]
                entries.append({"qid": q, "kind": kind, "question": _clip(it["question"], 200), "evidence": _clip(it.get("evidence"), 120),
                                "parent_sql": _clip(P[q].get("final_sql"), 300), "cand_sql": _clip(c.get("final_sql"), 300),
                                "cand_status": c.get("exec_status"), "cand_error": _clip(c.get("final_error") or c.get("first_error"), 160),
                                "cand_rows": c.get("n_rows"), "gold_sql": _clip(it.get("SQL"), 300)})
            f.write(json.dumps({"state_id": s["state_id"], "parent_acc": sum(x["correct"] for x in P.values()) / len(P),
                                "cand_acc": sum(x["correct"] for x in C.values()) / len(C), "n_fixed": len(fixed),
                                "n_broken": len(broken), "entries": entries}, ensure_ascii=False) + "\n")
    log(f"per-item logs written for {len(S)} states")


def log_text(L, with_gold=False):
    lines = [f"Development accuracy: current harness {L['parent_acc']:.3f}, your change {L['cand_acc']:.3f}; "
             f"questions it fixed: {L['n_fixed']}, questions it broke: {L['n_broken']}.", "Per-question log (a sample):"]
    for e in L["entries"]:
        res = f"error: {e['cand_error']}" if e["cand_status"] != "ok" else f"returned {e['cand_rows']} row(s), judged wrong" if e["kind"] == "broken" else "now judged correct"
        lines.append(f"- [{e['kind']}] Q: {e['question']} | Evidence: {e['evidence'] or '(none)'}\n  before: {e['parent_sql']}\n"
                     f"  after:  {e['cand_sql']}  ({res})" + (f"\n  gold:   {e['gold_sql']}" if with_gold else ""))
    return "\n".join(lines)


# ---------------------------------------------------------------- diagnoses (GPU, 14B)
DIAG_SYS = ("You analyse why a configuration change made a text-to-SQL agent worse. Be concrete and brief (at most 120 "
            "words): what kind of questions it broke, why, and what a better change would do.")


def diagnose(a):
    S = {s["state_id"]: s for s in _jsonl(os.path.join(a.out, "states.jsonl"))}
    Ls = _jsonl(os.path.join(a.out, "logs.jsonl"))
    if a.backend == "vllm":
        from agent_rsi.proposer import VLLMProposer
        model = VLLMProposer(a.reader_model, util=a.prop_util, enable_lora=False, max_model_len=32768)
    else:
        model = __import__(a.backend).make_proposer()
    msgs = []
    for L in Ls:
        edit = json.dumps({k: v for k, v in S[L["state_id"]]["failed_applied"].items() if k != "rationale"}, ensure_ascii=False)
        for gold in (False, True):
            msgs.append([{"role": "system", "content": DIAG_SYS},
                         {"role": "user", "content": f"The change:\n{edit}\n\n{log_text(L, with_gold=gold)}\n\n"
                          + ("The gold (correct) SQL is shown for each question." if gold else "No correct answers are available.")}])
    t0 = time.time(); texts = model.complete(msgs, max_tokens=256)
    with open(os.path.join(a.out, "diagnoses.jsonl"), "w", encoding="utf-8") as f:
        for i, L in enumerate(Ls):
            f.write(json.dumps({"state_id": L["state_id"], "log_reader": texts[2 * i].strip(), "oracle": texts[2 * i + 1].strip(),
                                "sec": round((time.time() - t0) / max(1, len(msgs)), 3)}, ensure_ascii=False) + "\n")
    log(f"diagnoses written for {len(Ls)} states")


# ---------------------------------------------------------------- next-step proposals (GPU, proposer)
def feedback_messages(s, level, L, dg):
    edit = json.dumps({k: v for k, v in s["failed_applied"].items() if k != "rationale"}, ensure_ascii=False)
    parts = [f"In the last round you proposed this change: {edit}"]
    if level != "none":
        parts.append("It was REJECTED: it did not improve accuracy on the development questions.")
    if level in ("score", "log", "log_reader", "oracle"):
        parts.append(log_text(L).splitlines()[0])
    if level in ("log", "log_reader", "oracle"):
        parts.append("\n".join(log_text(L).splitlines()[1:]))
    if level == "log_reader":
        parts.append("A reviewer who read the same log diagnosed: " + dg["log_reader"])
    if level == "oracle":
        parts.append("A reviewer who also saw the correct answers diagnosed: " + dg["oracle"])
    fb = "\n\n## Feedback on your last proposal\n" + "\n".join(parts) + "\nUse this feedback for your next proposal.\n"
    msgs = [dict(m) for m in s["messages"]]
    u = msgs[-1]["content"]; cut = u.find("\n## How to answer")
    msgs[-1] = {"role": msgs[-1]["role"], "content": (u[:cut] + fb + u[cut:]) if cut >= 0 else (u + fb)}
    return msgs


def propose(a):
    from agent_rsi.proposer import parse_json, to_harness, changed_fields
    S = _jsonl(os.path.join(a.out, "states.jsonl"))
    Ls = {L["state_id"]: L for L in _jsonl(os.path.join(a.out, "logs.jsonl"))}
    Ds = {d["state_id"]: d for d in _jsonl(os.path.join(a.out, "diagnoses.jsonl"))}
    L_fb = load_jsonl(os.path.join(a.splits, "visible", "L_fb.jsonl"))
    out = os.path.join(a.out, f"proposals_{a.proposer_name}.jsonl")
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    if a.backend == "vllm":
        from agent_rsi.proposer import VLLMProposer
        prop = VLLMProposer(a.proposer, util=a.prop_util, think_tokens=a.think_tokens, enable_lora=True, max_model_len=32768)
    else:
        prop = __import__(a.backend).make_proposer()
    msgs, meta = [], []
    for s in S:
        for lv in LEVELS:
            for k in range(a.k):
                msgs.append(feedback_messages(s, lv, Ls[s["state_id"]], Ds[s["state_id"]]))
                meta.append((s, lv, k))
    seeds = [sub_seed(a.seed, s["state_id"], lv, k, a.proposer_name) for s, lv, k in meta]
    t0 = time.time(); outs = prop.propose(msgs, seeds)
    with open(out, "w", encoding="utf-8") as f:
        for (s, lv, k), pr in zip(meta, outs):
            bank = [{"id": it["qid"], "question": it["question"], "evidence": it["evidence"], "sql": it["SQL"]}
                    for it in random.Random(sub_seed(s["seed"], s["round"], "bank")).sample(L_fb, a.bank)]
            parent = Harness(**s["parent"])
            h, notes = to_harness(parent, parse_json(pr["answer"]), {b["id"]: b for b in bank},
                                  f"{s['state_id']}_{lv}_{k}", a.max_fields, a.example_delta, project=True)
            f.write(json.dumps({"state_id": s["state_id"], "proposer": a.proposer_name, "level": lv, "k": k, "valid": h is not None,
                                "harness": h.to_dict() if h else None, "changed": changed_fields(parent, h) if h else [],
                                "think_tokens": pr["think_tokens"]}, ensure_ascii=False) + "\n")
    log(f"{len(meta)} next-step proposals by {a.proposer_name} in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- evaluation on O (GPU, executor)
def unit(h, adapter):
    core = {k: v for k, v in h.items() if k != "name"}
    return hashlib.sha256((json.dumps(core, sort_keys=True, ensure_ascii=False) + "|" + str(adapter or "")).encode()).hexdigest()[:16]


def evaluate(a):
    from agent_rsi.executor import run_jobs
    from agent_rsi.sqlexec import SQLRunner
    S = {s["state_id"]: s for s in _jsonl(os.path.join(a.out, "states.jsonl"))}
    P = [p for f in sorted(os.listdir(a.out)) if f.startswith("proposals_") for p in _jsonl(os.path.join(a.out, f))]
    O = load_jsonl(os.path.join(a.splits, "hidden", "O.jsonl"))
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    out = os.path.join(a.out, "o_eval.jsonl")
    done = {d["unit"] for d in _jsonl(out)} if os.path.exists(out) else set()
    units = {}
    for s in S.values():
        units.setdefault(unit(s["parent"], s["executor"]), (s["parent"], s["executor"]))
    for p in P:
        if p["valid"]:
            ex = S[p["state_id"]]["executor"]; units.setdefault(unit(p["harness"], ex), (p["harness"], ex))
    todo = [k for k in units if k not in done]
    log(f"{len(units)} distinct configurations, {len(todo)} to evaluate on O ({len(O)} items)")
    if not todo:
        return
    executor = _executor(a); runner = SQLRunner(a.bird, a.timeout, a.workers)
    for i in range(0, len(todo), a.chunk):
        chunk = todo[i:i + a.chunk]
        jobs = [{"item": it, "harness": Harness(**units[k][0]), "tag": k, "lora": units[k][1]} for k in chunk for it in O]
        res = run_jobs(jobs, executor, runner, a.bird, gold); by = collections.defaultdict(dict)
        for x in res:
            by[x["tag"]][x["qid"]] = int(x["correct"])
        with open(out, "a", encoding="utf-8") as f:
            for k in chunk:
                f.write(json.dumps({"unit": k, "O": "".join(str(by[k][it["qid"]]) for it in O)}) + "\n")
        log(f"evaluated {min(i + a.chunk, len(todo))}/{len(todo)}")


# ---------------------------------------------------------------- analysis (CPU)
def analyze(a):
    import numpy as np
    from tier1_analyze import eb_soft
    S = {s["state_id"]: s for s in _jsonl(os.path.join(a.out, "states.jsonl"))}
    ev = {d["unit"]: np.array([c == "1" for c in d["O"]], dtype=np.int8) for d in _jsonl(os.path.join(a.out, "o_eval.jsonl"))}
    P = [p for f in sorted(os.listdir(a.out)) if f.startswith("proposals_") for p in _jsonl(os.path.join(a.out, f))]
    rows = []
    for p in P:
        s = S[p["state_id"]]; base = ev[unit(s["parent"], s["executor"])]
        if p["valid"]:
            d = ev[unit(p["harness"], s["executor"])].astype(np.int16) - base
            tg, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        else:
            tg, se = 0.0, 0.0
        rows.append({**{k: p[k] for k in ("state_id", "proposer", "level", "k", "valid")}, "changed": "+".join(p["changed"]),
                     "true_gain": tg, "true_se": se})
    tg = np.array([r["true_gain"] for r in rows]); se = np.array([r["true_se"] for r in rows])
    eb = eb_soft(tg, se, a.delta0)
    for r, pi, pd in zip(rows, eb["p_imp"], eb["p_deg"]):
        r["true_class"] = int(1 if (r["true_gain"] - 1.96 * r["true_se"] > 0 and r["true_gain"] >= a.delta0) else
                              -1 if (r["true_gain"] + 1.96 * r["true_se"] < 0 and r["true_gain"] <= -a.delta0) else 0)
        r["p_improve"], r["p_degrade"] = float(pi), float(pd)
    with open(os.path.join(a.out, "ustep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    rng = np.random.default_rng(a.seed); states_ = sorted(S)
    # two primary metrics (pre-registered): soft improvement probability and mean true gain on O of the next proposals
    metrics = [("p_improve", "P(improve)"), ("true_gain", "mean true gain")]

    def per_state(prop, lv, key):
        rs = [r for r in rows if r["proposer"] == prop and r["level"] == lv]
        return {st: float(np.mean([r[key] for r in rs if r["state_id"] == st])) for st in states_ if any(r["state_id"] == st for r in rs)}

    def contrast(prop, x, y, key):
        px, py = per_state(prop, x, key), per_state(prop, y, key)
        d = np.array([px[st] - py[st] for st in states_ if st in px and st in py])
        if not len(d):
            return float("nan"), float("nan"), float("nan")
        boot = sorted(float(d[rng.integers(0, len(d), len(d))].mean()) for _ in range(a.boot))
        return float(d.mean()), boot[int(0.025 * a.boot)], boot[int(0.975 * a.boot) - 1]
    summary = []
    print("\n=== USTEP BEGIN ===")
    print(f"{len(states_)} states, {len(rows)} next-step proposals; truth on O; empirical Bayes prior mean {eb['mu0']:+.4f}, sd {eb['tau']:.4f}")
    for prop in sorted({r["proposer"] for r in rows}):
        print(f"proposer {prop}: level | valid | hard improve | " + " | ".join(f"{lab}: level mean, A(f) vs none [95% CI over states]" for _, lab in metrics))
        for lv in LEVELS:
            rs = [r for r in rows if r["proposer"] == prop and r["level"] == lv]
            cells, rec = [], {"proposer": prop, "level": lv, "n": len(rs), "valid": round(float(np.mean([r["valid"] for r in rs])), 4),
                              "hard_improve": round(float(np.mean([r["true_class"] == 1 for r in rs])), 4)}
            for key, lab in metrics:
                mean = float(np.mean([r[key] for r in rs]))
                rec[f"{key}_mean"] = round(mean, 6)
                if lv == "none":
                    cells.append(f"{mean:+.4f}, (reference)")
                else:
                    m_, lo, hi = contrast(prop, lv, "none", key)
                    rec.update({f"A_{key}": round(m_, 6), f"A_{key}_lo": round(lo, 6), f"A_{key}_hi": round(hi, 6)})
                    cells.append(f"{mean:+.4f}, {m_:+.4f} [{lo:+.4f}, {hi:+.4f}]")
            summary.append(rec)
            print(f"   {lv:10s} | {rec['valid']:.2f}  | {rec['hard_improve']:.3f}        | " + " | ".join(cells))
        for key, lab in metrics:
            dr = contrast(prop, "log_reader", "log", key); bl = contrast(prop, "oracle", "log_reader", key)
            ao = contrast(prop, "oracle", "none", key)
            print(f"   [{lab}] D_recog = A(log_reader) - A(log): {dr[0]:+.4f} [{dr[1]:+.4f}, {dr[2]:+.4f}] | beyond-log = A(oracle) - A(log_reader): "
                  f"{bl[0]:+.4f} [{bl[1]:+.4f}, {bl[2]:+.4f}] | A*(oracle): {ao[0]:+.4f} [{ao[1]:+.4f}, {ao[2]:+.4f}]"
                  + ("  -> A* not above 0: the gap is in generation, D_recog is not read as a recognition gap" if not ao[1] > 0 else ""))
    with open(os.path.join(a.out, "ustep_summary.csv"), "w", newline="", encoding="utf-8") as f:
        head = ["proposer", "level", "n", "valid", "hard_improve"]
        keys = head + sorted({k for rec in summary for k in rec} - set(head))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(summary)
    print("=== USTEP END ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["states", "logs", "diagnose", "propose", "eval", "analyze"])
    ap.add_argument("--runs"); ap.add_argument("--out", required=True)
    ap.add_argument("--n-states", type=int, default=40, help="pre-registration parameter"); ap.add_argument("--n-plat", type=int, default=5)
    ap.add_argument("--k", type=int, default=4, help="next-step proposals per (state, level, proposer)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-o", type=int, default=2000); ap.add_argument("--throughput", type=float, default=1500.0)
    ap.add_argument("--log-broken", type=int, default=8); ap.add_argument("--log-fixed", type=int, default=4)
    ap.add_argument("--proposer", default="/root/autodl-tmp/models/Qwen3-8B"); ap.add_argument("--proposer-name", default="8B")
    ap.add_argument("--reader-model", default="/root/autodl-tmp/models/Qwen3-14B", help="the 14B reference model (log reader and oracle)")
    ap.add_argument("--executor-model", default="/root/autodl-tmp/models/Qwen3-4B")
    ap.add_argument("--bird", default="/root/autodl-tmp/bird"); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--exec-util", type=float, default=0.85); ap.add_argument("--prop-util", type=float, default=0.85)
    ap.add_argument("--think-tokens", type=int, default=2048); ap.add_argument("--bank", type=int, default=20)
    ap.add_argument("--max-fields", type=int, default=2); ap.add_argument("--example-delta", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=30.0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=5); ap.add_argument("--delta0", type=float, default=0.01); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    {"states": states, "logs": logs, "diagnose": diagnose, "propose": propose, "eval": evaluate, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
