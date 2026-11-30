#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Positive control with calibration (pre-registered 2026-11-03; first priority per the 2026-11-10 amendment).

  python positive_control.py build   --out runs/pc --parents S0,runs/P_M_s101/final_harness.json,runs/P_Mh_s101/final_harness.json
  python positive_control.py eval    --out runs/pc            # base executor; D', D and O; resumable
  python positive_control.py analyze --out runs/pc

build: for every parent configuration P and every weakening w, W = P with one field weakened; the "restore" edit is
  W -> P. Weakenings (proposal 5.3): "vals" = sample_values_per_col -> 0 (no value examples in the schema prompt),
  "tool" = tool_enabled -> False (value lookup switched off). A weakening that would not change P is skipped.
eval: each distinct configuration (parents and weakened) once on D', D and O with the base executor (no adapter).
analyze:
  calibration (D'): restore gain = mean(P) - mean(W) on D', paired 95% interval; a pair is USED only if the lower
    bound is > 0 (decided before anything else is looked at); failing pairs are reported and not used.
  truth (O): the same gain on O for the used pairs (effect size of the control).
  detection: for m in {50, 200, 800}, 2,000 random dev draws of m items from D without replacement; on each draw the
    loop's own gate test (agent_rsi.gate.sign_flip_p, one-sided, parent = W, candidate = P); detection rate under
    (a) p <= q (the candidate tested alone) and (b) p <= q / 8 (the strictest BH threshold, i.e. the only true positive
    among 8 candidates of a round). alpha = 1 - detection rate. The control shows the gate can detect an effect of
    this size; it does not show that smaller natural improvements are detectable."""
import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tier1_pool import Harness  # noqa: E402  (also applies the frozen module-level settings)
from agent_rsi.common import load_jsonl  # noqa: E402

WEAKEN = {"vals": ("sample_values_per_col", 0), "tool": ("tool_enabled", False)}
SPLITS = {"Dprime": ("hidden", "Dprime.jsonl"), "D": ("visible", "D.jsonl"), "O": ("hidden", "O.jsonl")}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def key(h):
    d = {k: v for k, v in (h if isinstance(h, dict) else h.to_dict()).items() if k != "name"}
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def build(a):
    os.makedirs(a.out, exist_ok=True)
    parents, configs, pairs = [], {}, []
    for p in a.parents.split(","):
        h = Harness().to_dict() if p == "S0" else json.load(open(p, encoding="utf-8"))
        h = {**Harness().to_dict(), **{k: v for k, v in h.items() if k in Harness().to_dict()}}
        if key(h) in {key(x) for _, x in parents}:
            log(f"parent {p} duplicates an earlier parent, skipped"); continue
        parents.append((p, h)); configs[key(h)] = h
    for p, h in parents:
        for w, (field, val) in WEAKEN.items():
            if h[field] == val:
                log(f"{p}: {field} is already {val}, weakening '{w}' skipped"); continue
            wh = {**h, field: val, "name": f"{h.get('name', 'P')}-{w}"}
            configs[key(wh)] = wh
            pairs.append({"parent_src": p, "weakening": w, "field": field, "parent": key(h), "weakened": key(wh)})
    json.dump({"configs": configs, "pairs": pairs, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(a)},
              open(os.path.join(a.out, "pc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"positive control: {len(parents)} parents, {len(pairs)} weaken-restore pairs, {len(configs)} distinct configurations "
          f"to evaluate on D', D and O")


def evaluate(a):
    from agent_rsi.executor import run_jobs
    from agent_rsi.sqlexec import SQLRunner
    from tier1_pool import _executor
    PC = json.load(open(os.path.join(a.out, "pc.json"), encoding="utf-8"))
    out = os.path.join(a.out, "pc_eval.jsonl.gz")
    done = {json.loads(l)["unit"] for l in gzip.open(out, "rt", encoding="utf-8")} if os.path.exists(out) else set()
    todo = [k for k in PC["configs"] if k not in done]
    log(f"{len(PC['configs'])} configurations, {len(todo)} to evaluate")
    if not todo:
        return
    sets = {s: load_jsonl(os.path.join(a.splits, *p)) for s, p in SPLITS.items()}
    gold = {r["qid"]: r for r in load_jsonl(os.path.join(a.splits, "gold_index.jsonl"))}
    executor = _executor(a); runner = SQLRunner(a.bird, a.timeout, a.workers)
    for k in todo:
        t0 = time.time(); h = Harness(**PC["configs"][k])
        jobs = [{"item": it, "harness": h, "tag": f"{k}|{s}", "lora": None} for s, items in sets.items() for it in items]
        by = {}
        for x in run_jobs(jobs, executor, runner, a.bird, gold):
            by.setdefault(x["tag"], {})[x["qid"]] = x
        row = {"unit": k, "sec": round(time.time() - t0, 1)}
        for s, items in sets.items():
            row[s] = "".join("1" if by[f"{k}|{s}"][it["qid"]]["correct"] else "0" for it in items)
        with gzip.open(out, "at", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        log(f"evaluated {PC['configs'][k].get('name')} ({row['sec']:.0f} s)")


def analyze(a):
    import numpy as np
    from agent_rsi.gate import sign_flip_p
    PC = json.load(open(os.path.join(a.out, "pc.json"), encoding="utf-8"))
    ev = {json.loads(l)["unit"]: json.loads(l) for l in gzip.open(os.path.join(a.out, "pc_eval.jsonl.gz"), "rt", encoding="utf-8")}
    vec = lambda k, s: np.array([c == "1" for c in ev[k][s]], dtype=np.int16)
    def gain(p, w, s):
        d = vec(p, s) - vec(w, s); m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        return {"gain": m, "lo": m - 1.96 * se, "hi": m + 1.96 * se}
    rng = random.Random(a.seed); res = []
    for pr in PC["pairs"]:
        cal = gain(pr["parent"], pr["weakened"], "Dprime")
        r = {**pr, "calibration": cal, "used": cal["lo"] > 0}
        if r["used"]:
            r["truth_O"] = gain(pr["parent"], pr["weakened"], "O")
            P, W = vec(pr["parent"], "D"), vec(pr["weakened"], "D"); idx = list(range(len(P)))
            r["detection"] = {}
            for m in (50, 200, 800):
                pv = []
                for _ in range(a.draws):
                    s = rng.sample(idx, m)
                    pv.append(sign_flip_p([int(W[i]) for i in s], [int(P[i]) for i in s])[0])
                pv = np.array(pv)
                r["detection"][m] = {"alone": float((pv <= a.q).mean()), "strictest_bh8": float((pv <= a.q / 8).mean())}
        res.append(r)
    json.dump(res, open(os.path.join(a.out, "pc_results.json"), "w", encoding="utf-8"), indent=1)
    print("=== POSITIVE CONTROL BEGIN ===")
    for r in res:
        c = r["calibration"]
        line = f"{r['parent_src']} / {r['weakening']}: restore gain on D' {c['gain']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] -> {'USED' if r['used'] else 'not used'}"
        if r["used"]:
            t = r["truth_O"]; det = r["detection"]
            line += (f" | O {t['gain']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}] | detection (alone / strictest BH-8): " +
                     ", ".join(f"m={m} {d['alone']:.2f}/{d['strictest_bh8']:.2f}" for m, d in det.items()))
        print(line)
    print(f"{sum(r['used'] for r in res)} of {len(res)} pairs passed calibration")
    print("=== POSITIVE CONTROL END ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval", "analyze"])
    ap.add_argument("--out", default="runs/pc"); ap.add_argument("--parents", default="S0")
    ap.add_argument("--splits", default="/root/autodl-tmp/splits"); ap.add_argument("--bird", default="/root/autodl-tmp/bird")
    ap.add_argument("--executor", default="/root/autodl-tmp/models/Qwen3-4B"); ap.add_argument("--exec-util", type=float, default=0.85)
    ap.add_argument("--timeout", type=float, default=30.0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--draws", type=int, default=2000); ap.add_argument("--q", type=float, default=0.10); ap.add_argument("--seed", type=int, default=20261110)
    ap.add_argument("--backend", default="vllm", help=argparse.SUPPRESS)
    a = ap.parse_args()
    {"build": build, "eval": evaluate, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
