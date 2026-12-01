#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXPLORATORY, POST HOC (written 2026-12-01, after all registered results were known). Read-only. No GPU.
No registered decision depends on it.

Question: is the negligible proposer-training effect (HP4) a case of "trained but no effect" or of "hardly trained"?
And a per-seed table from which readers can rebuild the reported differences and costs.

  python exposure_audit.py --out analysis/exposure [--root runs --final runs/final]

Reads, per formal run (run-ID prefixes of the frozen primary/secondary scripts):
  run_manifest.json   condition, seed, train_proposer / train_executor flags
  checkpoints.csv     per block boundary and role: replaced (1 = update applied), pairs or items used, losses, note
  block_eval.csv      reliable_pairs per block, cumulative learn_cost_gpu_h
  rounds.csv          accepted harness changes per round
and the final-test units through the frozen primary_analyze.Final (T greedy pass@1).

Writes only into --out: exposure_audit.json, per_run.csv, console.txt.
Self-checks against the archived outputs (analysis/primary/primary_results.json, analysis/exploratory/
exploratory_readouts.json): HP2 per-seed differences, HP4 cell means, per-condition mean pass@1 and learning cost.
Any mismatch is printed and the script exits with status 2."""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import primary_analyze as PA  # noqa: E402  (frozen; only its data-access helpers are used)
import secondary_analyze as SA  # noqa: E402

TOL = 1e-9


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def run_record(rd):
    """Exposure and cost of one run directory (pure file parsing; no final-test data)."""
    man = json.load(open(os.path.join(rd, "run_manifest.json"), encoding="utf-8"))
    ck = read_csv(os.path.join(rd, "checkpoints.csv"))
    be = read_csv(os.path.join(rd, "block_eval.csv"))
    rounds = read_csv(os.path.join(rd, "rounds.csv"))
    prop = sorted((r for r in ck if r.get("role") == "proposer"), key=lambda r: int(r["block"]))
    exe = sorted((r for r in ck if r.get("role") == "executor"), key=lambda r: int(r["block"]))
    blocks = [r for r in be if num(r.get("block")) is not None]
    last = max(blocks, key=lambda r: int(r["block"])) if blocks else {}
    acc = [r for r in rounds if (r.get("accepted_id") or "").strip() not in ("", "None", "null")]
    return {
        "run": os.path.basename(rd.rstrip("/")), "condition": man.get("condition"), "seed": man.get("seed"),
        "train_proposer": bool(man.get("train_proposer")), "train_executor": bool(man.get("train_executor")),
        "gate_m": (man.get("args") or {}).get("m"),
        "proposer_boundaries_logged": len(prop),
        "proposer_updates": sum(int(num(r.get("replaced")) or 0) for r in prop),
        "proposer_skipped": sum(1 for r in prop if (r.get("note") or "").startswith("skipped")),
        "proposer_pairs_by_boundary": [int(num(r.get("train_tokens_or_pairs")) or 0) for r in prop],
        "proposer_loss_first_last": [[num(r.get("loss_first")), num(r.get("loss_last"))]
                                     for r in prop if int(num(r.get("replaced")) or 0) == 1],
        "reliable_pairs_by_block": [int(num(r.get("reliable_pairs")) or 0)
                                    for r in sorted(blocks, key=lambda r: int(r["block"])) if int(r["block"]) > 0],
        "executor_boundaries_logged": len(exe),
        "executor_trained": sum(1 for r in exe if (r.get("ckpt_hash") or "").strip()),
        "executor_replaced": sum(int(num(r.get("replaced")) or 0) for r in exe),
        "executor_items_by_boundary": [int(num(r.get("train_items_n")) or 0) for r in exe],
        "harness_acceptances": len(acc), "rounds_logged": len(rounds),
        "learn_cost_gpu_h": num(last.get("learn_cost_gpu_h")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs"); ap.add_argument("--final", default="runs/final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--primary-json", default="analysis/primary/primary_results.json")
    ap.add_argument("--exploratory-json", default="analysis/exploratory/exploratory_readouts.json")
    a = ap.parse_args()
    if os.path.abspath(a.out).startswith(os.path.abspath(a.root) + os.sep):
        sys.exit("refusing to write inside the runs directory")
    os.makedirs(a.out, exist_ok=True)

    F = PA.Final(a.final); s0 = F.pass1("S0")
    runs = {c: (PA.runs_of(a.root, c) if c in PA.PREFIX else SA._runs(a.root, SA.PREFIX[c])) for c in SA.COND_ORDER}
    recs = []
    for c in SA.COND_ORDER:
        for s, rd in sorted(runs[c].items()):
            r = run_record(rd); r["cond_label"] = c; r["seed_from_dir"] = s
            r["T_pass1"] = F.pass1("final", os.path.basename(rd.rstrip("/")))
            recs.append(r)
    by = {(r["cond_label"], r["seed_from_dir"]): r for r in recs}

    # ---------------- self-checks against archived outputs
    problems = []
    P = json.load(open(a.primary_json, encoding="utf-8"))
    hp2 = P["tests"]["HP2"]
    d2 = [by[("M", s)]["T_pass1"] - by[("F-closed", s)]["T_pass1"] for s in hp2["seeds"]]
    if any(abs(round(x, 5) - y) > 1e-5 for x, y in zip(d2, hp2["per_seed"])) or abs(np.mean(d2) - hp2["estimate"]) > 1e-6:
        problems.append(f"HP2 per-seed differences {d2} do not match {hp2['per_seed']}")
    for c, v in P["tests"]["HP4"]["cell_means"].items():
        m = np.mean([by[(c, s)]["T_pass1"] for s in P["tests"]["HP4"]["seeds"]])
        if abs(m - v) > 1e-6:
            problems.append(f"HP4 cell mean {c}: {m} vs archived {v}")
    E = json.load(open(a.exploratory_json, encoding="utf-8"))
    for c, v in E["E1_pass1"].items():
        m = np.mean([r["T_pass1"] for r in recs if r["cond_label"] == c])
        if abs(m - v["mean"]) > 1e-6:
            problems.append(f"E1 mean {c}: {m} vs archived {v['mean']}")
    for c, v in E["E3_learn_cost"].items():
        xs = [r["learn_cost_gpu_h"] for r in recs if r["cond_label"] == c and r["learn_cost_gpu_h"] is not None]
        if v.get("mean_gpu_h") is not None and abs(np.mean(xs) - v["mean_gpu_h"]) > 1e-4:
            problems.append(f"E3 cost {c}: {np.mean(xs)} vs archived {v['mean_gpu_h']}")

    # ---------------- summaries
    lines = [f"S0 T pass@1 = {s0:.4f}", ""]
    lines.append("A. Proposer training exposure (conditions with train_proposer; 3 block boundaries per run)")
    lines.append(f"{'cond':9s} {'runs':>4s} {'updates/run':>12s} {'runs w/ 0':>9s} {'runs w/ 3':>9s} "
                 f"{'pairs at last boundary (min/median/max)':>40s}")
    summ = {}
    for c in SA.COND_ORDER:
        rs = [r for r in recs if r["cond_label"] == c and r["train_proposer"]]
        if not rs:
            continue
        ups = [r["proposer_updates"] for r in rs]
        lastp = [r["proposer_pairs_by_boundary"][-1] if r["proposer_pairs_by_boundary"] else 0 for r in rs]
        summ[c] = {"runs": len(rs), "updates_per_run": ups, "mean_updates": float(np.mean(ups)),
                   "runs_zero_updates": sum(u == 0 for u in ups), "runs_three_updates": sum(u == 3 for u in ups),
                   "pairs_at_last_boundary": lastp}
        lines.append(f"{c:9s} {len(rs):4d} {np.mean(ups):12.2f} {summ[c]['runs_zero_updates']:9d} "
                     f"{summ[c]['runs_three_updates']:9d} {min(lastp):>14d} / {int(np.median(lastp)):d} / {max(lastp):d}")
    lines.append("")
    lines.append("B. Per-seed endpoints, seeds 1-8 (T pass@1, percentage points relative to S0)")
    lines.append(f"{'seed':>4s} {'M':>7s} {'F-closed':>9s} {'M-E':>7s} {'M-S0':>7s} {'F-S0':>7s} {'M-F':>7s} {'M-(M-E)':>8s}")
    seeds8 = [s for s in range(1, 9) if ("M", s) in by and ("F-closed", s) in by and ("M-E", s) in by]
    per_seed = []
    for s in seeds8:
        m, f, e = by[("M", s)]["T_pass1"], by[("F-closed", s)]["T_pass1"], by[("M-E", s)]["T_pass1"]
        per_seed.append({"seed": s, "M": m, "F-closed": f, "M-E": e})
        lines.append(f"{s:4d} {100*m:7.2f} {100*f:9.2f} {100*e:7.2f} {100*(m-s0):+7.2f} {100*(f-s0):+7.2f} "
                     f"{100*(m-f):+7.2f} {100*(m-e):+8.2f}")
    if per_seed:
        mm = np.mean([p["M"] for p in per_seed]); ff = np.mean([p["F-closed"] for p in per_seed])
        lines.append(f"mean {100*mm:7.2f} {100*ff:9.2f} {100*np.mean([p['M-E'] for p in per_seed]):7.2f} "
                     f"{100*(mm-s0):+7.2f} {100*(ff-s0):+7.2f} {100*(mm-ff):+7.2f}")
    lines.append("")
    lines.append("C. Per run: condition, seed, T pass@1, learning cost, harness acceptances, executor and proposer updates")
    for r in recs:
        lines.append(f"{r['cond_label']:9s} s{r['seed_from_dir']:<3d} T={100*r['T_pass1']:6.2f} "
                     f"cost={r['learn_cost_gpu_h'] if r['learn_cost_gpu_h'] is not None else float('nan'):6.3f} GPU-h "
                     f"acc={r['harness_acceptances']:2d}/{r['rounds_logged']:2d} "
                     f"exec trained/replaced={r['executor_trained']}/{r['executor_replaced']} "
                     f"DPO updates={r['proposer_updates']} pairs={r['proposer_pairs_by_boundary']}")
    lines.append("")
    lines.append("SELF-CHECKS: " + ("all passed" if not problems else "FAILED"))
    lines += [f"  {p}" for p in problems]

    out = {"exploratory": True, "post_hoc": True, "written": "2026-12-01",
           "script_sha256": sha(__file__), "primary_analyze_sha256": sha(PA.__file__),
           "secondary_analyze_sha256": sha(SA.__file__), "S0_T_pass1": s0,
           "proposer_exposure": summ, "per_seed_1_8": per_seed, "runs": recs, "self_check_problems": problems}
    json.dump(out, open(os.path.join(a.out, "exposure_audit.json"), "w", encoding="utf-8"), indent=1)
    cols = ["cond_label", "seed_from_dir", "run", "T_pass1", "learn_cost_gpu_h", "harness_acceptances", "rounds_logged",
            "executor_trained", "executor_replaced", "proposer_updates", "proposer_skipped", "proposer_pairs_by_boundary",
            "reliable_pairs_by_block", "gate_m"]
    with open(os.path.join(a.out, "per_run.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in recs:
            w.writerow([json.dumps(r[c]) if isinstance(r[c], list) else r[c] for c in cols])
    text = "\n".join(lines)
    open(os.path.join(a.out, "console.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text)
    print(f"\nscript sha256 {out['script_sha256']}")
    sys.exit(2 if problems else 0)


if __name__ == "__main__":
    main()
