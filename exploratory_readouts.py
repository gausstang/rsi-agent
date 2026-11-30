#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXPLORATORY readouts from existing final-test units (2026-11-15, after unblinding; no GPU; no registered decision
depends on them). Imports the frozen primary_analyze and secondary_analyze definitions.

  python exploratory_readouts.py --out analysis/exploratory [--root runs --final runs/final]

E1  T pass@1 per condition (all run-ID prefixes), mean and 95% t interval, with each condition minus S0.
E2  Paired contrasts by seed against M-E (executor SFT at block boundaries only: no harness search, no proposer):
    M - M-E and M-noP - M-E on seeds present in both; Student t. Answers whether the harness loop adds anything
    beyond the executor-SFT loop.
E3  Learning cost per condition: learn_cost_gpu_h at block 4 of block_eval.csv (cumulative), mean per condition.
E4  Sampling on top of training: execution-consistency vote over each run's existing 32 final samples on T (no gold),
    against its greedy pass@1 and against the S0 vote (TTS@32), per condition."""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import primary_analyze as PA  # noqa: E402
import secondary_analyze as SA  # noqa: E402


def run(a):
    F = PA.Final(a.final); b = os.path.basename; out = {"exploratory": True, "secondary_analyze_sha256": SA.sha(SA.__file__)}
    runs = {c: (PA.runs_of(a.root, c) if c in PA.PREFIX else SA._runs(a.root, SA.PREFIX[c])) for c in SA.COND_ORDER}
    s0 = F.pass1("S0"); s0vote = SA.vote_correct(F.rows("S0", None, mode="sample", n=32))
    E1, E3, E4 = {}, {}, {}
    p1 = {}
    for c in SA.COND_ORDER:
        if not runs[c]:
            continue
        p1[c] = {s: F.pass1("final", b(rd)) for s, rd in runs[c].items()}
        v = np.array(list(p1[c].values()))
        E1[c] = {"n": len(v), "mean": float(v.mean()), "ci95": PA.t_ci(v, 0.95) if len(v) > 1 else None,
                 "minus_S0": SA.tsum(v - s0, "two") if len(v) > 1 else None}
        costs = []
        for rd in runs[c].values():
            p = os.path.join(rd, "block_eval.csv")
            if os.path.exists(p):
                rows = [r for r in csv.DictReader(open(p, encoding="utf-8")) if r.get("learn_cost_gpu_h") not in (None, "")]
                if rows:
                    costs.append(float(max(rows, key=lambda r: int(r["block"]))["learn_cost_gpu_h"]))
        E3[c] = {"n": len(costs), "mean_gpu_h": float(np.mean(costs)) if costs else None,
                 "min": float(min(costs)) if costs else None, "max": float(max(costs)) if costs else None}
        votes = []
        for s, rd in runs[c].items():
            try:
                votes.append((SA.vote_correct(F.rows("final", b(rd), mode="sample", n=32)), p1[c][s]))
            except KeyError:
                pass
        if votes:
            vv = np.array(votes)
            E4[c] = {"n": len(vv), "vote32_mean": float(vv[:, 0].mean()), "vote32_minus_greedy": SA.tsum(vv[:, 0] - vv[:, 1], "two"),
                     "vote32_minus_S0_vote32": SA.tsum(vv[:, 0] - s0vote, "two")}
    E2 = {}
    for c in ("M", "M-noP", "M-noE", "M-h"):
        if c in p1 and "M-E" in p1:
            seeds = sorted(set(p1[c]) & set(p1["M-E"]))
            d = np.array([p1[c][s] - p1["M-E"][s] for s in seeds])
            if len(d) > 1:
                E2[f"{c} - M-E"] = {"seeds": seeds, **SA.tsum(d, "two")}
    out.update(S0_pass1=s0, S0_vote32=s0vote, E1_pass1=E1, E2_vs_ME=E2, E3_learn_cost=E3, E4_vote32=E4)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "exploratory_readouts.json"), "w", encoding="utf-8"), indent=1, default=SA._js)
    print("=== EXPLORATORY READOUTS BEGIN ===")
    print(f"S0 pass@1 {s0:.4f}; S0 vote@32 {s0vote:.4f}")
    for c, e in E1.items():
        m = e["minus_S0"]; cost = E3.get(c, {}).get("mean_gpu_h"); v = E4.get(c)
        print(f"{c:9s} n={e['n']:2d} pass@1 {e['mean']:.4f}" + (f" | -S0 {m['estimate']:+.4f} [{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}]" if m else "")
              + (f" | learn cost {cost:.2f} GPU-h" if cost is not None else "")
              + (f" | vote@32 {v['vote32_mean']:.4f} (vs greedy {v['vote32_minus_greedy']['estimate']:+.4f})" if v else ""))
    for k, e in E2.items():
        print(f"{k:12s} {e['estimate']:+.4f} [{e['ci95'][0]:+.4f},{e['ci95'][1]:+.4f}] p={e['p']:.4f} seeds {e['seeds']}")
    print("=== EXPLORATORY READOUTS END ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs"); ap.add_argument("--final", default="runs/final")
    ap.add_argument("--out", default="analysis/exploratory")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
