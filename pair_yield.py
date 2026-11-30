#!/usr/bin/env python3
"""How many reliable preference pairs would a run give the proposer's DPO (MOP section 7, steps 5-6)?
Pairs = two distinct valid candidates of the same round (same parent, same executor, same dev draw).
A pair is reliable when the paired 95% CI of the per-item difference excludes 0 AND |mean difference| >= delta.
Usage: python pair_yield.py runs/<run-id> [--deltas 0,0.02,0.03,0.05] [--rounds-per-block 10]"""
import argparse
import itertools
import json
import os
from collections import defaultdict
from math import sqrt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run")
    ap.add_argument("--deltas", default="0,0.02,0.03,0.05"); ap.add_argument("--rounds-per-block", type=int, default=10)
    a = ap.parse_args()
    deltas = [float(x) for x in a.deltas.split(",")]
    vecs = defaultdict(dict)
    for l in open(os.path.join(a.run, "items.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        if "round" not in d:  # per-block V vectors (signal audit), not candidate comparisons
            continue
        if d["tag"] != "parent":
            vecs[d["round"]][d["tag"]] = d["correct"]
    per_block = defaultdict(lambda: defaultdict(int)); n_pairs = defaultdict(int); diffs = []
    for r, cands in sorted(vecs.items()):
        b = (r - 1) // a.rounds_per_block + 1
        for x, y in itertools.combinations(sorted(cands), 2):
            d = [p - q for p, q in zip(cands[x], cands[y])]
            m = len(d); mean = sum(d) / m
            sd = sqrt(sum((v - mean) ** 2 for v in d) / (m - 1)) if m > 1 else 0.0
            half = 1.96 * sd / sqrt(m)
            n_pairs[b] += 1; diffs.append(abs(mean))
            for dl in deltas:
                if (mean - half > 0 or mean + half < 0) and abs(mean) >= dl:
                    per_block[b][dl] += 1
    print(f"run {os.path.basename(a.run.rstrip('/'))}: candidate pairs per block (distinct, valid, same round)")
    print("block  pairs  " + "  ".join(f"reliable@d>={dl:.2f}" for dl in deltas))
    for b in sorted(n_pairs):
        print(f"{b:5d}  {n_pairs[b]:5d}  " + "  ".join(f"{per_block[b][dl]:>16d}" for dl in deltas))
    cum = 0
    for b in sorted(n_pairs):
        cum += per_block[b][deltas[-2] if len(deltas) > 1 else deltas[0]]
        print(f"cumulative reliable pairs (d>={deltas[-2] if len(deltas) > 1 else deltas[0]:.2f}) after block {b}: {cum}")
    tot = sum(n_pairs.values())
    print(f"total  {tot:5d}  " + "  ".join(f"{sum(per_block[b][dl] for b in n_pairs):>16d}" for dl in deltas))
    diffs.sort()
    if diffs:
        q = lambda p: diffs[min(len(diffs) - 1, int(p * (len(diffs) - 1) + 0.5))]
        print(f"|mean difference| between paired candidates: median {q(0.5):.3f}, p90 {q(0.9):.3f}, max {diffs[-1]:.3f}")


if __name__ == "__main__":
    main()
