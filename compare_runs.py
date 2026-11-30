#!/usr/bin/env python3
"""Compare candidate quality between two loop runs (e.g. without vs with edit-size limits) on the same seed.
Usage: python compare_runs.py runs/<run A> runs/<run B>
Rounds are the independent units: CIs are bootstrapped over rounds (10,000 resamples)."""
import csv
import json
import os
import random
import sys


def load(run):
    c = list(csv.DictReader(open(os.path.join(run, "candidates.csv"), encoding="utf-8")))
    d = {x["id"]: x for x in map(json.loads, open(os.path.join(run, "candidates_detail.jsonl"), encoding="utf-8"))}
    return c, d


def boot(rounds, stat, B=10000, seed=0):
    rng = random.Random(seed); keys = sorted(rounds); vals = []
    for _ in range(B):
        s = [rounds[rng.choice(keys)] for _ in keys]
        vals.append(stat([x for r in s for x in r]))
    vals.sort(); return vals[int(0.025 * B)], vals[int(0.975 * B)]


def summary(run):
    c, d = load(run)
    valid = [x for x in c if x["valid"] == "1" and not x.get("dup_of")]
    by_round = {}
    for x in valid:
        by_round.setdefault(x["round"], []).append(float(x["dev_gain"]))
    gains = [g for r in by_round.values() for g in r]
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    pos = lambda v: sum(g > 0 for g in v) / len(v) if v else float("nan")
    lo, hi = boot(by_round, mean) if by_round else (float("nan"), float("nan"))
    nf = [len(d[x["candidate_id"]].get("changed") or []) for x in valid if x["candidate_id"] in d]
    pc = [d[x["candidate_id"]].get("prompt_chars") or 0 for x in valid if x["candidate_id"] in d]
    disc = [int(x["n_pos"]) + int(x["n_neg"]) for x in valid]
    return {"rounds": len({x["round"] for x in c}), "candidates": len(c), "valid": len(valid),
            "mean_gain": mean(gains), "gain_ci95": (lo, hi), "share_gain_pos": pos(gains),
            "accepted": sum(x["accepted"] == "1" for x in c), "mean_fields_changed": mean(nf),
            "mean_editable_chars": mean(pc), "mean_items_flipped": mean(disc),
            "invalid_reasons": sorted({n for x in c if x["valid"] == "0" for n in d.get(x["candidate_id"], {}).get("notes", [])})[:6]}


def round_means(run):
    c, _ = load(run); out = {}
    for x in c:
        if x["valid"] == "1" and not x.get("dup_of"):
            out.setdefault(x["round"], []).append(float(x["dev_gain"]))
    return {r: sum(v) / len(v) for r, v in out.items()}


def paired_diff(a, b, B=10000, seed=0):
    """B minus A in mean candidate gain, paired by round (same seed => same dev draw each round)."""
    ra, rb = round_means(a), round_means(b)
    common = sorted(set(ra) & set(rb), key=int)
    if not common:
        return None
    d = [rb[r] - ra[r] for r in common]
    rng = random.Random(seed); bs = []
    for _ in range(B):
        s = [d[rng.randrange(len(d))] for _ in d]
        bs.append(sum(s) / len(s))
    bs.sort()
    return len(common), sum(d) / len(d), bs[int(0.025 * B)], bs[int(0.975 * B)]


def main():
    a, b = sys.argv[1], sys.argv[2]
    sa, sb = summary(a), summary(b)
    print(f"{'':24} {os.path.basename(a.rstrip('/')):>22} {os.path.basename(b.rstrip('/')):>22}")
    for k in sa:
        va, vb = sa[k], sb[k]
        f = lambda v: (f"[{v[0]:.3f}, {v[1]:.3f}]" if isinstance(v, tuple) else
                       f"{v:.3f}" if isinstance(v, float) else str(v))
        print(f"{k:24} {f(va):>22} {f(vb):>22}" if k != "invalid_reasons" else f"{k:24} A: {va}\n{'':24} B: {vb}")
    pdf = paired_diff(a, b)
    if pdf:
        n, m, lo, hi = pdf
        print(f"paired by round (n={n}): mean gain B - A = {m:+.3f}, 95% bootstrap CI [{lo:+.3f}, {hi:+.3f}]"
              f"{'  -> CI excludes 0' if lo > 0 or hi < 0 else '  -> CI includes 0'}")


if __name__ == "__main__":
    main()
