#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pools the per-run outputs of the frozen signal_audit.py by condition (exploratory readout, 2026-11-25; no registered
decision depends on it). Reads only analysis/signal_audit/<run>/*.csv and <run>.txt.

  python signal_audit_pool.py analysis/signal_audit > signal_audit_pool.txt"""
import collections
import csv
import glob
import os
import re
import sys

PREFIX = [("F_MnoP_s", "M-noP"), ("F_MnoE_s", "M-noE"), ("F_Mtool0_s", "M-tool0"), ("F_Mjudge_s", "M-judge"), ("F_Mm50_s", "M-m50"),
          ("F_Fclosed_s", "F-closed"), ("F_ME_s", "M-E"), ("F_Mh_s", "M-h"), ("F_M_s", "M")]
ORDER = ["M", "M-noP", "M-noE", "M-h", "M-E", "F-closed", "M-tool0", "M-judge", "M-m50"]
STATES = ["L1s", "L1m", "L1o", "L2", "L3", "NA"]


def cond(run):
    return next(c for p, c in PREFIX if run.startswith(p))


def main(root):
    runs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    by = collections.defaultdict(list)
    for r in runs:
        by[cond(r)].append(r)
    print(f"{len(runs)} runs: " + ", ".join(f"{c} {len(by[c])}" for c in ORDER if c in by))
    print("\n1. Parent-wrong (round, item) cases: share solved by some candidate of the round, by parent failure state (pooled over runs)")
    print(f"{'condition':9s} " + " ".join(f"{s:>16s}" for s in STATES))
    for c in ORDER:
        tot = collections.Counter(); sol = collections.Counter()
        for r in by.get(c, []):
            txt = open(os.path.join(root, r + ".txt"), encoding="utf-8").read()
            m = re.search(r"ordering check.*?: (.*)", txt)
            for st, pct, n in re.findall(r"(L1s|L1m|L1o|L2|L3|NA) ([\d.]+)% \(n=(\d+)\)", m.group(1) if m else ""):
                tot[st] += int(n); sol[st] += round(float(pct) / 100 * int(n))
        print(f"{c:9s} " + " ".join(f"{(100 * sol[s] / tot[s] if tot[s] else float('nan')):6.1f}% (n={tot[s]:5d})" for s in STATES))
    print("\n   Candidate state when the parent is wrong (all candidates, pooled): share that becomes correct (L0), by parent state")
    for c in ORDER:
        cnt = collections.defaultdict(collections.Counter)
        for r in by.get(c, []):
            for row in csv.DictReader(open(os.path.join(root, r, "failure_transitions.csv"), encoding="utf-8")):
                if row["subset"] == "all_parent_wrong":
                    cnt[row["parent_state"]][row["candidate_state"]] += int(row["count"])
        print(f"   {c:9s} " + " ".join(f"{s}->L0 {100 * cnt[s]['L0'] / max(1, sum(cnt[s].values())):5.1f}%" for s in STATES[:5])
              + f" | same state kept: " + " ".join(f"{s} {100 * cnt[s][s] / max(1, sum(cnt[s].values())):4.0f}%" for s in STATES[:5]))
    print("\n2. Value-dependent items (gold SQL has a string literal), tool-enabled runs, all splits pooled")
    for c in ORDER:
        k = collections.Counter(); tool = []
        for r in by.get(c, []):
            txt = open(os.path.join(root, r + ".txt"), encoding="utf-8").read()
            tool.append("tool enabled: True" in txt)
            if "tool enabled: True" in txt:
                for row in csv.DictReader(open(os.path.join(root, r, "tool_use.csv"), encoding="utf-8")):
                    k[row["class"]] += int(row["count"])
        n = sum(k.values())
        if n:
            print(f"   {c:9s} n={n:7d} " + " ".join(f"{x} {100 * k[x] / n:5.2f}%" for x in
                  ["solved", "trigger-blind", "lookup-missed", "observed-unused", "used-but-wrong"]))
        else:
            print(f"   {c:9s} no tool-enabled run ({sum(tool)} of {len(tool)})")
    print("\n3. Item-level flows. Accepted changes on their 200 dev items; block-to-block on V (1,000 items), summed over blocks")
    for c in ORDER:
        acc = []; vin = []; vout = []; vnet = []
        for r in by.get(c, []):
            fi = fo = fn = 0
            for row in csv.DictReader(open(os.path.join(root, r, "flows.csv"), encoding="utf-8")):
                if row["kind"] == "dev_accepted":
                    acc.append((int(row["inflow"]), int(row["outflow"])))
                elif row["kind"] == "V_block":
                    fi += int(row["inflow"]); fo += int(row["outflow"]); fn += int(row["net"])
            vin.append(fi); vout.append(fo); vnet.append(fn)
        na = len(acc); ai = sum(a for a, _ in acc); ao = sum(b for _, b in acc); k = len(vin)
        print(f"   {c:9s} accepted changes {na:3d} (dev inflow {ai}, outflow {ao}) | V per run: inflow {sum(vin) / k:6.1f}, "
              f"outflow {sum(vout) / k:6.1f}, net {sum(vnet) / k:+6.1f} (net / gross {sum(vnet) / max(1, sum(vin) + sum(vout)):+.3f})")


if __name__ == "__main__":
    main(sys.argv[1])
