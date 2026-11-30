#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnostic for integrity check (i) of gt_sensitivity.py v2 (exploratory, read-only; 2026-11-17). For every question
whose gold result recomputed in `build` differs from gold_index.jsonl: prints the gold SQL, row counts, whether the
query has LIMIT / ORDER BY, and whether its result is the same over three fresh executions; counts how the answers to
these questions were graded; and recomputes HP2 and HP4 with these questions left out (registered and strict).

  python gt_check8.py --out analysis/gt_v2 [--splits /root/autodl-tmp/splits --bird /root/autodl-tmp/bird]"""
import argparse
import collections
import gzip
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gt_sensitivity as G  # noqa: E402
from agent_rsi.sqlexec import SQLRunner, db_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/gt_v2"); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--bird", default="/root/autodl-tmp/bird")
    a = ap.parse_args()
    Q = json.load(open(os.path.join(a.out, "gt_questions.json"), encoding="utf-8"))["questions"]
    GI = G.gold_index(a.splits); T = {it["qid"]: it for it in G.load_T(a.splits)}
    S = json.load(gzip.open(os.path.join(a.out, "strict.json.gz"), "rt", encoding="utf-8"))
    bad = [q for q, v in Q.items() if not v["recomputed_matches_index"]]
    print(f"=== CHECK (i) BEGIN: {len(bad)} questions whose recomputed gold result differs from gold_index.jsonl ===")
    for q in bad:
        it, g, v = T[q], GI.get(q, {}), Q[q]; sql = " ".join(it["SQL"].split()); path = db_file(a.bird, q, it["db_id"])
        reps = [SQLRunner(a.bird, timeout=G.GOLD_TIMEOUT, workers=1).run(path, it["SQL"], max_rows=3) for _ in range(3)]
        hs = [r.get("result_hash") for r in reps]
        print(f"\n{q} [{it['db_id']}] rows: index {g.get('n_rows')}, now {v['recomputed']['n_rows']} | LIMIT {bool(re.search(r'\bLIMIT\b', sql, re.I))}, "
              f"ORDER BY {bool(re.search(r'\bORDER\s+BY\b', sql, re.I))} | 3 fresh runs: {len(set(hs))} distinct result(s); "
              f"any equal to index: {g.get('result_hash') in hs}")
        print(f"  SQL: {sql[:400]}")
        print(f"  first rows now: {reps[0].get('rows')}")
        c = collections.Counter(); codes = collections.Counter()
        for d in S.values():
            if q in d:
                c["answers"] += 1; c["correct"] += d[q][0]; c["strict"] += d[q][1]
                if d[q][0] == 1:
                    codes[d[q][2]] += 1
        print(f"  over {c['answers']} units: execution-correct {c['correct']}, strict-correct {c['strict']}; copy outcomes of correct answers {dict(codes)}")
    for j, name in ((0, "registered"), (1, "strict")):
        acc = {}
        for label, d in S.items():
            val = float(np.mean([d[q][j] for q in d if q not in bad]))
            if label == "S0":
                acc.setdefault("S0", {})[0] = val
            else:
                cnd, s = label.split("|"); acc.setdefault(cnd, {})[int(s)] = val
        r = G.tests(acc); e = r["HP4"]["components"]
        print(f"\n[{name}, without these {len(bad)} questions] HP2 {r['HP2']['estimate']:+.4f} [{r['HP2']['ci95'][0]:+.4f},{r['HP2']['ci95'][1]:+.4f}] "
              f"p={r['HP2']['p']:.5f} -> {'holds' if r['HP2']['holds'] else 'DOES NOT HOLD'} | HP4 executor {e['executor']['estimate']:+.4f}, "
              f"proposer {e['proposer']['estimate']:+.4f} TOST90 [{e['proposer']['tost_ci90'][0]:+.4f},{e['proposer']['tost_ci90'][1]:+.4f}], "
              f"omnibus p={r['HP4']['p']:.5f} -> {'holds' if r['HP4']['holds'] else 'DOES NOT HOLD'}")
    print("=== CHECK (i) END ===")


if __name__ == "__main__":
    main()
