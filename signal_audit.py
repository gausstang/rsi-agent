#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Signal audit: where feedback signal is lost (no GPU needed; reads a run's logs).

  python signal_audit.py --run runs/<run-id> [--splits /root/autodl-tmp/splits] [--out runs/<run-id>/audit]

Needs items_detail.jsonl.gz (code v0.4.1+). Three analyses, written as CSV and summarised on screen:

1. Failure states of wrong answers (descriptive, NOT assumed to be an ordered scale):
     L0 correct | L1s syntax error | L1m schema error (no such table/column, ambiguous) | L1o other error or timeout
     L2 executed, empty result | L3 executed, non-empty but wrong | NA no SQL produced
   Transitions parent -> candidate on items the parent answers wrongly (same round, same item), overall and on
   items that stay wrong in every round they are drawn (persistently wrong: a within-run proxy for zero-bin items).
   Ordering check: for each parent state, the share of (round, item) cases some candidate of that round solves.
   A state counts as "closer" only if this share is empirically higher - the audit reports it, it does not assume it.
2. Value-lookup use on items whose gold SQL contains a string literal ("value-dependent"), tool-enabled runs only:
     solved | trigger-blind (no lookup call) | lookup-missed (called; no returned value equals a gold literal)
     | observed-unused (a returned value equals a gold literal, the final SQL does not contain it)
     | used-but-wrong (the literal is in the final SQL, the answer is still wrong)
3. Item-level flows: for each accepted change, dev items fixed (inflow) and broken (outflow) relative to the parent;
   between consecutive block ends on V, the same two flows. Net change = inflow - outflow (identity per item set).
   These are ITEM-level flows; they are not the candidate-level terms of G1 (an accepted good candidate also breaks
   some items), so the two decompositions are reported separately."""
import argparse
import collections
import csv
import gzip
import json
import os
import re

SYNTAX = re.compile(r"syntax error|incomplete input|unrecognized token|near \"", re.I)
SCHEMA = re.compile(r"no such (table|column)|ambiguous column|has no column|no such function", re.I)
LIT = re.compile(r"'((?:[^']|'')+)'")


def state(x):
    if x.get("correct"):
        return "L0"
    if not x.get("final_sql"):
        return "NA"
    st = x.get("exec_status")
    if st == "ok":
        return "L2" if (x.get("n_rows") or 0) == 0 else "L3"
    msg = x.get("final_error") or x.get("first_error") or ""
    if st == "error" and SYNTAX.search(msg):
        return "L1s"
    if st == "error" and SCHEMA.search(msg):
        return "L1m"
    return "L1o"


def gold_literals(sql):
    out = set()
    for m in LIT.finditer(sql or ""):
        v = m.group(1).replace("''", "'")
        if re.search(r"[A-Za-z\u4e00-\u9fff]", v) and not re.fullmatch(r"\d{4}-\d{2}(-\d{2})?.*", v):
            out.add(v)
    return out


def tool_class(x, lits):
    if x.get("correct"):
        return "solved"
    if not x.get("tool_calls"):
        return "trigger-blind"
    returned = {v.lower() for call in (x.get("tool_log") or []) for v in call.get("values", [])}
    hit = [l for l in lits if l.lower() in returned]
    if not hit:
        return "lookup-missed"
    sql = x.get("final_sql") or ""
    return "used-but-wrong" if any(l in sql for l in hit) else "observed-unused"


def load_items(splits):
    items = {}
    for name in ("D", "L_fb"):
        p = os.path.join(splits, "visible", f"{name}.jsonl")
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                it = json.loads(l); items[it["qid"]] = it
    p = os.path.join(splits, "hidden", "V.jsonl")
    if os.path.exists(p):  # gold SQL of V is only needed for the value-lookup audit of block-end evaluations
        for l in open(p, encoding="utf-8"):
            it = json.loads(l); items[it["qid"]] = it
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "audit"); os.makedirs(out, exist_ok=True)
    path = os.path.join(a.run, "items_detail.jsonl.gz")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: per-item detail is written by run_loop.py v0.4.1 and later")
    man = json.load(open(os.path.join(a.run, "run_manifest.json"), encoding="utf-8"))
    tool_on = not man["args"].get("no_tool", False)
    items = load_items(a.splits)
    rows = [json.loads(l) for l in gzip.open(path, "rt", encoding="utf-8")]
    dev = [x for x in rows if x.get("split") == "D"]
    by_round = collections.defaultdict(lambda: collections.defaultdict(dict))
    for x in dev:
        by_round[x["round"]][x["tag"]][x["qid"]] = x
    # 1. failure states and transitions on parent-wrong items
    ever_right = collections.defaultdict(bool)
    for r, tags in by_round.items():
        for q, x in tags.get("parent", {}).items():
            ever_right[q] |= bool(x.get("correct"))
    trans, trans_persist = collections.Counter(), collections.Counter()
    solved_by_state, seen_by_state = collections.Counter(), collections.Counter()
    for r, tags in by_round.items():
        par = tags.get("parent", {})
        cands = [t for t in tags if t != "parent"]
        for q, px in par.items():
            ps = state(px)
            if ps == "L0":
                continue
            seen_by_state[ps] += 1
            if any(tags[c].get(q, {}).get("correct") for c in cands):
                solved_by_state[ps] += 1
            for c in cands:
                cx = tags[c].get(q)
                if cx is None:
                    continue
                cs = state(cx)
                trans[(ps, cs)] += 1
                if not ever_right[q]:
                    trans_persist[(ps, cs)] += 1
    states = ["L1s", "L1m", "L1o", "NA", "L2", "L3", "L0"]
    with open(os.path.join(out, "failure_transitions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["subset", "parent_state", "candidate_state", "count"])
        for name, tr in (("all_parent_wrong", trans), ("persistently_wrong", trans_persist)):
            for (p_, c_), n in sorted(tr.items()):
                w.writerow([name, p_, c_, n])
    # 2. value-lookup use
    tool_counts = collections.Counter(); tool_by_split = collections.defaultdict(collections.Counter)
    for x in rows:
        it = items.get(x["qid"])
        lits = gold_literals(it.get("SQL")) if it else set()
        if not lits or not tool_on:
            continue
        k = tool_class(x, lits); tool_counts[k] += 1; tool_by_split[x.get("split")][k] += 1
    with open(os.path.join(out, "tool_use.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["split", "class", "count"])
        for sp, c in sorted(tool_by_split.items()):
            for k, n in sorted(c.items()):
                w.writerow([sp, k, n])
    # 3. item-level flows
    flows = []
    acc = {}
    if os.path.exists(os.path.join(a.run, "rounds.csv")):
        for r_ in csv.DictReader(open(os.path.join(a.run, "rounds.csv"), encoding="utf-8")):
            if r_["accepted_id"]:
                acc[int(r_["round"])] = r_["accepted_id"]
    for r, cid in sorted(acc.items()):
        par, cand = by_round[r].get("parent", {}), by_round[r].get(cid, {})
        qs = [q for q in par if q in cand]
        inflow = sum(1 for q in qs if not par[q]["correct"] and cand[q]["correct"])
        outflow = sum(1 for q in qs if par[q]["correct"] and not cand[q]["correct"])
        flows.append(["dev_accepted", r, cid, len(qs), inflow, outflow, inflow - outflow])
    vvec = [json.loads(l) for l in open(os.path.join(a.run, "items.jsonl"), encoding="utf-8") if '"tag": "V"' in l]
    vvec.sort(key=lambda d: d["block"])
    for prev, cur in zip(vvec, vvec[1:]):
        p = dict(zip(prev["qids"], prev["correct"])); c = dict(zip(cur["qids"], cur["correct"]))
        qs = [q for q in p if q in c]
        inflow = sum(1 for q in qs if not p[q] and c[q]); outflow = sum(1 for q in qs if p[q] and not c[q])
        flows.append(["V_block", cur["block"], f"{prev['block']}->{cur['block']}", len(qs), inflow, outflow, inflow - outflow])
    with open(os.path.join(out, "flows.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["kind", "round_or_block", "id", "items", "inflow", "outflow", "net"]); w.writerows(flows)
    # summary
    print("\n=== SIGNAL AUDIT BEGIN ===")
    print(f"run {a.run} | dev records {len(dev)} | rounds {len(by_round)} | tool enabled: {tool_on}")
    tot = sum(trans.values())
    print("1. parent-wrong items: candidate state distribution (all candidates)")
    for p_ in states[:-1]:
        row = {c_: trans[(p_, c_)] for c_ in states if trans[(p_, c_)]}
        n = sum(row.values())
        if n:
            print(f"   parent {p_:3s} (n={n}): " + ", ".join(f"{c_} {v / n:.0%}" for c_, v in row.items()))
    print("   ordering check, P(some candidate in the round solves it | parent state): " +
          ", ".join(f"{s_} {solved_by_state[s_] / seen_by_state[s_]:.1%} (n={seen_by_state[s_]})" for s_ in states[:-1] if seen_by_state[s_]))
    pt = sum(trans_persist.values())
    moved = sum(n for (p_, c_), n in trans_persist.items() if c_ != p_ and c_ != "L0")
    print(f"   persistently wrong items: {pt} candidate answers, {moved} ({moved / max(1, pt):.1%}) change failure state without becoming correct")
    if tool_counts:
        n = sum(tool_counts.values())
        print("2. value-dependent items (gold SQL has a string literal): " + ", ".join(f"{k} {v / n:.1%}" for k, v in sorted(tool_counts.items())) + f" (n={n})")
    else:
        print("2. value-lookup audit skipped (tool disabled or no value-dependent items)")
    if flows:
        print("3. item-level flows (inflow / outflow / net):")
        for fl in flows:
            print(f"   {fl[0]:13s} {str(fl[1]):>3s} {fl[2]:>10s}: {fl[4]:4d} / {fl[5]:4d} / {fl[6]:+d} of {fl[3]}")
    print(f"CSV written to {out}")
    print("=== SIGNAL AUDIT END ===")


if __name__ == "__main__":
    main()
