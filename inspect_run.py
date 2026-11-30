#!/usr/bin/env python3
"""Summarise a loop run: per candidate what changed relative to its parent, gain, p-value, thinking use.
Usage: python inspect_run.py runs/<run-id> [--full]"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rsi.harness import EDITABLE, Harness  # noqa: E402


def short(v, n):
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    s = s.replace("\n", " / ")
    return s if len(s) <= n else s[:n] + "..."


def main():
    run = sys.argv[1]; full = "--full" in sys.argv; n = 2000 if full else 160
    cands = {r["candidate_id"]: r for r in csv.DictReader(open(os.path.join(run, "candidates.csv"), encoding="utf-8"))}
    parent = Harness().to_dict(); last_round = None; pending = None
    for line in open(os.path.join(run, "candidates_detail.jsonl"), encoding="utf-8"):
        d = json.loads(line); c = cands.get(d["id"], {})
        if d["round"] != last_round:
            if pending is not None:  # the accepted candidate becomes the parent only for the NEXT round
                parent, pending = pending, None
            print(f"\n=== round {d['round']} ===")
            last_round = d["round"]
        print(f"{d['id']}: valid={d['valid']} gain={c.get('dev_gain')} p={c.get('p_value')} wins/losses={c.get('n_pos')}/{c.get('n_neg')} "
              f"accepted={c.get('accepted')} | think {d['think_tokens']} tok{' (CAPPED)' if d['think_capped'] else ''}, answer {d['answer_tokens']} tok")
        print(f"   rationale: {short(d['rationale'], n)}")
        if d["notes"]:
            print(f"   notes: {d['notes']}")
        if d["harness"]:
            for k in EDITABLE:
                if d["harness"].get(k) != parent.get(k):
                    v = d["harness"][k]
                    if k == "examples":
                        v = [e.get("id") for e in v]
                    print(f"   changed {k} ({len(json.dumps(d['harness'][k], ensure_ascii=False))} chars): {short(v, n)}")
        else:
            print(f"   answer head: {short(d['answer_head'], n)}")
        if c.get("accepted") == "1" and d["harness"]:
            pending = d["harness"]


if __name__ == "__main__":
    main()
