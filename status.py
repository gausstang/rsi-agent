#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-screen status of closed-loop runs, for the checkpoints of the formal phase (no GPU, reads logs only).

  python status.py                    # every run under runs/ whose id starts with F_
  python status.py --prefix P_        # pilot runs
  python status.py --runs runs/F_M_s1,runs/F_Mh_s1

One line per run: condition, seed, code version, blocks finished, V at each block end, harness acceptances, executor
replacements, proposer updates, hours, and the design checks of its condition. It reports whether the experiment ran as
designed; it is not an analysis (the formal analysis follows the pre-registration after all runs end).
Design checks: F-closed - no dev evaluation, no training; M-judge - judge_gate.jsonl exists and decided every round;
C-tool0 - no tool call in any logged answer; M-h - no executor or proposer update; M-noP - no proposer update;
M-noE - no executor update; M-E - no harness candidate; every run - same code version as the first, 4 blocks done."""
import argparse
import csv
import datetime
import glob
import gzip
import json
import os


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8"))) if os.path.exists(path) else []


def check(run):
    man = json.load(open(os.path.join(run, "run_manifest.json"), encoding="utf-8"))
    cond = man["condition"]; ver = man.get("code_version", "?")
    be = rows(os.path.join(run, "block_eval.csv")); rd = rows(os.path.join(run, "rounds.csv"))
    ck = rows(os.path.join(run, "checkpoints.csv")); cands = rows(os.path.join(run, "candidates.csv"))
    blocks_cfg = man["args"].get("blocks", 4)
    v = [r["V_pass1"] for r in be]
    acc = sum(1 for r in rd if r.get("accepted_id"))
    ex = sum(1 for r in ck if r["role"] == "executor" and r["replaced"] == "1")
    pr = sum(1 for r in ck if r["role"] == "proposer" and r["replaced"] == "1")
    files = [os.path.join(run, f) for f in os.listdir(run)]
    t0 = datetime.datetime.fromisoformat(man["created"]); t1 = datetime.datetime.fromtimestamp(max(os.path.getmtime(f) for f in files))
    hours = (t1 - t0).total_seconds() / 3600
    issues, notes = [], []
    done = max([int(r["block"]) for r in be] + [0])
    if done < blocks_cfg:
        issues.append(f"only {done}/{blocks_cfg} blocks")
    if cond == "F-closed":
        if any(r.get("parent_acc") not in ("", None) for r in rd):
            issues.append("dev evaluated")
        if ex or pr or os.path.isdir(os.path.join(run, "adapters")) and glob.glob(os.path.join(run, "adapters", "*", "*", "adapter_*")):
            issues.append("trained")
    if cond == "M-judge":
        # the self-judgement runs in every round that has at least one valid, non-duplicate candidate; a round
        # without such a candidate has nothing to judge (and cannot accept), so it is reported, not flagged
        jg = os.path.join(run, "judge_gate.jsonl")
        judged_rounds = {json.loads(l)["round"] for l in open(jg, encoding="utf-8")} if os.path.exists(jg) else set()
        need = {int(r["round"]) for r in cands if r.get("valid") == "1" and not r.get("dup_of")}
        if not judged_rounds and need:
            issues.append("no judge_gate.jsonl")
        elif need - judged_rounds:
            issues.append(f"judge missing in {len(need - judged_rounds)} rounds with candidates")
        empty = len(rd) - len(need)
        if empty and not (need - judged_rounds):
            notes.append(f"{empty} rounds without valid candidates")
    if "C-tool0" in cond:
        det = os.path.join(run, "items_detail.jsonl.gz")
        if os.path.exists(det):
            n = sum(1 for l in gzip.open(det, "rt", encoding="utf-8") if json.loads(l).get("tool_calls"))
            if n:
                issues.append(f"{n} answers used the tool")
        else:
            issues.append("no items_detail (code < v0.4.1)")
    if cond == "M-h" and (ex or pr):
        issues.append("updated a model")
    if cond == "M-noP" and pr:
        issues.append("proposer updated")
    if cond == "M-noE" and ex:
        issues.append("executor updated")
    if cond == "M-E" and cands:
        issues.append("harness candidates present")
    return {"run": os.path.basename(run), "cond": cond, "seed": man["seed"], "ver": ver, "blocks": f"{done}/{blocks_cfg}",
            "V": " ".join(v), "acc": acc, "ex": ex, "pr": pr, "h": hours, "issues": issues, "notes": notes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None); ap.add_argument("--prefix", default="F_"); ap.add_argument("--root", default="runs")
    a = ap.parse_args()
    runs = a.runs.split(",") if a.runs else sorted(d for d in glob.glob(os.path.join(a.root, a.prefix + "*"))
                                                    if os.path.exists(os.path.join(d, "run_manifest.json")))
    if not runs:
        raise SystemExit("no runs found")
    res = [check(r) for r in runs]
    ref_ver = res[0]["ver"]
    print(f"{'run':18s} {'condition':14s} {'seed':>4s} {'ver':>6s} {'blocks':>6s} | {'V at block ends':32s} | acc | ex | pr | hours | design checks")
    for r in res:
        if r["ver"] != ref_ver:
            r["issues"].append(f"code {r['ver']} != {ref_ver}")
        print(f"{r['run']:18s} {r['cond']:14s} {r['seed']:>4} {r['ver']:>6s} {r['blocks']:>6s} | {r['V']:32s} | {r['acc']:>3} | {r['ex']:>2} | {r['pr']:>2} | "
              f"{r['h']:5.1f} | {'OK' if not r['issues'] else '; '.join(r['issues'])}"
              + (f" ({'; '.join(r['notes'])})" if r['notes'] else ""))
    bad = [r for r in res if r["issues"]]
    print(f"\n{len(res)} runs, {len(bad)} with issues" + ("" if not bad else ": " + ", ".join(r["run"] for r in bad)))


if __name__ == "__main__":
    main()
