#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Positive control, second calibration attempt (exploratory, registered as Addendum VIII before any evaluation).
The registered control (positive_control.py, 2026-11-10) found 0 of 2 weaken-restore pairs passing calibration, so it
could not show that the gate detects a known improvement. This script only BUILDS a new pair set from S0 with stronger,
pre-specified weakenings; evaluation and analysis use the frozen positive_control.py unchanged:

  python pc2_build.py --out runs/pc2 [--reuse runs/pc]          # writes runs/pc2/pc.json (+ copies S0's evaluation)
  python positive_control.py eval    --out runs/pc2              # GPU, base executor, D', D and O; resumable
  python positive_control.py analyze --out runs/pc2              # calibration on D', truth on O, detection on D

Weakenings of S0 (every pair: weakened -> S0 is the 'restore' edit), all fixed here before any evaluation:
  instr_min      instructions -> "Write one SQLite query that answers the question." (drops the evidence-mapping,
                 backtick-quoting and return-only-requested-columns guidance)
  no_selfcorr    self_correction -> False
  no_workflow    workflow -> "" (drops the identify / look-up / write steps)
  instr_min+no_selfcorr   both of the first two together
The frozen calibration rule decides which pairs are used: a pair is used only if the restore gain on D' has a 95% lower
bound > 0. Unused pairs are reported. Configuration keys are the frozen positive_control.key, so S0's existing evaluation
in --reuse is copied instead of recomputed (same harness, same base executor, same item sets)."""
import argparse
import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import positive_control as PC  # noqa: E402  (frozen; only key() and Harness are used)

MIN_INSTR = "Write one SQLite query that answers the question."
WEAKEN2 = {
    "instr_min": {"instructions": MIN_INSTR},
    "no_selfcorr": {"self_correction": False},
    "no_workflow": {"workflow": ""},
    "instr_min+no_selfcorr": {"instructions": MIN_INSTR, "self_correction": False},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/pc2"); ap.add_argument("--reuse", default="runs/pc")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s0 = PC.Harness().to_dict(); configs = {PC.key(s0): s0}; pairs = []
    for w, change in WEAKEN2.items():
        wh = {**s0, **change, "name": f"S0-{w}"}
        configs[PC.key(wh)] = wh
        pairs.append({"parent_src": "S0", "weakening": w, "field": "+".join(sorted(change)), "parent": PC.key(s0), "weakened": PC.key(wh)})
    json.dump({"configs": configs, "pairs": pairs, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(a),
               "note": "Addendum VIII second calibration attempt; built by pc2_build.py"},
              open(os.path.join(a.out, "pc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    src = os.path.join(a.reuse, "pc_eval.jsonl.gz"); dst = os.path.join(a.out, "pc_eval.jsonl.gz"); copied = 0
    if os.path.exists(src) and not os.path.exists(dst):
        with gzip.open(src, "rt", encoding="utf-8") as f, gzip.open(dst, "wt", encoding="utf-8") as g:
            for line in f:
                if json.loads(line)["unit"] == PC.key(s0):
                    g.write(line); copied += 1
    print(f"positive control v2: {len(pairs)} pairs, {len(configs)} configurations; S0 evaluation copied from {src}: {copied}")


if __name__ == "__main__":
    main()
