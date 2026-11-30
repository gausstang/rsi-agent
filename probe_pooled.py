#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pooled proposer-probe readout (descriptive; definition registered in Addendum VII, Section 4). Written 2026-11-16
because secondary_analyze.py expects one probe_candidates.csv, while the probe wrote one file per variant
(runs/probe/<variant>/probe_candidates.csv). No GPU; no registered decision depends on it.

  python probe_pooled.py --probe runs/probe --out analysis/probe [--boot 10000]

Definition (unchanged from Addendum VII): for each trained variant, the per-round mean true gain on O minus the
untrained 8B's per-round mean, on the rounds both have; the pooled estimate is the mean over trained variants of that
per-round difference; an invalid proposal counts as gain 0 (valid-only as sensitivity); 95% interval by bootstrap over
rounds. Also reported per variant: candidates, valid share, mean gain, share of positive gains, gate-pass share."""
import argparse
import csv
import glob
import json
import os

import numpy as np


def load(probe):
    rows = []
    for f in sorted(glob.glob(os.path.join(probe, "**", "probe_candidates.csv"), recursive=True)):
        d = os.path.basename(os.path.dirname(f)) if os.path.dirname(f) != probe.rstrip("/") else ""
        for r in csv.DictReader(open(f, encoding="utf-8")):
            valid = str(r["valid"]) == "1"
            rows.append({"dir": d, "variant": r["variant"], "round": int(r["round"]), "valid": valid,
                         "gain": float(r["gain"]) if valid and r["gain"] != "" else 0.0,
                         "passed": str(r.get("passed")) == "1"})
    return rows


def run(a):
    rng = np.random.default_rng(a.seed); rows = load(a.probe)
    if not rows:
        raise SystemExit(f"no probe_candidates.csv under {a.probe}")
    labels = sorted({(r["dir"], r["variant"]) for r in rows})
    base_keys = [k for k in labels if k[1] == a.base]
    if not base_keys:
        raise SystemExit(f"no variant named '{a.base}' found; variants: {labels}")
    base_key = next((k for k in base_keys if k[0] in ("", a.base)), base_keys[0])
    trained = [k for k in labels if k[1] != a.base]
    name = lambda k: k[1] if k[0] in ("", k[1]) else f"{k[0]}/{k[1]}"

    def cell(key, rd, valid_only):
        g = [r["gain"] for r in rows if (r["dir"], r["variant"]) == key and r["round"] == rd and (r["valid"] or not valid_only)]
        return float(np.mean(g)) if g else np.nan
    base_rounds = sorted({r["round"] for r in rows if (r["dir"], r["variant"]) == base_key})
    out = {"probe": a.probe, "base": name(base_key), "trained": [name(k) for k in trained], "rounds": base_rounds,
           "duplicate_base_copies_ignored": [name(k) for k in base_keys if k != base_key], "boot": a.boot, "seed": a.seed}
    per = {}
    for k in labels:
        rr = [r for r in rows if (r["dir"], r["variant"]) == k]; v = [r for r in rr if r["valid"]]
        per[name(k)] = {"candidates": len(rr), "valid_share": len(v) / len(rr), "mean_gain_invalid0": float(np.mean([r["gain"] for r in rr])),
                        "mean_gain_valid": float(np.mean([r["gain"] for r in v])) if v else None,
                        "positive_share_of_valid": float(np.mean([r["gain"] > 0 for r in v])) if v else None,
                        "gate_pass_share": float(np.mean([r["passed"] for r in rr])),
                        "rounds": sorted({r["round"] for r in rr})}
    out["per_variant"] = per
    for vo in (False, True):
        D = np.array([[cell(k, rd, vo) - cell(base_key, rd, vo) for rd in base_rounds] for k in trained])
        pooled = np.nanmean(D, 0); ok = ~np.isnan(pooled); pooled = pooled[ok]
        bs = [pooled[rng.integers(0, len(pooled), len(pooled))].mean() for _ in range(a.boot)]
        out["valid_only" if vo else "invalid_as_0"] = {
            "pooled_mean_diff": float(pooled.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "rounds_used": int(ok.sum()), "per_round_pooled_diff": [float(x) for x in pooled],
            "per_variant_mean_diff": {name(k): float(np.nanmean(D[i])) for i, k in enumerate(trained)},
            "variants_above_base": int(sum(np.nanmean(D[i]) > 0 for i in range(len(trained))))}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "probe_pooled.json"), "w", encoding="utf-8"), indent=1)
    print("=== PROBE POOLED BEGIN ===")
    print(f"base '{out['base']}', {len(trained)} trained variants, rounds {base_rounds}")
    for n, p in per.items():
        mv = p["mean_gain_valid"]; ps = p["positive_share_of_valid"]
        print(f"  {n:8s} n={p['candidates']:3d} valid {p['valid_share']:.2f} | mean gain (invalid=0) {p['mean_gain_invalid0']:+.5f} | "
              f"valid-only {mv:+.5f} | positive share {ps:.3f} | gate pass {p['gate_pass_share']:.3f} | rounds {len(p['rounds'])}")
    for key in ("invalid_as_0", "valid_only"):
        r = out[key]
        print(f"{key:13s} pooled trained - base: {r['pooled_mean_diff']:+.5f} [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}] over {r['rounds_used']} rounds; "
              f"{r['variants_above_base']} of {len(trained)} variants above base")
    print("=== PROBE POOLED END ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="runs/probe"); ap.add_argument("--out", default="analysis/probe")
    ap.add_argument("--base", default="base"); ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261116)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
