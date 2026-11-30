#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXPLORATORY (no GPU): accuracy of execution-consistency voting and pass@k as a function of the number of samples k,
from samples the final test already drew (2026-11-15, after unblinding; no registered decision depends on it).

  python vote_curve.py --out analysis/vote_curve [--root runs --final runs/final --reps 20]

Per unit with n samples per T question: for k in 1, 2, 4, 8, 16, 32 (and 64 for S0 = S0 + retest pooled, 138 = the
equal-total-compute TTS unit), draw --reps random subsets of k sample indices (the same subsets for every question;
samples are exchangeable), vote over status-ok samples by identical result hash, ties to the earliest sample index
(as secondary_analyze.vote_correct), and average. k = n uses the single full set. pass@k = any of the k correct.
Conditions by run-ID prefix; per condition: mean over runs and 95% t interval."""
import argparse
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import primary_analyze as PA  # noqa: E402
import secondary_analyze as SA  # noqa: E402

KS = [1, 2, 4, 8, 16, 32]


def unit_matrices(F, key, n):
    """Load one final-test unit straight into compact arrays without caching its rows (memory-safe); key is the
    Final index key (kind, run, set, mode, n, seed_base) or a uid string."""
    uid = key if isinstance(key, str) else F.idx[key]
    with gzip.open(os.path.join(F.dir, "units", f"{uid}.jsonl.gz"), "rt", encoding="utf-8") as f:
        rows = json.loads(f.readline())["rows"]
    out = matrices(rows, n)
    del rows
    return out


def matrices(rows, n):
    qids = sorted({r["qid"] for r in rows}); qi = {q: i for i, q in enumerate(qids)}
    Hs = np.full((len(qids), n), -1, dtype=np.int64); C = np.zeros((len(qids), n), dtype=np.int8); codes = {}
    for r in rows:
        i, k = qi[r["qid"]], int(r["k"])
        if k >= n:
            continue
        C[i, k] = int(r["c"])
        if str(r.get("st")) == "ok" and r.get("h") is not None:
            Hs[i, k] = codes.setdefault(r["h"], len(codes))
    return Hs, C


def vote_acc(Hs, C, S):
    S = np.sort(np.asarray(S)); H = Hs[:, S]; Cs = C[:, S]
    cnt = (H[:, :, None] == H[:, None, :]).sum(2)  # matches of each position's hash within the subset
    cnt = np.where(H >= 0, cnt, -1)
    win = cnt.argmax(1)  # first maximum = earliest sample index among the tied
    ok = cnt.max(1) >= 1
    return float(np.mean(np.where(ok, Cs[np.arange(len(Cs)), win], 0)))


def curve(Hs, C, ks, rng, reps):
    n = Hs.shape[1]; out = {}
    for k in ks:
        if k > n:
            continue
        subsets = [np.arange(n)] if k == n else [rng.choice(n, k, replace=False) for _ in range(reps)]
        out[k] = {"vote": float(np.mean([vote_acc(Hs, C, S) for S in subsets])),
                  "pass_at_k": float(np.mean([C[:, S].max(1).mean() for S in subsets]))}
    return out


def pooled_curve(F, rng):
    """S0 + independent retest as one 64-sample set; hashes must share one code table, so both units are read
    together here (two units only)."""
    rows = []
    for key, shift in ((("S0", None, "T", "sample", 32, 0), 0), (("retest", None, "T", "sample", 32, 1_000_000), 32)):
        with gzip.open(os.path.join(F.dir, "units", f"{F.idx[key]}.jsonl.gz"), "rt", encoding="utf-8") as f:
            rows += [{"qid": r["qid"], "k": int(r["k"]) + shift, "c": r["c"], "h": r.get("h"), "st": r.get("st")}
                     for r in json.loads(f.readline())["rows"]]
    Hp, Cp = matrices(rows, 64); del rows
    return curve(Hp, Cp, [64], rng, 1)[64]


def run(a):
    rng = np.random.default_rng(a.seed); F = PA.Final(a.final); P = SA.Plan(F); b = os.path.basename
    out = {"exploratory": True, "reps": a.reps, "seed": a.seed}
    # S0: 32 samples, pooled with the retest for 64, and the equal-compute unit
    H0, C0 = unit_matrices(F, ("S0", None, "T", "sample", 32, 0), 32); out["S0"] = curve(H0, C0, KS, rng, a.reps)
    out["S0"][64] = pooled_curve(F, rng)
    if P.tts:
        n = P.tts["n"]; Ht, Ct = unit_matrices(F, P.tts["uid"], n); out["S0"][n] = curve(Ht, Ct, [n], rng, 1)[n]; del Ht, Ct
    if ("R14", None, "T", "sample", 32, 0) in F.idx:
        Hr, Cr = unit_matrices(F, ("R14", None, "T", "sample", 32, 0), 32); out["R14"] = curve(Hr, Cr, KS, rng, a.reps)
    conds = {}
    for c in SA.COND_ORDER:
        rs = PA.runs_of(a.root, c) if c in PA.PREFIX else SA._runs(a.root, SA.PREFIX[c])
        per = []
        for rd in rs.values():
            key = ("final", b(rd), "T", "sample", 32, 0)
            if key not in F.idx:
                continue
            Hs, C = unit_matrices(F, key, 32)
            per.append(curve(Hs, C, KS, rng, a.reps))
        if per:
            conds[c] = {k: {m: {"mean": float(np.mean([p[k][m] for p in per])),
                                "ci95": PA.t_ci([p[k][m] for p in per], 0.95) if len(per) > 1 else None}
                            for m in ("vote", "pass_at_k")} for k in KS}
            conds[c]["n_runs"] = len(per)
    out["conditions"] = conds
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "vote_curve.json"), "w", encoding="utf-8"), indent=1, default=SA._js)
    print("=== VOTE CURVE BEGIN ===")
    print("vote accuracy by k (pass@k in brackets)")
    print("S0      " + "  ".join(f"k={k}: {v['vote']:.4f} [{v['pass_at_k']:.4f}]" for k, v in out["S0"].items()))
    if "R14" in out:
        print("R14     " + "  ".join(f"k={k}: {v['vote']:.4f} [{v['pass_at_k']:.4f}]" for k, v in out["R14"].items()))
    for c, v in conds.items():
        print(f"{c:9s}(n={v['n_runs']}) " + "  ".join(f"k={k}: {v[k]['vote']['mean']:.4f} [{v[k]['pass_at_k']['mean']:.4f}]" for k in KS))
    print("=== VOTE CURVE END ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs"); ap.add_argument("--final", default="runs/final")
    ap.add_argument("--out", default="analysis/vote_curve"); ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261116)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
