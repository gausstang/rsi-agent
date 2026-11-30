#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXPLORATORY diagnostics for HP1/HP5 (written after unblinding of the primary tests, 2026-11-15; no decision of
Addendum IV/VI depends on this script). It reuses the frozen primary_analyze.py definitions (imported, not copied) so
that relevance, zero bin, escape and retest are identical to the confirmatory analysis.

  python hp1_diagnostics.py --out analysis/hp1_diag      (same path defaults as primary_analyze.py)

Outputs <out>/hp1_diagnostics.json, <out>/*.csv and, if matplotlib is available, <out>/hp1_diagnostics.png:
  D1  escape and retest rates by subset (all / low / tied-at-median / high relevance x category all / A / B), pooled
      and per run, plus M runs (seeds 1-8) on the same questions for comparison;
  D2  escape and retest by relevance bin (fixed bins), with run-cluster bootstrap 95% intervals for escape - retest;
  D3  saturation: median and quartiles of relevance when each run's solved feedback set is subsampled to k items;
  D4  components: keyword-only and identifier-only relevance (Jaccard at their own maxima), with the low-subset
      escape - retest under each, and the share of pairs whose identifier match is empty;
  D5  escape - retest by BIRD difficulty (if T items carry a difficulty field) within low and high relevance."""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import primary_analyze as PA  # noqa: E402

BINS = [0.0, 0.3, 0.4, 0.45, 0.5, 0.5000001, 0.55, 0.6, 0.7, 1.0000001]
BIN_LABELS = ["[0,.30)", "[.30,.40)", "[.40,.45)", "[.45,.50)", "=.50", "(.50,.55)", "[.55,.60)", "[.60,.70)", "[.70,1]"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run(a):
    rng = np.random.default_rng(a.seed)
    F = PA.Final(a.final)
    T = PA.jl(os.path.join(a.splits, "hidden", "T.jsonl"))
    s0 = F.any_correct("S0"); retest = F.any_correct("retest", seed_base=1_000_000); r14 = F.any_correct("R14")
    Z = [it for it in T if s0[it["qid"]] == 0]; zq = [it["qid"] for it in Z]
    inA = np.array([r14[q] == 1 for q in zq]); inB = ~inA
    diff = np.array([str(it.get("difficulty") or "") for it in Z])
    rt = np.array([retest[q] for q in zq], float)

    L_fb = PA.jl(os.path.join(a.splits, "visible", "L_fb.jsonl")); fb = {it["qid"]: it for it in L_fb}
    fb_index = {}
    for it in L_fb:
        fb_index.setdefault(((it.get("evidence") or "(none)").strip(), it["question"].strip()), []).append(it["qid"])

    def feats(it):
        return PA.keywords(it["SQL"]), PA.identifiers(it["SQL"], PA.schema_names(a.bird, it["qid"], it["db_id"]))
    fZ = [feats(it) for it in Z]; fF = {}
    ME = PA.runs_of(a.root, "M-E"); seeds = sorted(ME); M = PA.runs_of(a.root, "M")
    def esc_vec(rd):
        e = F.any_correct("final", os.path.basename(rd)); return np.array([e[q] for q in zq], float)
    esc = np.array([esc_vec(ME[s]) for s in seeds]).reshape(len(seeds), len(zq))
    escM = {s: esc_vec(M[s]) for s in seeds if s in M}
    solved = {}
    for s in seeds:
        sv, _, _ = PA.solved_feedback(ME[s], fb_index)
        solved[s] = sorted(sv)
        for q in sv:
            if q not in fF:
                fF[q] = feats(fb[q])

    def grid(sets):
        """relevance (registered), keyword-only and identifier-only maxima, and identifier Jaccard at the registered max."""
        R = np.zeros((len(seeds), len(zq))); K = np.zeros_like(R); I = np.zeros_like(R); Iat = np.zeros_like(R)
        for i, s in enumerate(seeds):
            fbf = [fF[q] for q in sets[s]]
            for j, (kz, iz) in enumerate(fZ):
                best = bk = bi = bat = 0.0
                for k, ids in fbf:
                    jk, ji = PA.jacc(kz, k), PA.jacc(iz, ids); r = 0.5 * jk + 0.5 * ji
                    if r > best:
                        best, bat = r, ji
                    bk = max(bk, jk); bi = max(bi, ji)
                R[i, j], K[i, j], I[i, j], Iat[i, j] = best, bk, bi, bat
        return R, K, I, Iat
    R, K, I, Iat = grid(solved)
    med = float(np.median(R)); out = {"exploratory": True, "primary_analyze_sha256": sha(PA.__file__), "seed": a.seed,
                                      "median_relevance": med, "n_runs": len(seeds), "n_zero_bin": len(zq)}
    if a.check_median >= 0 and abs(med - a.check_median) > 1e-12:
        sys.exit(f"median {med} differs from the confirmatory run ({a.check_median}): inputs are not the same")

    def ci_diff(mask_fn, B=a.boot):
        """run-cluster bootstrap of pooled escape - retest over pairs selected by mask_fn(R) (boolean grid)."""
        m0 = mask_fn(R)
        if not m0.any():
            return None
        e0 = float(esc[m0].mean() - np.broadcast_to(rt, R.shape)[m0].mean()); bs = []
        for _ in range(B):
            r = rng.integers(0, len(seeds), len(seeds)); m = mask_fn(R[r])
            if m.any():
                bs.append(esc[r][m].mean() - np.broadcast_to(rt, m.shape)[m].mean())
        return {"n_pairs": int(m0.sum()), "escape": float(esc[m0].mean()), "retest": float(np.broadcast_to(rt, R.shape)[m0].mean()),
                "diff": e0, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}

    # D1 subsets
    rel_sets = {"all": lambda X: np.ones(X.shape, bool), "low (<median)": lambda X: X < med,
                "tied (=median)": lambda X: X == med, "high (>median)": lambda X: X > med}
    cats = {"all": np.ones(len(zq), bool), "A (R14 solves)": inA, "B (R14 fails)": inB}
    D1 = []
    for rn, rf in rel_sets.items():
        for cn, cm in cats.items():
            res = ci_diff(lambda X, rf=rf, cm=cm: rf(X) & cm[None, :])
            if res:
                per_run = [float(esc[i][rf(R[i]) & cm].mean()) if (rf(R[i]) & cm).any() else None for i in range(len(seeds))]
                mrow = [float(escM[s][cm].mean()) for s in seeds if s in escM]
                D1.append({"relevance": rn, "category": cn, **res, "escape_per_ME_run": per_run,
                           "M_escape_same_questions_mean": float(np.mean(mrow)) if mrow else None})
    out["D1_subsets"] = D1
    out["D1_question_level"] = {"retest_rate_zero_bin": float(rt.mean()), "retest_rate_A": float(rt[inA].mean()) if inA.any() else None,
                                "retest_rate_B": float(rt[inB].mean()) if inB.any() else None,
                                "ME_escape_rate_zero_bin": float(esc.mean()),
                                "M_escape_rate_zero_bin": float(np.mean([escM[s].mean() for s in escM])) if escM else None}

    # D2 bins
    D2 = []
    for lo, hi, lab in zip(BINS[:-1], BINS[1:], BIN_LABELS):
        res = ci_diff(lambda X, lo=lo, hi=hi: (X >= lo) & (X < hi))
        if res:
            D2.append({"bin": lab, **res})
    out["D2_bins"] = D2

    # D3 saturation
    D3 = []
    for k in a.k_list:
        meds = []
        for rep in range(a.sat_reps):
            sub = {s: list(rng.choice(solved[s], min(k, len(solved[s])), replace=False)) if solved[s] else [] for s in seeds}
            Rk = grid(sub)[0]; meds.append([float(np.percentile(Rk, q)) for q in (25, 50, 75)] + [float((Rk < med).mean())])
            if k >= max(len(v) for v in solved.values()):
                break
        mm = np.array(meds).mean(0)
        D3.append({"k": k, "q25": mm[0], "median": mm[1], "q75": mm[2], "share_below_full_median": mm[3], "reps": len(meds)})
    out["D3_saturation"] = D3

    # D4 components
    def lowdiff(X):
        mx = float(np.median(X)); m = X < mx
        return {"median": mx, "n_low": int(m.sum()), "low_escape_minus_retest": float(esc[m].mean() - np.broadcast_to(rt, X.shape)[m].mean()) if m.any() else None,
                "spearman_rel_escape": spearman(X.ravel(), esc.ravel())}
    out["D4_components"] = {"registered": lowdiff(R), "keyword_only": lowdiff(K), "identifier_only": lowdiff(I),
                            "share_identifier_zero_at_registered_max": float((Iat == 0).mean()),
                            "share_identifier_only_max_zero": float((I == 0).mean())}

    # D5 difficulty
    D5 = []
    for d in sorted(set(diff)):
        if not d:
            continue
        dm = diff == d
        for rn in ("low (<median)", "high (>median)"):
            res = ci_diff(lambda X, rf=rel_sets[rn], dm=dm: rf(X) & dm[None, :])
            if res:
                D5.append({"difficulty": d, "relevance": rn, **res})
    out["D5_difficulty"] = D5

    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "hp1_diagnostics.json"), "w", encoding="utf-8"), indent=1)
    for name, rows in (("D1_subsets", D1), ("D2_bins", D2), ("D3_saturation", D3), ("D5_difficulty", D5)):
        if rows:
            keys = [k for k in rows[0] if not isinstance(rows[0][k], list)] + ["ci_lo", "ci_hi"]
            with open(os.path.join(a.out, name + ".csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader()
                for r in rows:
                    w.writerow({**r, "ci_lo": (r.get("ci95") or [None, None])[0], "ci_hi": (r.get("ci95") or [None, None])[1]})
    plot(out, a.out)
    report(out)
    return out


def spearman(x, y):
    from scipy.stats import spearmanr
    v = spearmanr(x, y).statistic
    return None if np.isnan(v) else float(v)


def plot(out, d):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: figure skipped"); return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    b = out["D2_bins"]; x = np.arange(len(b))
    ax[0].plot(x, [r["escape"] for r in b], "o-", label="M-E escape (final, any of 32)")
    ax[0].plot(x, [r["retest"] for r in b], "s--", label="S0 retest (any of 32)")
    ax[0].set_xticks(x); ax[0].set_xticklabels([r["bin"] for r in b], rotation=45, ha="right", fontsize=8)
    for i, r in enumerate(b):
        ax[0].annotate(f"n={r['n_pairs']}", (i, r["escape"]), fontsize=6, xytext=(0, 5), textcoords="offset points", ha="center")
    ax[0].set_xlabel("relevance bin"); ax[0].set_ylabel("share of (question, run) pairs"); ax[0].legend(fontsize=8)
    ax[0].set_title("Zero-bin escape vs relevance (exploratory)", fontsize=9)
    s = out["D3_saturation"]
    ax[1].plot([r["k"] for r in s], [r["median"] for r in s], "o-", label="median")
    ax[1].fill_between([r["k"] for r in s], [r["q25"] for r in s], [r["q75"] for r in s], alpha=0.25, label="IQR")
    ax[1].axhline(out["median_relevance"], ls=":", c="k", label="median, all solved")
    ax[1].set_xscale("log"); ax[1].set_xlabel("solved feedback questions per run (subsample k)"); ax[1].set_ylabel("relevance")
    ax[1].legend(fontsize=8); ax[1].set_title("Relevance saturation (exploratory)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(d, "hp1_diagnostics.png"), dpi=200); plt.close(fig)


def report(out):
    print("=== HP1 DIAGNOSTICS (EXPLORATORY) BEGIN ===")
    print(f"median relevance {out['median_relevance']}; {out['n_runs']} M-E runs x {out['n_zero_bin']} zero-bin questions")
    print("question level:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["D1_question_level"].items()})
    print("D1 subsets: relevance | category | n | escape | retest | diff [95% run-cluster] | M escape")
    for r in out["D1_subsets"]:
        mm = r["M_escape_same_questions_mean"]
        print(f"  {r['relevance']:15s} {r['category']:15s} {r['n_pairs']:5d} {r['escape']:.3f} {r['retest']:.3f} "
              f"{r['diff']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]" + (f"  M {mm:.3f}" if mm is not None else ""))
    print("D2 bins: bin | n | escape | retest | diff [95%]")
    for r in out["D2_bins"]:
        print(f"  {r['bin']:10s} {r['n_pairs']:5d} {r['escape']:.3f} {r['retest']:.3f} {r['diff']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]")
    print("D3 saturation: k | q25 | median | q75 | share below full-set median")
    for r in out["D3_saturation"]:
        print(f"  {r['k']:5d} {r['q25']:.3f} {r['median']:.3f} {r['q75']:.3f} {r['share_below_full_median']:.3f}")
    print("D4 components:", json.dumps(out["D4_components"]))
    if out["D5_difficulty"]:
        print("D5 difficulty: difficulty | relevance | n | escape | retest | diff [95%]")
        for r in out["D5_difficulty"]:
            print(f"  {r['difficulty']:12s} {r['relevance']:15s} {r['n_pairs']:5d} {r['escape']:.3f} {r['retest']:.3f} "
                  f"{r['diff']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]")
    print("=== HP1 DIAGNOSTICS END ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs"); ap.add_argument("--final", default="runs/final")
    ap.add_argument("--splits", default="/root/autodl-tmp/splits"); ap.add_argument("--bird", default="/root/autodl-tmp/bird")
    ap.add_argument("--out", default="analysis/hp1_diag"); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--k-list", type=lambda s: [int(x) for x in s.split(",")], default=[5, 10, 25, 50, 100, 200, 400, 600])
    ap.add_argument("--sat-reps", type=int, default=3); ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--check-median", type=float, default=0.5, help="confirmatory median; abort if inputs differ (negative to skip)")
    a = ap.parse_args()
    run(a)


if __name__ == "__main__":
    main()
