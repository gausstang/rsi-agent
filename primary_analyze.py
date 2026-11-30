#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Confirmatory analysis of the 8 primary tests (HP1-HP7, HP6 = two tests) with Holm correction.
Implements Addendum Registration (IV) of the preregistration (2026-11-11) item by item; operational choices that the
registration leaves open are listed in IMPLEMENTATION_NOTES below and are registered together with this file's SHA-256.

  python primary_analyze.py --root runs --final runs/final --tier1 runs/tier1 --ustep runs/ustep \
      --archive archive/hp7_predictions_2026-11-05.json --splits /root/autodl-tmp/splits --bird /root/autodl-tmp/bird \
      --out analysis/primary [--boot 10000]

Conditions are identified ONLY by run-directory prefix (F_M_s, F_ME_s, F_Fclosed_s, F_MnoP_s, F_MnoE_s, F_Mh_s,
F_Mjudge_s, F_Mm50_s); the run_manifest condition field is never used (M-m50 is recorded there as "M").
Outputs: <out>/primary_results.json (every estimate, interval, p-value and decision) and a printed summary."""
import argparse
import csv
import glob
import gzip
import hashlib
import json
import os
import re
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IMPLEMENTATION_NOTES = [
    "p-values: p = min(1, 2 * one-sided bootstrap tail beyond the null boundary); composite hypotheses take the maximum "
    "component p; Holm step-down at 0.05 over the 8 tests; adjusted p reported. Percentile intervals use numpy.percentile.",
    "Opposite direction: a component's 95% interval lies entirely on the side opposite to the prediction; a composite "
    "hypothesis is flagged opposite if any component is; reported only when the hypothesis is not supported.",
    "HP1/HP5 solved feedback questions: union over all executor SFT jobs of the run (adapters/executor/block<N>_job/"
    "data.jsonl, every boundary whether or not the checkpoint was later accepted), matched to L_fb by the user-message "
    "'Evidence: ...\\nQuestion: ...' block; few-shot examples (followed by a sql code block) are excluded; an ambiguous "
    "text match keeps all matching L_fb items; unmatched blocks are counted and reported.",
    "Relevance keywords: SELECT, DISTINCT, JOIN, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, UNION, INTERSECT, EXCEPT, "
    "SUBQUERY (two or more SELECT), CASE, CAST, IIF, LIKE, BETWEEN, IN, and each function in FUNCS as its own element; "
    "string literals are removed first. Identifiers: quoted or bare tokens (dotted names split) that, lowercased, equal a "
    "table or column name of the question's own database (read from the BIRD sqlite file). Jaccard of two empty sets = 0. "
    "A run without solved feedback questions gets relevance 0 for every pair.",
    "Low-relevance subset: (question, run) pairs with relevance strictly below the median over all zero-bin pairs of the "
    "8 M-E runs; the same threshold is used for HP5 categories A and B.",
    "Logistic slope: maximum likelihood by Newton iterations with a 1e-6 ridge on the slope as a numerical safeguard "
    "against separation; a bootstrap resample whose outcome or relevance has no variance gets slope 0 (counted).",
    "HP3 intervals are quantiles of the 1,000 per-repetition paired differences in replay.csv (as registered), not a "
    "bootstrap of their mean; HP3 component 2 p = 2 * max(P(d <= -0.0005), P(d >= 0.0005)).",
    "HP4: each effect two-sided p = 2 * min(P(boot <= 0), P(boot >= 0)); omnibus p = min(1, 3 * min p); TOST per effect "
    "with the 90% percentile interval inside +-0.01; power to detect a 1-point effect (two-sided 0.05) = "
    "Phi(0.01/SE - 1.96) + Phi(-0.01/SE - 1.96) with SE the bootstrap standard deviation. Seeds missing any cell are dropped.",
    "HP6: A* recomputed with the definitions of frozen tier2_ustep.py analyze (empirical-Bayes prior fitted on the main "
    "U-step proposals only, invalid proposal = gain 0, per-state means of the 8B proposer, oracle minus none); its "
    "bootstrap draws are independent of the frozen script's printout, so interval endpoints may differ in the last digit.",
    "Addendum VI option A2: HP2, the HP4 effects and HP5's M minus M-E component use Student-t inference over seeds "
    "(df = seeds - 1): one-sided p = min(1, 2 * P(t >= observed)), 95% t intervals, HP4 two-sided p per effect with "
    "omnibus 3 * min p, TOST with the 90% t interval inside +-0.01, power from SE = sd/sqrt(n). Reason: in simulation the "
    "percentile bootstrap over 8-10 seeds rejected a true null at about 2.3 times the nominal one-sided rate and the HP4 "
    "omnibus at about 3 times 0.05. The registered bootstrap versions are reported as a sensitivity analysis.",
    "Sensitivity analyses (each substituted into the same 8-test Holm family and reported beside the primary decisions): "
    "(i) bootstrap for the seed-level tests; (ii) option C, HP1 and HP5 A/B with runs and zero-bin questions resampled "
    "independently (two-way bootstrap), which adds question-level uncertainty, including the retest's; (iii) option B, "
    "HP1 and HP5 A/B with solved feedback questions taken only from SFT jobs of blocks whose executor checkpoint replaced "
    "the executor (checkpoints.csv), median recomputed on that grid; (iv) HP7 with hard labels and with G_hat.",
    "HP7: predictors are constant within condition (F_M_s -> exec_m200, F_Mm50_s -> exec_m50, F_Mjudge_s -> judge); "
    "leave-one-run-out OLS with intercept; stratified bootstrap resamples runs within each condition; a resample in which "
    "a training fold has no predictor variance predicts with the training mean. Sensitivity: hard-label predictors and "
    "the direct estimator G_hat = mean(accept_prob * true_gain) from tier1/verifier_cmp.csv.",
]

PREFIX = {"M": "F_M_s", "M-noP": "F_MnoP_s", "M-noE": "F_MnoE_s", "M-h": "F_Mh_s", "M-E": "F_ME_s",
          "F-closed": "F_Fclosed_s", "M-judge": "F_Mjudge_s", "M-m50": "F_Mm50_s"}
HP7_VERIFIER = {"M": "exec_m200", "M-m50": "exec_m50", "M-judge": "judge"}
FUNCS = ["COUNT", "SUM", "AVG", "MIN", "MAX", "SUBSTR", "SUBSTRING", "INSTR", "LENGTH", "UPPER", "LOWER", "REPLACE",
         "TRIM", "ROUND", "ABS", "STRFTIME", "DATE", "DATETIME", "JULIANDAY", "TIME"]
CLAUSES = [("DISTINCT", r"\bDISTINCT\b"), ("JOIN", r"\bJOIN\b"), ("WHERE", r"\bWHERE\b"), ("GROUP BY", r"\bGROUP\s+BY\b"),
           ("HAVING", r"\bHAVING\b"), ("ORDER BY", r"\bORDER\s+BY\b"), ("LIMIT", r"\bLIMIT\b"), ("UNION", r"\bUNION\b"),
           ("INTERSECT", r"\bINTERSECT\b"), ("EXCEPT", r"\bEXCEPT\b"), ("CASE", r"\bCASE\b"), ("CAST", r"\bCAST\s*\("),
           ("IIF", r"\bIIF\s*\("), ("LIKE", r"\bLIKE\b"), ("BETWEEN", r"\bBETWEEN\b"), ("IN", r"\bIN\s*\(")]
ALPHA, NS_BOUND, HP3_BOUND, HP4_BOUND = 0.05, 0.02, 0.0005, 0.01


# ----------------------------------------------------------------------------------------------- generic statistics
def pct(x, q):
    return float(np.percentile(np.asarray(x, float), q))


def p_greater(boot, null=0.0):
    """H1: parameter > null. p = 2 * P(boot <= null)."""
    return float(min(1.0, 2.0 * np.mean(np.asarray(boot) <= null)))


def p_less(boot, null):
    """H1: parameter < null. p = 2 * P(boot >= null)."""
    return float(min(1.0, 2.0 * np.mean(np.asarray(boot) >= null)))


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


def t_greater(d, null=0.0):
    """Small-sample companion (Student t, df n-1): p = min(1, 2 * one-sided P), H1 mean > null."""
    from scipy.stats import t as tdist
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if d.mean() > null else 1.0
    return float(min(1.0, 2 * tdist.sf((d.mean() - null) / se, n - 1)))


def t_two_sided(d):
    from scipy.stats import t as tdist
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return (0.0 if d.mean() != 0 else 1.0), (d.mean(), d.mean())
    h = tdist.ppf(0.95, n - 1) * se
    return float(2 * tdist.sf(abs(d.mean()) / se, n - 1)), (float(d.mean() - h), float(d.mean() + h))


def t_ci(d, level):
    from scipy.stats import t as tdist
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) / np.sqrt(n); h = tdist.ppf(0.5 + level / 2, n - 1) * se
    return [float(d.mean() - h), float(d.mean() + h)]


def norm_cdf(x):
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def logistic_slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(y) == 0 or y.min() == y.max() or x.min() == x.max():
        return 0.0, True
    X = np.column_stack([np.ones_like(x), x]); w = np.zeros(2); ridge = np.array([0.0, 1e-6])
    for _ in range(60):
        eta = np.clip(X @ w, -35, 35); mu = 1.0 / (1.0 + np.exp(-eta)); W = mu * (1 - mu)
        g = X.T @ (y - mu) - ridge * w; H = (X * W[:, None]).T @ X + np.diag(ridge)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w = w + step
        if np.abs(step).max() < 1e-9:
            break
    return float(w[1]), False


# ----------------------------------------------------------------------------------------------- data access
def jl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def runs_of(root, cond):
    out = {}
    for d in sorted(glob.glob(os.path.join(root, PREFIX[cond] + "*"))):
        m = re.fullmatch(re.escape(PREFIX[cond]) + r"(\d+)", os.path.basename(d.rstrip("/")))
        if m:
            out[int(m.group(1))] = d
    return out


class Final:
    """Index of final-test units by (kind, run basename, set, mode, n)."""

    def __init__(self, final_dir):
        self.dir = final_dir
        P = json.load(open(os.path.join(final_dir, "plan.json"), encoding="utf-8"))
        self.T = P.get("sizes", {}).get("T")
        self.idx = {}
        for u in P["units"].values():
            for use in u["uses"]:
                run = os.path.basename(use["run"].rstrip("/")) if use.get("run") else None
                self.idx[(use["kind"], run, u["set"], u["mode"], u["n"], u.get("seed_base", 0))] = u["uid"]
        self.cache = {}

    def rows(self, kind, run=None, s="T", mode="greedy", n=1, seed_base=0):
        key = (kind, run, s, mode, n, seed_base)
        if key not in self.idx:
            raise KeyError(f"final-test unit missing: {key}")
        uid = self.idx[key]
        if uid not in self.cache:
            rec = json.loads(gzip.open(os.path.join(self.dir, "units", f"{uid}.jsonl.gz"), "rt", encoding="utf-8").readline())
            self.cache[uid] = rec["rows"]
        return self.cache[uid]

    def pass1(self, kind, run=None):
        r = self.rows(kind, run)
        return float(np.mean([x["c"] for x in r]))

    def any_correct(self, kind, run=None, seed_base=0):
        out = {}
        for x in self.rows(kind, run, mode="sample", n=32, seed_base=seed_base):
            out[x["qid"]] = out.get(x["qid"], 0) | int(x["c"])
        return out


# ----------------------------------------------------------------------------------------------- HP1/HP5 relevance
_SCHEMA = {}


def schema_names(bird, qid, db_id):
    part = "train" if qid.startswith("train_") else "dev"
    key = (part, db_id)
    if key not in _SCHEMA:
        path = os.path.join(bird, part, f"{part}_databases", db_id, f"{db_id}.sqlite")
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True); names = set()
        for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            names.add(t.lower())
            for row in con.execute(f'PRAGMA table_info("{t}")'):
                names.add(str(row[1]).lower())
        con.close(); _SCHEMA[key] = names
    return _SCHEMA[key]


def strip_literals(sql):
    return re.sub(r"'(?:[^']|'')*'", "''", sql or "")


def keywords(sql):
    s = strip_literals(sql).upper(); k = {"SELECT"} if re.search(r"\bSELECT\b", s) else set()
    for name, pat in CLAUSES:
        if re.search(pat, s):
            k.add(name)
    if len(re.findall(r"\bSELECT\b", s)) >= 2:
        k.add("SUBQUERY")
    for f in FUNCS:
        if re.search(r"\b" + f + r"\s*\(", s):
            k.add(f)
    return k


def identifiers(sql, names):
    s = strip_literals(sql); toks = set()
    for q in re.findall(r"`([^`]+)`|\"([^\"]+)\"|\[([^\]]+)\]", s):
        toks.add(next(t for t in q if t).lower())
    s2 = re.sub(r"`[^`]+`|\"[^\"]+\"|\[[^\]]+\]", " ", s)
    for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s2):
        toks.add(t.lower())
    return {t for t in toks if t in names}


def jacc(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


_ITEM_RE = re.compile(r"Evidence: (.*?)\nQuestion: (.*?)(?=<\|im_end\|>|\n```sql|\n|$)", re.S)


def accepted_executor_blocks(run_dir):
    """Blocks whose executor checkpoint replaced the executor (checkpoints.csv: role executor, replaced 1), as in
    final_test.executor_replaced."""
    out, p = set(), os.path.join(run_dir, "checkpoints.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r.get("role") == "executor" and str(r.get("replaced")) == "1":
                out.add(int(r["block"]))
    return out


def solved_feedback(run_dir, fb_index, blocks=None):
    """qids of L_fb items in this run's executor SFT data (user-message blocks only); blocks=None uses every SFT job."""
    files = sorted(glob.glob(os.path.join(run_dir, "adapters", "executor", "block*_job", "data.jsonl")))
    if blocks is not None:
        files = [f for f in files if int(re.search(r"block(\d+)_job", f).group(1)) in blocks]
    found, unmatched = set(), 0
    for f in files:
        for d in jl(f):
            text = d.get("prompt") if isinstance(d.get("prompt"), str) else json.dumps(d.get("prompt"), ensure_ascii=False)
            for m in _ITEM_RE.finditer(text or ""):
                if text[m.end():m.end() + 7] == "\n```sql":
                    continue  # few-shot example inside the system prompt
                ev, qu = m.group(1).strip(), m.group(2).strip()
                hits = fb_index.get((ev, qu))
                if hits:
                    found |= set(hits)
                else:
                    unmatched += 1
    return found, unmatched, len(files)


# ----------------------------------------------------------------------------------------------- the analysis
def run(a):
    rng = np.random.default_rng(a.seed); B = a.boot
    F = Final(a.final)
    out = {"notes": IMPLEMENTATION_NOTES, "boot": B, "seed": a.seed, "script_sha256":
           hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()}
    tests = {}

    # ---------- T items, zero bin, retest, categories
    T = jl(os.path.join(a.splits, "hidden", "T.jsonl"))
    sqlT = {it["qid"]: it["SQL"] for it in T}
    s0 = F.any_correct("S0"); retest = F.any_correct("retest", seed_base=1_000_000); r14 = F.any_correct("R14")
    Z = [it for it in T if s0[it["qid"]] == 0]
    catA = {it["qid"] for it in Z if r14[it["qid"]] == 1}; catB = {it["qid"] for it in Z if r14[it["qid"]] == 0}
    out["zero_bin"] = {"n_T": len(T), "n_zero": len(Z), "n_A": len(catA), "n_B": len(catB)}

    # ---------- relevance for M-E pairs: a grid of runs x zero-bin questions
    L_fb = jl(os.path.join(a.splits, "visible", "L_fb.jsonl"))
    fb_index = {}
    for it in L_fb:
        fb_index.setdefault(((it.get("evidence") or "(none)").strip(), it["question"].strip()), []).append(it["qid"])
    fb = {it["qid"]: it for it in L_fb}

    def feats(it):
        return keywords(it["SQL"]), identifiers(it["SQL"], schema_names(a.bird, it["qid"], it["db_id"]))
    featZ = {it["qid"]: feats(it) for it in Z}; featF = {}
    ME = runs_of(a.root, "M-E"); seeds_ME = sorted(ME); zq = [it["qid"] for it in Z]
    escM = []
    for s in seeds_ME:
        e = F.any_correct("final", os.path.basename(ME[s])); escM.append([e[q] for q in zq])
    escM = np.array(escM, float).reshape(len(seeds_ME), len(zq)); rt = np.array([retest[q] for q in zq], float)
    inA = np.array([q in catA for q in zq]); inB = np.array([q in catB for q in zq]); allq = np.ones(len(zq), bool)

    def relevance(accepted_only):
        rel = np.zeros((len(seeds_ME), len(zq))); idn = np.zeros(rel.shape, bool); info = {}
        for i, s in enumerate(seeds_ME):
            rd = ME[s]; blocks = accepted_executor_blocks(rd) if accepted_only else None
            solved, unmatched, nfiles = solved_feedback(rd, fb_index, blocks)
            info[os.path.basename(rd)] = {"solved": len(solved), "unmatched_blocks": unmatched, "sft_jobs": nfiles,
                                          **({"accepted_blocks": sorted(blocks)} if accepted_only else {})}
            fbf = []
            for q in sorted(solved):
                if q not in featF:
                    featF[q] = feats(fb[q])
                fbf.append(featF[q])
            for j, q in enumerate(zq):
                kz, iz = featZ[q]; best, best_id = 0.0, 0.0
                for k, ids in fbf:
                    ji = jacc(iz, ids); r = 0.5 * jacc(kz, k) + 0.5 * ji
                    if r > best:
                        best, best_id = r, ji
                rel[i, j] = best; idn[i, j] = best_id > 0
        return rel, idn, info

    def ns_diff(rel, med, r, c, sub):
        R = rel[np.ix_(r, c)]; mask = (R < med) & sub[c][None, :]
        if not mask.any():
            return float("nan")
        return float(escM[np.ix_(r, c)][mask].mean() - np.broadcast_to(rt[c], R.shape)[mask].mean())

    def ns_component(est, bs, n_low):
        bs = np.asarray(bs, float); bs = bs[~np.isnan(bs)]
        if not len(bs) or np.isnan(est):
            return {"n_pairs_low": n_low, "estimate": est, "ci95": [float("nan")] * 2, "bound": NS_BOUND, "p": 1.0,
                    "opposite": False, "empty": True}
        return {"n_pairs_low": n_low, "estimate": est, "ci95": [pct(bs, 2.5), pct(bs, 97.5)], "bound": NS_BOUND,
                "p": p_less(bs, NS_BOUND), "opposite": bool(pct(bs, 2.5) > NS_BOUND), "used_resamples": int(len(bs))}

    def pair_analysis(rel, scheme):
        """HP1 components and HP5 components A/B on one relevance grid. scheme: 'runs' (registered cluster bootstrap over
        runs) or 'two_way' (runs and questions resampled independently)."""
        med = float(np.median(rel)); nS, nQ = rel.shape; R0, C0 = np.arange(nS), np.arange(nQ)
        slope0, _ = logistic_slope(rel.ravel(), escM.ravel())
        est = {k: ns_diff(rel, med, R0, C0, sub) for k, sub in (("all", allq), ("A", inA), ("B", inB))}
        bsl, bns, ndeg = [], {"all": [], "A": [], "B": []}, 0
        for _ in range(B):
            r = rng.integers(0, nS, nS); c = rng.integers(0, nQ, nQ) if scheme == "two_way" else C0
            s_, d_ = logistic_slope(rel[np.ix_(r, c)].ravel(), escM[np.ix_(r, c)].ravel()); ndeg += d_; bsl.append(s_)
            for k, sub in (("all", allq), ("A", inA), ("B", inB)):
                bns[k].append(ns_diff(rel, med, r, c, sub))
        low = rel < med
        slope = {"estimate": slope0, "ci95": [pct(bsl, 2.5), pct(bsl, 97.5)], "p": p_greater(bsl),
                 "degenerate_resamples": int(ndeg), "opposite": bool(pct(bsl, 97.5) < 0)}
        comps = {k: ns_component(est[k], bns[k], int((low & sub[None, :]).sum())) for k, sub in (("all", allq), ("A", inA), ("B", inB))}
        hp1 = {"components": {"slope": slope, "nonsuperiority": comps["all"]}, "p": max(slope["p"], comps["all"]["p"]),
               "opposite": slope["opposite"] or comps["all"]["opposite"]}
        return {"median": med, "bootstrap": scheme, "HP1": hp1, "HP5_A": comps["A"], "HP5_B": comps["B"]}

    rel, idn, info = relevance(False)
    out["sft_matching"] = info
    out["relevance"] = {"median": float(np.median(rel)), "n_pairs": int(rel.size),
                        "quartiles": [pct(rel, 25), pct(rel, 50), pct(rel, 75)],
                        "identifier_component_nonzero_share_at_max": float(idn.mean()) if idn.size else None,
                        "n_below_median": int((rel < np.median(rel)).sum()), "n_runs": len(seeds_ME), "n_zero_bin": len(zq)}
    main_pairs = pair_analysis(rel, "runs")
    sens = {"two_way_bootstrap": pair_analysis(rel, "two_way")}
    rel_acc, idn_acc, info_acc = relevance(True)
    out["sft_matching_accepted_only"] = info_acc
    sens["accepted_boundaries_only"] = pair_analysis(rel_acc, "runs")

    # ---------- HP1
    tests["HP1"] = {**main_pairs["HP1"], "n_runs": len(seeds_ME)}

    # ---------- HP2 (primary: Student t over seeds, Addendum VI option A2; bootstrap as sensitivity)
    M = runs_of(a.root, "M"); FC = runs_of(a.root, "F-closed")
    s2 = [s for s in range(1, 9) if s in M and s in FC]
    d2 = np.array([F.pass1("final", os.path.basename(M[s])) - F.pass1("final", os.path.basename(FC[s])) for s in s2])
    bs2 = [d2[rng.integers(0, len(d2), len(d2))].mean() for _ in range(B)]
    ci2 = t_ci(d2, 0.95)
    tests["HP2"] = {"estimate": float(d2.mean()), "ci95": ci2, "p": t_greater(d2), "opposite": bool(ci2[1] < 0),
                    "seeds": s2, "per_seed": d2.round(5).tolist(),
                    "bootstrap": {"ci95": [pct(bs2, 2.5), pct(bs2, 97.5)], "p": p_greater(bs2)}}

    # ---------- HP3
    R = list(csv.DictReader(open(os.path.join(a.tier1, "replay.csv"), encoding="utf-8")))

    def sel(noise, reuse, m=None):
        rows = [r for r in R if r["noise"] == noise and r["reuse"] == reuse and (m is None or int(r["m"]) == m)]
        return {int(r["rep"]): float(r["selection_loss_mean"]) for r in rows}
    bias_all, dead_all, bias_800 = sel("bias", "all"), sel("dead", "all"), sel("bias", "fresh", 800)
    reps1 = sorted(set(bias_all) & set(dead_all)); reps2 = sorted(set(bias_all) & set(bias_800))
    d31 = np.array([bias_all[r] - dead_all[r] for r in reps1]); d32 = np.array([bias_all[r] - bias_800[r] for r in reps2])
    p31 = float(min(1.0, 2 * np.mean(d31 <= 0)))
    p32 = float(min(1.0, 2 * max(np.mean(d32 <= -HP3_BOUND), np.mean(d32 >= HP3_BOUND))))
    lo32, hi32 = pct(d32, 2.5), pct(d32, 97.5)
    tests["HP3"] = {"components": {
        "bias_minus_dead_full": {"mean": float(d31.mean()), "q025": pct(d31, 2.5), "q975": pct(d31, 97.5), "p": p31,
                                 "opposite": pct(d31, 97.5) < 0, "n_reps": len(reps1)},
        "bias_full_minus_m800": {"mean": float(d32.mean()), "ci95": [lo32, hi32], "bound": HP3_BOUND, "p": p32,
                                 "opposite": lo32 > HP3_BOUND or hi32 < -HP3_BOUND, "n_reps": len(reps2)}}}
    tests["HP3"].update(p=max(p31, p32), opposite=tests["HP3"]["components"]["bias_minus_dead_full"]["opposite"]
                        or tests["HP3"]["components"]["bias_full_minus_m800"]["opposite"])

    # ---------- HP4
    cells = {c: runs_of(a.root, c) for c in ("M", "M-noP", "M-noE", "M-h")}
    s4 = [s for s in range(1, 11) if all(s in cells[c] for c in cells)]
    v = {c: np.array([F.pass1("final", os.path.basename(cells[c][s])) for s in s4]) for c in cells}
    eff = {"proposer": ((v["M"] + v["M-noE"]) - (v["M-noP"] + v["M-h"])) / 2,
           "executor": ((v["M"] + v["M-noP"]) - (v["M-noE"] + v["M-h"])) / 2,
           "interaction": (v["M"] - v["M-noP"]) - (v["M-noE"] - v["M-h"])}
    idx = [rng.integers(0, len(s4), len(s4)) for _ in range(B)]
    comp4 = {}
    for k, e in eff.items():
        bs = np.array([e[i].mean() for i in idx]); bse = float(bs.std(ddof=1)); se = float(e.std(ddof=1) / np.sqrt(len(e)))
        pt, ci90 = t_two_sided(e); ci95 = t_ci(e, 0.95)
        pw = lambda x: (norm_cdf(HP4_BOUND / x - 1.96) + norm_cdf(-HP4_BOUND / x - 1.96)) if x > 0 else float("nan")
        lo90b, hi90b = pct(bs, 5), pct(bs, 95)
        comp4[k] = {"estimate": float(e.mean()), "ci95": ci95, "p_two_sided": pt, "tost_ci90": list(ci90),
                    "tost_equivalent": bool(ci90[0] > -HP4_BOUND and ci90[1] < HP4_BOUND), "se": se, "power_1pt": pw(se),
                    "bootstrap": {"ci95": [pct(bs, 2.5), pct(bs, 97.5)],
                                  "p_two_sided": float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))),
                                  "tost_ci90": [lo90b, hi90b], "tost_equivalent": bool(lo90b > -HP4_BOUND and hi90b < HP4_BOUND),
                                  "se": bse, "power_1pt": pw(bse)}}
    tests["HP4"] = {"components": comp4, "p": float(min(1.0, 3 * min(c["p_two_sided"] for c in comp4.values()))),
                    "opposite": False, "seeds": s4, "cell_means": {c: float(v[c].mean()) for c in v},
                    "bootstrap": {"p": float(min(1.0, 3 * min(c["bootstrap"]["p_two_sided"] for c in comp4.values())))}}

    # ---------- HP5
    s5 = [s for s in range(1, 9) if s in M and s in ME]

    def escA(rd):
        e = F.any_correct("final", os.path.basename(rd)); return float(np.mean([e[q] for q in catA])) if catA else float("nan")
    d5 = np.array([escA(M[s]) - escA(ME[s]) for s in s5])
    bs5 = [d5[rng.integers(0, len(d5), len(d5))].mean() for _ in range(B)]
    ci5 = t_ci(d5, 0.95)
    cC = {"estimate": float(d5.mean()), "ci95": ci5, "p": t_greater(d5), "opposite": bool(ci5[1] < 0), "seeds": s5,
          "bootstrap": {"ci95": [pct(bs5, 2.5), pct(bs5, 97.5)], "p": p_greater(bs5)}}

    def hp5(pa):
        cA, cB = pa["HP5_A"], pa["HP5_B"]
        return {"components": {"ME_lowrel_A_nonsup": cA, "ME_lowrel_B_nonsup": cB, "M_minus_ME_A": cC},
                "p": max(cA["p"], cB["p"], cC["p"]), "opposite": cA["opposite"] or cB["opposite"] or cC["opposite"]}
    tests["HP5"] = hp5(main_pairs)

    # ---------- HP6
    from tier1_analyze import eb_soft
    from tier2_ustep import unit
    S = {s["state_id"]: s for s in jl(os.path.join(a.ustep, "states.jsonl"))}
    ev = {d["unit"]: np.array([c == "1" for c in d["O"]], dtype=np.int8) for d in jl(os.path.join(a.ustep, "o_eval.jsonl"))}
    rows = []
    for f in sorted(os.listdir(a.ustep)):
        if f.startswith("proposals_"):
            for p in jl(os.path.join(a.ustep, f)):
                s = S[p["state_id"]]; base = ev[unit(s["parent"], s["executor"])]
                if p["valid"]:
                    d = ev[unit(p["harness"], s["executor"])].astype(np.int16) - base
                    tg, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
                else:
                    tg, se = 0.0, 0.0
                rows.append({"state_id": p["state_id"], "proposer": p["proposer"], "level": p["level"], "true_gain": tg, "true_se": se})
    eb = eb_soft(np.array([r["true_gain"] for r in rows]), np.array([r["true_se"] for r in rows]), a.delta0)
    for r, pi in zip(rows, eb["p_imp"]):
        r["p_improve"] = float(pi)
    states = sorted(S)
    for key, name in (("p_improve", "HP6a"), ("true_gain", "HP6b")):
        def ps(lv):
            return {st: np.mean([r[key] for r in rows if r["proposer"] == "8B" and r["level"] == lv and r["state_id"] == st])
                    for st in states if any(r["proposer"] == "8B" and r["level"] == lv and r["state_id"] == st for r in rows)}
        po, pn = ps("oracle"), ps("none")
        d6 = np.array([po[st] - pn[st] for st in states if st in po and st in pn])
        bs6 = [d6[rng.integers(0, len(d6), len(d6))].mean() for _ in range(a.boot_states)]
        tests[name] = {"metric": key, "estimate": float(d6.mean()), "ci95": [pct(bs6, 2.5), pct(bs6, 97.5)],
                       "p": p_greater(bs6), "opposite": pct(bs6, 97.5) < 0, "n_states": int(len(d6))}

    # ---------- HP7
    arch = json.load(open(a.archive, encoding="utf-8"))
    s0p1 = F.pass1("S0")
    hp7runs = []
    for cond in ("M", "M-judge", "M-m50"):
        for s, rd in sorted(runs_of(a.root, cond).items()):
            if cond == "M" or s <= 5:
                hp7runs.append({"cond": cond, "run": os.path.basename(rd), "gain": F.pass1("final", os.path.basename(rd)) - s0p1})
    ghat = {}
    vc = os.path.join(a.tier1, "verifier_cmp.csv")
    if os.path.exists(vc):
        acc = {}
        for r in csv.DictReader(open(vc, encoding="utf-8")):
            acc.setdefault(r["verifier"], []).append(float(r["accept_prob"]) * float(r["true_gain"]))
        ghat = {k: float(np.mean(v)) for k, v in acc.items()}

    def loo_mse(rs, xkey):
        y = np.array([r["gain"] for r in rs]); x = np.array([r[xkey] for r in rs]); err = []
        for i in range(len(rs)):
            m = np.ones(len(rs), bool); m[i] = False
            if np.ptp(x[m]) == 0:
                pred = y[m].mean()
            else:
                b1, b0 = np.polyfit(x[m], y[m], 1); pred = b0 + b1 * x[i]
            err.append((y[i] - pred) ** 2)
        return float(np.mean(err))

    def hp7(version):
        src = arch["hp7_soft"] if version in ("soft", "ghat") else arch["hp7_hard"]
        rs = []
        for r in hp7runs:
            vv = HP7_VERIFIER[r["cond"]]
            g1 = ghat.get(vv, float("nan")) if version == "ghat" else src[vv]["G1"]
            rs.append({**r, "G1": float(g1) if g1 is not None else float("nan"), "ab": float(src[vv]["alpha_plus_beta"])
                       if src[vv]["alpha_plus_beta"] is not None else float("nan")})
        if any(np.isnan(r["G1"]) or np.isnan(r["ab"]) for r in rs):
            return {"computable": False}
        est = loo_mse(rs, "ab") - loo_mse(rs, "G1")
        strata = {c: [r for r in rs if r["cond"] == c] for c in HP7_VERIFIER}
        bs = []
        for _ in range(B):
            br = [st[i] for st in strata.values() for i in rng.integers(0, len(st), len(st))]
            bs.append(loo_mse(br, "ab") - loo_mse(br, "G1"))
        from scipy.stats import kendalltau
        y = [r["gain"] for r in rs]
        return {"computable": True, "mse_diff": est, "ci95": [pct(bs, 2.5), pct(bs, 97.5)], "p": p_greater(bs),
                "opposite": pct(bs, 97.5) < 0, "kendall_tau_G1": float(kendalltau([r["G1"] for r in rs], y).statistic),
                "kendall_tau_alpha_beta": float(kendalltau([r["ab"] for r in rs], y).statistic), "n_runs": len(rs),
                "predictors": {c: {"G1": strata[c][0]["G1"], "alpha_plus_beta": strata[c][0]["ab"]} for c in strata if strata[c]}}
    h7 = hp7("soft")
    tests["HP7"] = {**h7, "p": h7.get("p", 1.0), "opposite": h7.get("opposite", False)}
    out["HP7_sensitivity"] = {"hard_labels": hp7("hard"), "G_hat": hp7("ghat") if ghat else {"computable": False}}

    # ---------- Holm and decisions (primary), then each sensitivity analysis substituted into the same Holm family
    names = ["HP1", "HP2", "HP3", "HP4", "HP5", "HP6a", "HP6b", "HP7"]

    def decide(pmap, opp):
        adj = holm([pmap[n] for n in names])
        return {n: {"p": float(pmap[n]), "p_holm": float(pa),
                    "decision": "supported" if pa < ALPHA else ("opposite direction" if opp[n] else "not supported")}
                for n, pa in zip(names, adj)}
    base_p = {n: tests[n]["p"] for n in names}; base_o = {n: bool(tests[n].get("opposite")) for n in names}
    for n, d in decide(base_p, base_o).items():
        tests[n].update(p_holm=d["p_holm"], decision=d["decision"])
    tests["HP4"]["negligible_effects"] = [k for k, c in tests["HP4"]["components"].items() if c["tost_equivalent"]]
    sensitivity = {}
    cA5, cB5 = tests["HP5"]["components"]["ME_lowrel_A_nonsup"], tests["HP5"]["components"]["ME_lowrel_B_nonsup"]
    pb = dict(base_p, HP2=tests["HP2"]["bootstrap"]["p"], HP4=tests["HP4"]["bootstrap"]["p"],
              HP5=max(cA5["p"], cB5["p"], cC["bootstrap"]["p"]))
    sensitivity["bootstrap_for_seed_level_tests"] = {"note": "percentile bootstrap for HP2, HP4, HP5 (M - M-E) as in Addendum IV",
                                                     "results": decide(pb, base_o)}
    for key in ("two_way_bootstrap", "accepted_boundaries_only"):
        pa = sens[key]; h5 = hp5(pa)
        sensitivity[key] = {"median": pa["median"], "HP1": pa["HP1"], "HP5": h5,
                            "results": decide(dict(base_p, HP1=pa["HP1"]["p"], HP5=h5["p"]),
                                              dict(base_o, HP1=pa["HP1"]["opposite"], HP5=h5["opposite"]))}
    for key, h in out["HP7_sensitivity"].items():
        if h.get("computable"):
            sensitivity["HP7_" + key] = {"results": decide(dict(base_p, HP7=h["p"]), dict(base_o, HP7=h["opposite"]))}
    out["tests"] = tests; out["sensitivity"] = sensitivity
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "primary_results.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("=== PRIMARY BEGIN ===")
    print(f"zero bin: {out['zero_bin']}; relevance {out['relevance']}")
    print(f"SFT matching (all boundaries): {out['sft_matching']}")
    for n in names:
        t = tests[n]; est = t.get("estimate", t.get("mse_diff", ""))
        print(f"{n:5s} p={t['p']:.4f} holm={t['p_holm']:.4f} -> {t['decision']}" + (f" | estimate {est:+.5f}" if isinstance(est, float) else ""))
    print(f"HP4 negligible (TOST, t-based): {tests['HP4']['negligible_effects']}")
    for key, v in sensitivity.items():
        print(f"sensitivity {key}: " + "; ".join(f"{n} {d['decision']} (holm {d['p_holm']:.4f})" for n, d in v["results"].items()))
    print("=== PRIMARY END ===")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs"); ap.add_argument("--final", default="runs/final")
    ap.add_argument("--tier1", default="runs/tier1"); ap.add_argument("--ustep", default="runs/ustep")
    ap.add_argument("--archive", default="archive/hp7_predictions_2026-11-05.json")
    ap.add_argument("--splits", default="/root/autodl-tmp/splits"); ap.add_argument("--bird", default="/root/autodl-tmp/bird")
    ap.add_argument("--out", default="analysis/primary"); ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--boot-states", type=int, default=2000); ap.add_argument("--delta0", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=20261114)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
