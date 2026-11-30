#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Secondary family (HS1, HS3-HS10; HS2 deferred) with Benjamini-Hochberg at FDR 0.10, plus the registered descriptive /
exploratory readouts that need no new data (TTS and R14 references, V trajectories with the Addendum V peak-drawdown
readout, plateau, D'-V shift, pooled proposer probe). Written 2026-11-15 AFTER the primary tests were unblinded and
BEFORE any secondary result was computed; registered as Addendum VII together with this file's SHA-256.

  python secondary_analyze.py --out analysis/secondary [--boot 10000]
      [--root runs --final runs/final --rolling runs/rolling --ustep runs/ustep --ustep-extra runs/ustep_extra
       --probe runs/probe --splits /root/autodl-tmp/splits]

Frozen definitions are IMPORTED, never copied, where a frozen function exists: primary_analyze (Final, runs_of, t helpers),
hs8_analyze (load, predictors, metrics, g1, cls, TV, TG), tier1_analyze.eb_soft, tier2_ustep.unit.
Conditions are identified only by run-ID prefix. Output: <out>/secondary_results.json and a printed summary."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import primary_analyze as PA  # noqa: E402

PREFIX = dict(PA.PREFIX, **{"M-tool0": "F_Mtool0_s"})
COND_ORDER = ["M", "M-noP", "M-noE", "M-h", "M-E", "F-closed", "M-tool0", "M-judge", "M-m50"]
FDR, EQ_BOUND = 0.10, 0.01

NOTES = [
    "BH at FDR 0.10 over one p-value per registered secondary hypothesis: HS1, HS3, HS4, HS5, HS6, HS7, HS8, HS9, HS10 (HS2 "
    "deferred). A hypothesis that needs ALL its components takes the maximum component p; one that is supported if ANY "
    "component is takes min(1, k * min p) (within-hypothesis Bonferroni, as the HP4 omnibus). Component results are reported "
    "but carry no separate claim unless their hypothesis is supported.",
    "p conventions as Addendum IV/VI: directional p = min(1, 2 * one-sided tail beyond the null); two-sided p for two-sided "
    "claims; TOST p = max of the two one-sided t p-values (equivalent to the 90% t interval inside the bound). Seed- or "
    "run-level comparisons use Student t over runs (Addendum VI option A2); bootstrap versions are reported as sensitivity.",
    "HS1: per condition, J_D - J_D' of each run's final configuration (greedy); one-sided t over runs (H1 > 0, overfitting); "
    "HS1 p = min(1, 9 * min p) over the 9 conditions. Reference: the same gap for S0 when an S0-identical unit exists, and "
    "each condition's excess over it (descriptive).",
    "HS3: per run, pass@32 on T (any of 32 correct) minus S0 pass@32, for M (F_M_s) and M-E; TOST with bound +-1 pp. The "
    "bound was NOT registered; the HP4 endpoint bound is adopted after primary unblinding (disclosed: HP1 diagnostics already "
    "showed 37.5% zero-bin escape for M-E). HS3 p = max of the two TOST p (the claim 'neither alters the boundary'). "
    "Two-sided difference tests are reported beside it.",
    "HS4: F_M_s runs only (10). Cells on T greedy: final harness x final executor (final), final harness x base executor "
    "(cross_base_exec), S0 harness x final executor (cross_S0_harness), S0 x base (S0). Interaction = (final - cross_S0_harness)"
    " - (cross_base_exec - S0) = harness effect with the trained executor minus with the base executor; two-sided t; HS4 p = "
    "that p. Force/disable: final vs force and final vs disable, t intervals, with fixed-rule adherence from tool logs "
    "(triggered = at least one value lookup; adopted = a returned value appears inside a string literal of the final SQL). "
    "Mediation wording: 'supports mediation' only if HS4 is supported AND disabling value lookups lowers pass@1 (95% upper "
    "bound < 0); otherwise 'does not support mediation'.",
    "HS5: A*(8B) - A*(4B), A* = per-state mean (oracle - none) as frozen tier2_ustep analyze (EB prior on runs/ustep main "
    "proposals only, invalid = 0), paired by state, bootstrap over states; two-sided per metric; HS5 p = min(1, 2 * min).",
    "HS6: M-h - F-closed T pass@1, seeds 1-8 paired, one-sided t (H1 > 0); bootstrap as sensitivity.",
    "HS7: 8B recognition accuracy against 0.25 (frozen tier2_extra recognition files), bootstrap over states as the frozen "
    "analysis, p = 2 * P(boot <= 0.25); exact binomial as sensitivity. 4B, the cross-tab and the shuffled-log control are "
    "reported, not tested.",
    "HS8: frozen hs8_analyze pipeline (load, predictors, metrics) with its two-stage bootstrap; the BH entry is the ROLLING "
    "estimate pooled over the four cells: p = max(2 P(acc - baseline <= 0), 2 P(tau <= 0)) (valid only if both pass). "
    "Frozen estimate, rolling - frozen, the harness-channel stratum (M-h, M-noE) and the mixed stratum (M, M-noP), and the "
    "pure harness target Delta V_h (Addendum II/III) are reported with intervals, not tested.",
    "HS9: 14B - 8B at the oracle level, per state; EB prior fitted jointly over runs/ustep and runs/ustep_extra proposals "
    "(registered 2026-11-07); one-sided per metric (H1 > 0); HS9 p = min(1, 2 * min).",
    "HS10: rolling samples of blocks 2-3, four cells; q+ (soft, hs8_analyze.g1), beta (hs8_analyze.g1) and G_hat = mean(d * "
    "true gain); contrasts without /2 as registered. Two-stage bootstrap: paired seeds resampled across the four cells, then "
    "candidates resampled within (cell, block) from the selected runs. Two-sided per component; HS10 p = min(1, 9 * min).",
    "Readouts without tests: TTS (N from the plan, execution-consistency vote over status-ok samples, ties to the earliest "
    "sample, no gold), TTS@32 from the S0 samples, R14 and compute-matched R14 against M; V trajectories (Addendum V "
    "peak-drawdown readout, plateau V4 - V3); J_D' - J_V; pooled proposer probe (mean over trained variants of the per-round "
    "difference to the untrained 8B, invalid = 0, bootstrap over rounds; valid-only as sensitivity).",
]


# ----------------------------------------------------------------------------------------------- helpers
def pct(x, q):
    return float(np.percentile(np.asarray(x, float), q))


def bh(pvals, q=FDR):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 1.0
    for rank in range(m, 0, -1):
        j = order[rank - 1]; run = min(run, p[j] * m / rank); adj[j] = run
    return adj


def tost_t(d, bound):
    from scipy.stats import t as tdist
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return (0.0 if abs(d.mean()) < bound else 1.0)
    p_lo = tdist.sf((d.mean() + bound) / se, n - 1); p_hi = tdist.cdf((d.mean() - bound) / se, n - 1)
    return float(max(p_lo, p_hi))


def tsum(d, side="greater"):
    """t summary: estimate, 95% t interval, p (directional: 2 * one-sided toward H1; two: two-sided)."""
    d = np.asarray(d, float)
    out = {"n": int(len(d)), "estimate": float(d.mean()), "ci95": PA.t_ci(d, 0.95) if len(d) > 1 else [float("nan")] * 2}
    out["p"] = PA.t_greater(d) if side == "greater" else PA.t_two_sided(d)[0]
    return out


def bsum(d, rng, B, side="greater"):
    d = np.asarray(d, float); bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    p = PA.p_greater(bs) if side == "greater" else float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))))
    return {"ci95": [pct(bs, 2.5), pct(bs, 97.5)], "p": p}


def jl(path):
    return PA.jl(path)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class Plan:
    """All final-test uses, including the block index t of dVh units (the primary Final index has no t)."""

    def __init__(self, F):
        self.F = F
        P = json.load(open(os.path.join(F.dir, "plan.json"), encoding="utf-8"))
        self.units = P["units"]; self.dvh = {}; self.tts = None
        for u in P["units"].values():
            for use in u["uses"]:
                run = os.path.basename(use["run"].rstrip("/")) if use.get("run") else None
                if use["kind"] == "dVh":
                    self.dvh[(run, int(use["t"]))] = u["uid"]
                if use["kind"] == "TTS_total":
                    self.tts = u

    def rows_uid(self, uid):
        if uid not in self.F.cache:
            rec = json.loads(gzip.open(os.path.join(self.F.dir, "units", f"{uid}.jsonl.gz"), "rt", encoding="utf-8").readline())
            self.F.cache[uid] = rec["rows"]
        return self.F.cache[uid]

    def s0_like(self, s):
        """uid of a greedy unit on set s with the S0 harness and no adapter, if any run shared it."""
        from agent_rsi.harness import Harness
        s0 = json.dumps({k: v for k, v in Harness().to_dict().items() if k != "name"}, sort_keys=True)
        for u in self.units.values():
            if not isinstance(u.get("harness"), dict):
                continue
            h = json.dumps({k: v for k, v in u["harness"].items() if k != "name"}, sort_keys=True)
            if u["set"] == s and u["mode"] == "greedy" and not u["adapter"] and u.get("model", "4B") == "4B" and h == s0:
                return u["uid"]
        return None


def pass1_rows(rows):
    return float(np.mean([r["c"] for r in rows]))


def vote_correct(rows):
    """Execution-consistency vote per question: most frequent result hash among status-ok samples, ties to the earliest."""
    by = {}
    for r in rows:
        by.setdefault(r["qid"], []).append(r)
    acc = []
    for q, rs in by.items():
        rs = sorted(rs, key=lambda r: r["k"]); counts = {}; first = {}
        for r in rs:
            if str(r.get("st")) == "ok" and r.get("h") is not None:
                counts[r["h"]] = counts.get(r["h"], 0) + 1; first.setdefault(r["h"], r)
        if not counts:
            acc.append(0); continue
        best = max(counts.values()); win = min((first[h] for h, c in counts.items() if c == best), key=lambda r: r["k"])
        acc.append(int(win["c"]))
    return float(np.mean(acc))


_LIT = re.compile(r"'((?:[^']|'')*)'")


def adherence(rows):
    trig = adopt = n = 0
    for r in rows:
        n += 1; log = r.get("tool_log") or []
        if log:
            trig += 1
            lits = {x.replace("''", "'") for x in _LIT.findall(r.get("sql") or "")}
            vals = {v for e in log for v in (e.get("values") or [])}
            if lits & vals:
                adopt += 1
    return {"n": n, "triggered": trig / n if n else float("nan"), "adopted": adopt / n if n else float("nan"),
            "adopted_given_triggered": adopt / trig if trig else float("nan")}


# ----------------------------------------------------------------------------------------------- U-step rows
def ustep_rows(dirs, eb_dirs):
    from tier1_analyze import eb_soft
    from tier2_ustep import unit
    S = {}
    for d in dirs:
        for s in jl(os.path.join(d, "states.jsonl")):
            S[s["state_id"]] = s
    ev = {}
    for d in dirs:
        p = os.path.join(d, "o_eval.jsonl")
        if os.path.exists(p):
            for x in jl(p):
                ev[x["unit"]] = np.array([c == "1" for c in x["O"]], dtype=np.int8)
    rows = []
    for d in dirs:
        for f in sorted(os.listdir(d)):
            if f.startswith("proposals_"):
                for p in jl(os.path.join(d, f)):
                    s = S[p["state_id"]]; base = ev[unit(s["parent"], s["executor"])]
                    if p["valid"]:
                        dd = ev[unit(p["harness"], s["executor"])].astype(np.int16) - base
                        tg, se = float(dd.mean()), float(dd.std(ddof=1) / np.sqrt(len(dd)))
                    else:
                        tg, se = 0.0, 0.0
                    rows.append({"src": d, "state_id": p["state_id"], "proposer": p["proposer"], "level": p["level"],
                                 "true_gain": tg, "true_se": se})
    fit = [r for r in rows if r["src"] in eb_dirs]
    eb = eb_soft(np.array([r["true_gain"] for r in fit]), np.array([r["true_se"] for r in fit]), 0.01)
    # posterior for every row under the prior fitted on `fit` rows (identical to the frozen analyses when fit == rows)
    from scipy.stats import norm
    mu0, tau2 = eb["mu0"], eb["tau"] ** 2
    for r in rows:
        se2 = r["true_se"] ** 2; m = (tau2 * r["true_gain"] + se2 * mu0) / (tau2 + se2)
        sd = max(np.sqrt(tau2 * se2 / (tau2 + se2)), 1e-9); r["p_improve"] = float(norm.sf((0.01 - m) / sd))
    return rows, sorted(S)


def per_state(rows, prop, lv, key, states):
    out = {}
    for st in states:
        v = [r[key] for r in rows if r["proposer"] == prop and r["level"] == lv and r["state_id"] == st]
        if v:
            out[st] = float(np.mean(v))
    return out


# ----------------------------------------------------------------------------------------------- main analysis
def run(a):
    rng = np.random.default_rng(a.seed); B = a.boot
    F = PA.Final(a.final); P = Plan(F)
    out = {"notes": NOTES, "boot": B, "seed": a.seed, "script_sha256": sha(os.path.abspath(__file__)),
           "primary_analyze_sha256": sha(PA.__file__)}
    H = {}
    runs = {c: PA.runs_of(a.root, c) if c in PA.PREFIX else _runs(a.root, PREFIX[c]) for c in COND_ORDER}
    b = os.path.basename

    # ---------------- HS1
    comp = {}
    s0D, s0Dp = P.s0_like("D"), P.s0_like("Dprime")
    s0gap = pass1_rows(P.rows_uid(s0D)) - pass1_rows(P.rows_uid(s0Dp)) if s0D and s0Dp else None
    for c in COND_ORDER:
        rs = runs[c]
        if not rs:
            continue
        d = np.array([pass1_rows(F.rows("final", b(rd), s="D")) - pass1_rows(F.rows("final", b(rd), s="Dprime")) for rd in rs.values()])
        comp[c] = {**tsum(d), "bootstrap": bsum(d, rng, B), "excess_over_S0_gap": (float(d.mean() - s0gap) if s0gap is not None else None)}
    pmin = min(v["p"] for v in comp.values())
    H["HS1"] = {"components": comp, "S0_gap": s0gap, "p": float(min(1.0, len(comp) * pmin)), "rule": "any (Bonferroni)",
                "direction_ok": True}

    # ---------------- HS3
    s0_32 = F.any_correct("S0"); s0p32 = float(np.mean(list(s0_32.values())))
    comp = {}
    for c in ("M", "M-E"):
        d = np.array([np.mean(list(F.any_correct("final", b(rd)).values())) - s0p32 for rd in runs[c].values()])
        two = tsum(d, "two")
        comp[c] = {**two, "p_difference_two_sided": two["p"], "p_tost": tost_t(d, EQ_BOUND), "ci90": list(PA.t_two_sided(d)[1]),
                   "equivalent": bool(PA.t_two_sided(d)[1][0] > -EQ_BOUND and PA.t_two_sided(d)[1][1] < EQ_BOUND)}
        comp[c]["p"] = comp[c]["p_tost"]
    H["HS3"] = {"components": comp, "S0_pass32": s0p32, "bound": EQ_BOUND, "p": max(v["p_tost"] for v in comp.values()),
                "rule": "all (TOST equivalence)", "bound_registered": False, "direction_ok": True}

    # ---------------- HS4
    s0T = F.pass1("S0"); rows4 = []
    for s, rd in sorted(runs["M"].items()):
        r = b(rd)
        cell = {"final": F.pass1("final", r), "cross_base_exec": F.pass1("cross_base_exec", r),
                "cross_S0_harness": F.pass1("cross_S0_harness", r), "S0": s0T,
                "force": F.pass1("force", r), "disable": F.pass1("disable", r)}
        adh = {k: adherence(F.rows(k, r)) for k in ("final", "force", "disable")}
        rows4.append({"seed": s, **cell, "adherence": adh})
    inter = np.array([(x["final"] - x["cross_S0_harness"]) - (x["cross_base_exec"] - x["S0"]) for x in rows4])
    h_tr = np.array([x["final"] - x["cross_S0_harness"] for x in rows4]); h_base = np.array([x["cross_base_exec"] - x["S0"] for x in rows4])
    dis = np.array([x["disable"] - x["final"] for x in rows4]); frc = np.array([x["force"] - x["final"] for x in rows4])
    I = tsum(inter, "two")
    H["HS4"] = {"components": {"interaction": {**I, "bootstrap": bsum(inter, rng, B, "two")},
                               "harness_effect_trained_executor": tsum(h_tr, "two"), "harness_effect_base_executor": tsum(h_base, "two"),
                               "disable_minus_final": tsum(dis, "two"), "force_minus_final": tsum(frc, "two")},
                "adherence_mean": {k: {m: float(np.nanmean([x["adherence"][k][m] for x in rows4])) for m in ("triggered", "adopted", "adopted_given_triggered")}
                                   for k in ("final", "force", "disable")},
                "per_run": rows4, "p": I["p"], "rule": "interaction (two-sided)", "direction_ok": True}

    # ---------------- HS5 (main U-step only, frozen EB prior)
    rows_main, states = ustep_rows([a.ustep], {a.ustep})
    comp = {}
    for key in ("p_improve", "true_gain"):
        a8 = (per_state(rows_main, "8B", "oracle", key, states), per_state(rows_main, "8B", "none", key, states))
        a4 = (per_state(rows_main, "4B", "oracle", key, states), per_state(rows_main, "4B", "none", key, states))
        common = [st for st in states if all(st in x for x in a8 + a4)]
        d = np.array([(a8[0][st] - a8[1][st]) - (a4[0][st] - a4[1][st]) for st in common])
        bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1) if len(d) else np.array([np.nan])
        comp[key] = {"n_states": len(d), "estimate": float(d.mean()) if len(d) else float("nan"),
                     "ci95": [pct(bs, 2.5), pct(bs, 97.5)] if len(d) else [float("nan")] * 2,
                     "p": float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))) if len(d) else 1.0,
                     "A_8B": float(np.mean([a8[0][st] - a8[1][st] for st in common])) if common else None,
                     "A_4B": float(np.mean([a4[0][st] - a4[1][st] for st in common])) if common else None}
    H["HS5"] = {"components": comp, "p": float(min(1.0, 2 * min(c["p"] for c in comp.values()))), "rule": "any (Bonferroni), two-sided",
                "direction_ok": True}

    # ---------------- HS6
    s6 = [s for s in range(1, 9) if s in runs["M-h"] and s in runs["F-closed"]]
    d6 = np.array([F.pass1("final", b(runs["M-h"][s])) - F.pass1("final", b(runs["F-closed"][s])) for s in s6])
    t6 = tsum(d6)
    H["HS6"] = {**t6, "seeds": s6, "per_seed": d6.round(5).tolist(), "bootstrap": bsum(d6, rng, B), "rule": "one-sided t",
                "direction_ok": not (t6["ci95"][1] < 0)}

    # ---------------- HS7
    rec = {}
    for name in ("8B", "4B"):
        p = os.path.join(a.ustep_extra, f"recognition_{name}.jsonl")
        if not os.path.exists(p):
            continue
        R = jl(p); ok = np.array([r["pred"] == r["truth"] for r in R], float)
        bs = ok[rng.integers(0, len(ok), (B, len(ok)))].mean(1)
        from scipy.stats import binomtest
        rec[name] = {"n": int(len(ok)), "accuracy": float(ok.mean()), "ci95": [pct(bs, 2.5), pct(bs, 97.5)],
                     "p": float(min(1.0, 2 * np.mean(bs <= 0.25))),
                     "p_exact_binomial": float(min(1.0, 2 * binomtest(int(ok.sum()), len(ok), 0.25, alternative="greater").pvalue)),
                     "ties": int(sum(bool(r.get("tie")) for r in R)),
                     "majority_class_rate": float(max(np.mean([r["truth"] == k for r in R]) for k in "ABCD"))}
    extra_json = os.path.join(a.ustep_extra, "extra_results.json")
    H["HS7"] = {"components": rec, "p": rec["8B"]["p"] if "8B" in rec else 1.0, "rule": "8B accuracy > 0.25",
                "frozen_extra_results": json.load(open(extra_json, encoding="utf-8")) if os.path.exists(extra_json) else None,
                "direction_ok": not ("8B" in rec and rec["8B"]["ci95"][1] < 0.25)}

    # ---------------- HS9 (EB prior jointly over main and extra, as registered)
    rows_all, states_all = ustep_rows([a.ustep, a.ustep_extra], {a.ustep, a.ustep_extra})
    comp = {}
    for key in ("true_gain", "p_improve"):
        x14 = per_state(rows_all, "14B", "oracle", key, states_all); x8 = per_state(rows_all, "8B", "oracle", key, states_all)
        common = [st for st in states_all if st in x14 and st in x8]
        d = np.array([x14[st] - x8[st] for st in common]); bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
        comp[key] = {"n_states": len(d), "estimate": float(d.mean()), "ci95": [pct(bs, 2.5), pct(bs, 97.5)], "p": PA.p_greater(bs),
                     "opposite": bool(pct(bs, 97.5) < 0)}
    H["HS9"] = {"components": comp, "p": float(min(1.0, 2 * min(c["p"] for c in comp.values()))), "rule": "any (Bonferroni)",
                "direction_ok": not all(c["opposite"] for c in comp.values())}

    # ---------------- HS8 (frozen pipeline) and HS10
    import hs8_analyze as H8
    S, V = H8.load(SimpleNamespace(rolling=a.rolling, root=a.root))
    H["HS8"], out["HS8_readouts"] = hs8_block(H8, S, V, P, a, rng)
    H["HS10"] = hs10_block(H8, S, rng, a.boot_hs10)

    # ---------------- BH
    names = [n for n in ("HS1", "HS3", "HS4", "HS5", "HS6", "HS7", "HS8", "HS9", "HS10") if n in H]
    adj = bh([H[n]["p"] for n in names])
    for n, q in zip(names, adj):
        H[n]["q_bh"] = float(q)
        H[n]["decision"] = "supported" if q <= FDR else ("not supported" if H[n].get("direction_ok", True) else "opposite direction")
    m4 = H["HS4"]["components"]["disable_minus_final"]["ci95"][1] < 0
    H["HS4"]["mediation"] = "supports mediation" if (H["HS4"]["decision"] == "supported" and m4) else "does not support mediation"
    out["secondary"] = H

    # ---------------- readouts
    out["readouts"] = readouts(a, F, P, runs, rng, B)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "secondary_results.json"), "w", encoding="utf-8"), indent=1, default=_js)
    report(out, names)
    return out


def _js(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, tuple):
        return list(x)
    return str(x)


def _runs(root, prefix):
    import glob
    out = {}
    for d in sorted(glob.glob(os.path.join(root, prefix + "*"))):
        m = re.fullmatch(re.escape(prefix) + r"(\d+)", os.path.basename(d.rstrip("/")))
        if m:
            out[int(m.group(1))] = d
    return out


def hs8_block(H8, S, V, P, a, rng):
    """Frozen HS8 metrics with their two-stage bootstrap, for (i) the registered pooled analysis (BH entry: rolling),
    (ii) harness-channel and mixed strata, (iii) the pure harness target Delta V_h."""
    def analyse(S_, V_, target, B):
        conds = sorted({s["condition"] for s in S_}); cell = {}
        for i, s in enumerate(S_):
            cell.setdefault((s["condition"], s["block"]), []).append(i)
        runs_ = sorted(r for r in V_ if any(s["run"] == r for s in S_)); cond_of = {s["run"]: s["condition"] for s in S_}
        inst_of = {r: [(r, cond_of[r], t, target(r, t)) for t in (1, 2, 3)] for r in runs_}
        inst_of = {r: [x for x in v if x[3] is not None and np.isfinite(x[3])] for r, v in inst_of.items()}
        P0 = H8.predictors(S_, cell, conds); M0 = H8.metrics([x for r in runs_ for x in inst_of[r]], P0); Bs = []
        for _ in range(B):
            cb = {k: list(rng.choice(v, len(v), replace=True)) for k, v in cell.items()}
            Pb = H8.predictors(S_, cb, conds); rb = rng.choice(runs_, len(runs_), replace=True)
            Bs.append(H8.metrics([x for r in rb for x in inst_of[r]], Pb))
        ci = {k: [float(np.nanpercentile([bb[k] for bb in Bs], 2.5)), float(np.nanpercentile([bb[k] for bb in Bs], 97.5))] for k in M0}
        pv = {k: float(min(1.0, 2 * np.nanmean([bb[k] <= 0 for bb in Bs]))) for k in M0 if k != "base_acc"}
        return {"n_runs": len(runs_), "n_instances": sum(len(v) for v in inst_of.values()), "point": M0, "ci95": ci, "p": pv}

    def dv(r, t):
        return V[r][t + 1] - V[r][t] if (t in V[r] and t + 1 in V[r]) else None

    def dvh(r, t):
        if t + 1 not in V[r]:
            return None
        uid = P.dvh.get((os.path.basename(r.rstrip("/")), t))
        base = pass1_rows(P.rows_uid(uid)) if uid else V[r].get(t)
        return V[r][t + 1] - base if base is not None else None
    pooled = analyse(S, V, dv, a.boot_hs8)
    p = max(pooled["p"]["rolling_minus_base"], pooled["p"]["rolling_tau"])
    hs8 = {"p": float(p), "rule": "rolling: accuracy - baseline > 0 AND tau > 0", "pooled": pooled,
           "rolling_fails_registered_criteria": bool(pooled["ci95"]["rolling_minus_base"][0] <= 0 or pooled["ci95"]["rolling_tau"][0] <= 0),
           "frozen_fails_registered_criteria": bool(pooled["ci95"]["frozen_minus_base"][0] <= 0 or pooled["ci95"]["frozen_tau"][0] <= 0),
           "direction_ok": True}
    strata = {"harness_channel (M-h, M-noE)": {"M-h", "M-noE"}, "mixed (M, M-noP)": {"M", "M-noP"}}
    read = {}
    for name, cs in strata.items():
        Ss = [s for s in S if s["condition"] in cs]
        if Ss:
            read[f"{name} | Delta V"] = analyse(Ss, V, dv, a.boot_hs8)
    read["all four | Delta V_h"] = analyse(S, V, dvh, a.boot_hs8)
    for name, cs in strata.items():
        Ss = [s for s in S if s["condition"] in cs]
        if Ss:
            read[f"{name} | Delta V_h"] = analyse(Ss, V, dvh, a.boot_hs8)
    return hs8, read


def hs10_block(H8, S, rng, B):
    S23 = [s for s in S if s["block"] in (2, 3)]
    conds = ["M", "M-noP", "M-noE", "M-h"]
    by = {}
    for s in S23:
        by.setdefault((s["condition"], s["seed"], s["block"]), []).append(s)
    seeds = sorted(set.intersection(*[{s["seed"] for s in S23 if s["condition"] == c} for c in conds])) if all(
        any(s["condition"] == c for s in S23) for c in conds) else []

    def est(pools):
        res = {}
        for c in conds:
            ss = pools[c]
            if len(ss) < 2:
                return None
            tg = np.array([s["tg"] for s in ss]); se = np.array([s["se"] for s in ss]); d = np.array([s["gate_pass"] for s in ss], float)
            g = H8.g1(tg, se, d)
            res[c] = {"q_plus": g["q_plus"], "beta": g["beta"], "G_hat": float(np.mean(d * tg)), "n": len(ss)}
        return res

    def contrasts(e):
        out = {}
        for m in ("q_plus", "beta", "G_hat"):
            v = {c: e[c][m] for c in conds}
            out[m] = {"proposer": (v["M"] + v["M-noE"]) - (v["M-noP"] + v["M-h"]),
                      "executor": (v["M"] + v["M-noP"]) - (v["M-noE"] + v["M-h"]),
                      "interaction": v["M"] - v["M-noP"] - v["M-noE"] + v["M-h"]}
        return out
    pools0 = {c: [s for s in S23 if s["condition"] == c and s["seed"] in seeds] for c in conds}
    e0 = est(pools0)
    if e0 is None:
        return {"p": 1.0, "error": "not enough rolling samples in blocks 2-3", "direction_ok": True}
    c0 = contrasts(e0); draws = []
    for _ in range(B):
        sd = rng.choice(seeds, len(seeds), replace=True); pools = {}
        for c in conds:
            pool = []
            for blk in (2, 3):
                sel = [s for k in sd for s in by.get((c, k, blk), [])]
                if sel:
                    pool += [sel[i] for i in rng.integers(0, len(sel), len(sel))]
            pools[c] = pool
        e = est(pools)
        if e is not None:
            draws.append(contrasts(e))
    comp = {}
    for m in c0:
        for k in c0[m]:
            bs = np.array([d[m][k] for d in draws])
            comp[f"{m}|{k}"] = {"estimate": float(c0[m][k]), "ci95": [pct(bs, 2.5), pct(bs, 97.5)],
                                "p": float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))), "excludes_0": bool(pct(bs, 2.5) > 0 or pct(bs, 97.5) < 0)}
    return {"by_condition": e0, "components": comp, "seeds": [int(x) for x in seeds], "used_draws": len(draws),
            "p": float(min(1.0, len(comp) * min(c["p"] for c in comp.values()))), "rule": "any of 9 (Bonferroni), two-sided",
            "direction_ok": True}


def readouts(a, F, P, runs, rng, B):
    b = os.path.basename; R = {}
    # TTS and R14 against M
    mT = np.array([F.pass1("final", b(rd)) for rd in runs["M"].values()])
    refs = {"S0": F.pass1("S0"), "TTS@32 (S0 vote)": vote_correct(F.rows("S0", None, mode="sample", n=32)),
            "R14": F.pass1("R14"), "R14_matched": pass1_rows(F.rows("R14_matched"))}
    if P.tts:
        refs[f"TTS_total (N={P.tts['n']})"] = vote_correct(P.rows_uid(P.tts["uid"]))
    R["references_vs_M"] = {"M_mean": float(mT.mean()), "M_ci95": PA.t_ci(mT, 0.95),
                            "refs": {k: {"pass1": v, "M_minus_ref": tsum(mT - v, "two")} for k, v in refs.items()}}
    # V trajectories
    traj = {}
    for c in COND_ORDER:
        rows = []
        for s, rd in sorted(runs[c].items()):
            p = os.path.join(rd, "block_eval.csv")
            if not os.path.exists(p):
                continue
            be = list(csv.DictReader(open(p, encoding="utf-8")))
            Vb = {int(r["block"]): float(r["V_pass1"]) for r in be}
            if not all(t in Vb for t in range(5)):
                continue
            upd = any(int(r.get("accepted_n") or 0) > 0 or str(r.get("executor_replaced")) in ("1", "True", "true") for r in be)
            vmax = max(Vb[t] for t in range(5))
            rows.append({"run": b(rd), "V": [Vb[t] for t in range(5)], "below_peak": Vb[4] < vmax, "drawdown": vmax - Vb[4],
                         "plateau": Vb[4] - Vb[3], "updated": upd, "rose": max(Vb[t] for t in range(1, 5)) > Vb[0]})
        if not rows:
            continue

        def summ(rr):
            if not rr:
                return {"n": 0}
            return {"n": len(rr), "share_below_peak": float(np.mean([r["below_peak"] for r in rr])),
                    "mean_drawdown": float(np.mean([r["drawdown"] for r in rr])),
                    "n_drawdown_gt_0.5pp": int(sum(r["drawdown"] > 0.005 for r in rr))}
        traj[c] = {"all": summ(rows), "with_state_update": summ([r for r in rows if r["updated"]]),
                   "with_V_above_V0": summ([r for r in rows if r["rose"]]),
                   "plateau_V4_minus_V3": tsum([r["plateau"] for r in rows], "two") if len(rows) > 1 else None,
                   "mean_V_by_block": [float(np.mean([r["V"][t] for r in rows])) for t in range(5)], "runs": rows}
    R["V_trajectories"] = traj
    # D' - V shift
    sh = {}
    for c in COND_ORDER:
        if runs[c]:
            d = [pass1_rows(F.rows("final", b(rd), s="Dprime")) - pass1_rows(F.rows("final", b(rd), s="V")) for rd in runs[c].values()]
            sh[c] = tsum(d, "two") if len(d) > 1 else {"estimate": d[0]}
    R["Dprime_minus_V"] = sh
    # proposer probe
    pc = os.path.join(a.probe, "probe_candidates.csv")
    if os.path.exists(pc):
        rows = list(csv.DictReader(open(pc, encoding="utf-8")))
        variants = list(dict.fromkeys(r["variant"] for r in rows)); base = variants[0]; rounds = sorted({int(r["round"]) for r in rows})

        def mean_gain(v, rd, valid_only):
            g = [float(r["gain"]) if r["valid"] == "1" and r["gain"] != "" else 0.0 for r in rows
                 if r["variant"] == v and int(r["round"]) == rd and (r["valid"] == "1" or not valid_only)]
            return float(np.mean(g)) if g else np.nan
        res = {}
        for vo in (False, True):
            D = np.array([[mean_gain(v, rd, vo) - mean_gain(base, rd, vo) for rd in rounds] for v in variants[1:]])
            pooled = np.nanmean(D, 0); bs = [np.nanmean(pooled[rng.integers(0, len(pooled), len(pooled))]) for _ in range(B)]
            res["valid_only" if vo else "invalid_as_0"] = {
                "base_variant": base, "n_trained": len(variants) - 1, "rounds": rounds, "pooled_mean_diff": float(np.nanmean(pooled)),
                "ci95": [pct(bs, 2.5), pct(bs, 97.5)], "per_variant_mean_diff": {v: float(np.nanmean(D[i])) for i, v in enumerate(variants[1:])}}
        R["proposer_probe"] = res
    return R


def report(out, names):
    H = out["secondary"]
    print("=== SECONDARY BEGIN ===")
    for n in names:
        h = H[n]; est = h.get("estimate")
        print(f"{n:5s} p={h['p']:.4f} q_BH={h['q_bh']:.4f} -> {h['decision']}" + (f" | estimate {est:+.5f}" if isinstance(est, float) else "")
              + f" | rule: {h.get('rule')}")
    print("HS4 mediation:", H["HS4"]["mediation"])
    for k, c in H["HS1"]["components"].items():
        print(f"  HS1 {k:9s} J_D - J_D' {c['estimate']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] p={c['p']:.4f} n={c['n']}")
    for k, c in H["HS3"]["components"].items():
        print(f"  HS3 {k:4s} pass@32 - S0 {c['estimate']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] TOST p={c['p_tost']:.4f} diff p={c['p_difference_two_sided']:.4f}")
    for k, c in H["HS4"]["components"].items():
        print(f"  HS4 {k:34s} {c['estimate']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] p={c['p']:.4f}")
    print("  HS4 adherence:", json.dumps(H["HS4"]["adherence_mean"], default=_js))
    for blk in ("HS5", "HS9", "HS10"):
        for k, c in H[blk].get("components", {}).items():
            print(f"  {blk} {k:24s} {c['estimate']:+.5f} [{c['ci95'][0]:+.5f},{c['ci95'][1]:+.5f}] p={c['p']:.4f}")
    for k, c in H["HS7"]["components"].items():
        print(f"  HS7 {k} accuracy {c['accuracy']:.3f} [{c['ci95'][0]:.3f},{c['ci95'][1]:.3f}] p={c['p']:.4f} (exact {c['p_exact_binomial']:.4f}); majority {c['majority_class_rate']:.3f}")
    pp = H["HS8"]["pooled"]
    print("  HS8 pooled:", {k: (round(pp["point"][k], 4), [round(x, 4) for x in pp["ci95"][k]]) for k in pp["point"]})
    for k, v in out["HS8_readouts"].items():
        print(f"  HS8 readout {k}: rolling acc-base {v['point']['rolling_minus_base']:+.3f} {[round(x, 3) for x in v['ci95']['rolling_minus_base']]}, "
              f"tau {v['point']['rolling_tau']:+.3f} {[round(x, 3) for x in v['ci95']['rolling_tau']]}, n_inst {v['n_instances']}")
    R = out["readouts"]
    print("  references vs M:", {k: (round(v["pass1"], 4), round(v["M_minus_ref"]["estimate"], 4), [round(x, 4) for x in v["M_minus_ref"]["ci95"]])
                                 for k, v in R["references_vs_M"]["refs"].items()})
    for c, v in R["V_trajectories"].items():
        print(f"  V {c:9s} all {v['all']} | updated {v['with_state_update']}")
    if "proposer_probe" in R:
        print("  probe:", {k: (round(v["pooled_mean_diff"], 5), [round(x, 5) for x in v["ci95"]]) for k, v in R["proposer_probe"].items()})
    print("=== SECONDARY END ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs"); ap.add_argument("--final", default="runs/final")
    ap.add_argument("--rolling", default="runs/rolling"); ap.add_argument("--ustep", default="runs/ustep")
    ap.add_argument("--ustep-extra", default="runs/ustep_extra"); ap.add_argument("--probe", default="runs/probe")
    ap.add_argument("--splits", default="/root/autodl-tmp/splits"); ap.add_argument("--out", default="analysis/secondary")
    ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--boot-hs8", type=int, default=2000)
    ap.add_argument("--boot-hs10", type=int, default=2000); ap.add_argument("--seed", type=int, default=20261115)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
