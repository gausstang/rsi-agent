#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HS8 analysis: prospective validity of the single-step gate metric G1 (pre-registered 2026-11-03).

  python hs8_analyze.py --rolling runs/rolling --root runs [--boot 2000]

Inputs: rolling.json / rolling_eval.jsonl.gz from rolling_sample.py, and block_eval.csv of every sampled run.
Per sampled candidate: true gain on O = mean of the per-item difference (candidate - its round parent), standard
error from the same differences (identical to tier1_analyze.load); gate decision = gate_pass logged by the run.
Predictors (pooled by condition): q+, q-, alpha, beta and the conditional magnitudes from empirical-Bayes soft labels
(tier1_analyze.eb_soft, normal prior; delta0 = 0.01), G1 = q+(1-alpha)E[g|accepted,+] - q- beta E[l|accepted,-].
  frozen estimate  : samples of block 1 only;     rolling estimate at t: samples of blocks 1..t.
Instances: every sampled run and t = 1, 2, 3; target = Delta V = V(end of block t+1) - V(end of block t).
Classes: Delta V > +0.005 improve, < -0.005 degrade, else stagnate; G1 > +0.0005 improve, < -0.0005 degrade, else stagnate.
Baseline: always "stagnate". Failure (either): accuracy - baseline has 95% lower bound <= 0; or Kendall tau(G1, Delta V)
has 95% lower bound <= 0 (interval contains 0 or is negative). Comparison: rolling - frozen accuracy on t = 2, 3.
Uncertainty: two-stage bootstrap - candidates resampled within each (condition, block) cell (predictors re-estimated,
EB prior refitted), then runs resampled with replacement (instances move with their run).
Sensitivity (point estimates): t prior with 4 degrees of freedom; delta0 in {0.005, 0.01, 0.02}."""
import argparse
import csv
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tier1_analyze import eb_soft  # noqa: E402

TV, TG = 0.005, 0.0005  # class thresholds for Delta V (0.5 pp) and for G1 (0.05 pp per candidate)


def eb_soft_t(tg, se, delta0, nu=4, grid=4001):
    """Sensitivity variant: Student-t prior (nu d.f.) with the same location and variance as the normal fit; posterior
    by numerical integration on a grid."""
    from scipy.stats import norm, t as tdist
    mu0 = float(np.mean(tg)); tau2 = max(float(np.var(tg) - np.mean(se ** 2)), 1e-8)
    s = np.sqrt(tau2 * (nu - 2) / nu)
    lo, hi = min(tg.min(), mu0) - 8 * (np.sqrt(tau2) + se.max()), max(tg.max(), mu0) + 8 * (np.sqrt(tau2) + se.max())
    x = np.linspace(lo, hi, grid); prior = tdist.pdf((x - mu0) / s, nu)
    p_imp, p_deg, e_plus, e_minus = (np.empty(len(tg)) for _ in range(4))
    for i, (g, e) in enumerate(zip(tg, se)):
        w = prior * norm.pdf(g, loc=x, scale=max(e, 1e-9)); w = w / w.sum()
        up, dn = x >= delta0, x <= -delta0
        p_imp[i] = w[up].sum(); p_deg[i] = w[dn].sum()
        e_plus[i] = (w[up] * x[up]).sum() / p_imp[i] if p_imp[i] > 1e-12 else delta0
        e_minus[i] = -(w[dn] * x[dn]).sum() / p_deg[i] if p_deg[i] > 1e-12 else delta0
    return {"p_imp": p_imp, "p_deg": p_deg, "e_plus": e_plus, "e_minus": e_minus}


def g1(tg, se, d, delta0=0.01, prior="normal"):
    """Soft q+, q-, alpha, beta, magnitudes and G1 for one pool of candidates (d = gate decision 0/1)."""
    if len(tg) < 2:
        return {"G1": np.nan}
    eb = eb_soft(tg, se, delta0) if prior == "normal" else eb_soft_t(tg, se, delta0)
    pi, pd, ep, em = eb["p_imp"], eb["p_deg"], eb["e_plus"], eb["e_minus"]
    qp, qm = float(pi.mean()), float(pd.mean())
    alpha = float((pi * (1 - d)).sum() / pi.sum()) if pi.sum() > 1e-12 else 0.0
    beta = float((pd * d).sum() / pd.sum()) if pd.sum() > 1e-12 else 0.0
    eg = float((pi * d * ep).sum() / (pi * d).sum()) if (pi * d).sum() > 1e-9 else float((pi * ep).sum() / max(pi.sum(), 1e-12))
    el = float((pd * d * em).sum() / (pd * d).sum()) if (pd * d).sum() > 1e-9 else float((pd * em).sum() / max(pd.sum(), 1e-12))
    return {"q_plus": qp, "q_minus": qm, "alpha": alpha, "beta": beta, "E_g": eg, "E_l": el, "n": int(len(tg)),
            "G1": qp * (1 - alpha) * eg - qm * beta * el}


def load(a):
    R = json.load(open(os.path.join(a.rolling, "rolling.json"), encoding="utf-8"))
    ev = {}
    for l in gzip.open(os.path.join(a.rolling, "rolling_eval.jsonl.gz"), "rt", encoding="utf-8"):
        r = json.loads(l); ev[r["unit"]] = np.array([c == "1" for c in r["O"]["correct"]], dtype=np.int16)
    missing = {s["unit"] for s in R["samples"]} | {s["parent"] for s in R["samples"]}
    missing = [k for k in missing if k not in ev]
    if missing:
        sys.exit(f"{len(missing)} units are not evaluated yet: run rolling_sample.py eval first")
    S = []
    for s in R["samples"]:
        dd = ev[s["unit"]] - ev[s["parent"]]
        S.append({**s, "tg": float(dd.mean()), "se": float(dd.std(ddof=1) / np.sqrt(len(dd)))})
    V = {}
    for run in sorted({s["run"] for s in S}):
        path = os.path.join(run if os.path.isabs(run) or os.path.exists(run) else os.path.join(a.root, os.path.basename(run)), "block_eval.csv")
        V[run] = {int(r["block"]): float(r["V_pass1"]) for r in csv.DictReader(open(path, encoding="utf-8"))}
    return S, V


def predictors(S, idx_by_cell, conds, delta0=0.01, prior="normal"):
    """{(cond, 'frozen'|t): G1} from the candidate indices currently in each (cond, block) cell."""
    out = {}
    for c in conds:
        for key, blocks in [("frozen", (1,))] + [(t, tuple(range(1, t + 1))) for t in (1, 2, 3)]:
            ii = [i for b in blocks for i in idx_by_cell.get((c, b), [])]
            tg = np.array([S[i]["tg"] for i in ii]); se = np.array([S[i]["se"] for i in ii]); d = np.array([S[i]["gate_pass"] for i in ii], float)
            out[(c, key)] = g1(tg, se, d, delta0, prior)["G1"]
    return out


def cls(x, thr):
    return np.where(x > thr, 1, np.where(x < -thr, -1, 0))


def metrics(inst, P):
    """inst: list of (run, cond, t, dV). Returns accuracy and Kendall tau for frozen and rolling, baseline, comparison."""
    from scipy.stats import kendalltau
    dv = np.array([x[3] for x in inst]); y = cls(dv, TV)
    m = {"base_acc": float((y == 0).mean())}
    for kind in ("frozen", "rolling"):
        g = np.array([P[(x[1], "frozen" if kind == "frozen" else x[2])] for x in inst])
        ok = ~np.isnan(g)
        m[f"{kind}_acc"] = float((cls(g[ok], TG) == y[ok]).mean()) if ok.any() else np.nan
        tau = kendalltau(g[ok], dv[ok]).statistic if ok.sum() > 2 and np.ptp(g[ok]) > 0 and np.ptp(dv[ok]) > 0 else 0.0
        m[f"{kind}_tau"] = float(tau) if np.isfinite(tau) else 0.0
        m[f"{kind}_minus_base"] = m[f"{kind}_acc"] - m["base_acc"]
    late = [i for i, x in enumerate(inst) if x[2] in (2, 3)]
    gf = np.array([P[(inst[i][1], "frozen")] for i in late]); gr = np.array([P[(inst[i][1], inst[i][2])] for i in late])
    yl = y[late]
    m["late_rolling_minus_frozen"] = float((cls(gr, TG) == yl).mean() - (cls(gf, TG) == yl).mean()) if late else np.nan
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rolling", default="runs/rolling"); ap.add_argument("--root", default="runs")
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=20261103)
    a = ap.parse_args()
    S, V = load(a)
    conds = sorted({s["condition"] for s in S})
    cell = {}
    for i, s in enumerate(S):
        cell.setdefault((s["condition"], s["block"]), []).append(i)
    runs = sorted(V)
    cond_of = {s["run"]: s["condition"] for s in S}
    inst_of = {r: [(r, cond_of[r], t, V[r][t + 1] - V[r][t]) for t in (1, 2, 3)] for r in runs}
    P0 = predictors(S, cell, conds)
    inst0 = [x for r in runs for x in inst_of[r]]
    M0 = metrics(inst0, P0)
    rng = np.random.default_rng(a.seed); B = []
    for _ in range(a.boot):
        cb = {k: list(rng.choice(v, len(v), replace=True)) for k, v in cell.items()}
        Pb = predictors(S, cb, conds)
        rb = rng.choice(runs, len(runs), replace=True)
        B.append(metrics([x for r in rb for x in inst_of[r]], Pb))
    ci = lambda k: (float(np.nanpercentile([b[k] for b in B], 2.5)), float(np.nanpercentile([b[k] for b in B], 97.5)))
    res = {"n_runs": len(runs), "n_instances": len(inst0), "n_candidates": len(S), "point": M0,
           "ci": {k: ci(k) for k in M0}, "boot": a.boot}
    for kind in ("frozen", "rolling"):
        res[f"{kind}_fails"] = bool(res["ci"][f"{kind}_minus_base"][0] <= 0 or res["ci"][f"{kind}_tau"][0] <= 0)
    res["estimates"] = {f"{c}|{k}": {kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in g1(
        np.array([S[i]["tg"] for b in ((1,) if k == "frozen" else range(1, k + 1)) for i in cell.get((c, b), [])]),
        np.array([S[i]["se"] for b in ((1,) if k == "frozen" else range(1, k + 1)) for i in cell.get((c, b), [])]),
        np.array([S[i]["gate_pass"] for b in ((1,) if k == "frozen" else range(1, k + 1)) for i in cell.get((c, b), [])], float)).items()}
        for c in conds for k in ("frozen", 1, 2, 3)}
    sens = {}
    for prior in ("normal", "t4"):
        for d0 in (0.005, 0.01, 0.02):
            P = predictors(S, cell, conds, d0, "normal" if prior == "normal" else "t")
            sens[f"{prior}|delta0={d0}"] = metrics(inst0, P)
    res["sensitivity"] = sens
    json.dump(res, open(os.path.join(a.rolling, "hs8_results.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("=== HS8 BEGIN ===")
    print(f"{len(runs)} runs, {len(inst0)} prediction instances, {len(S)} sampled candidates, {a.boot} bootstrap draws")
    print(f"baseline (always stagnate) accuracy {M0['base_acc']:.3f}")
    for kind in ("frozen", "rolling"):
        lo, hi = res["ci"][f"{kind}_minus_base"]; tlo, thi = res["ci"][f"{kind}_tau"]
        print(f"{kind:8s}: accuracy {M0[f'{kind}_acc']:.3f} (minus baseline {M0[f'{kind}_minus_base']:+.3f} [{lo:+.3f}, {hi:+.3f}]) | "
              f"Kendall tau {M0[f'{kind}_tau']:+.3f} [{tlo:+.3f}, {thi:+.3f}] -> {'FAILS' if res[f'{kind}_fails'] else 'does not fail'}")
    lo, hi = res["ci"]["late_rolling_minus_frozen"]
    print(f"rolling - frozen accuracy on blocks 3-4: {M0['late_rolling_minus_frozen']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("sensitivity (point):", {k: (round(v["frozen_acc"], 3), round(v["rolling_acc"], 3), round(v["rolling_tau"], 3)) for k, v in sens.items()})
    print("=== HS8 END ===")


if __name__ == "__main__":
    main()
