#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tier 1, CPU part (MOP section 9). Reads what tier1_pool.py wrote; no GPU.

  python tier1_analyze.py replay --out runs/tier1 [--reps 1000] [--m 50,200,800,1600,all] [--eta 0.10] [--bias-pattern REGEX]
  python tier1_analyze.py vcmp   --out runs/tier1 [--draws 200] [--delta0 0.01] [--m-audit 400]

replay (P-pool, HP3): for every dev size m, both reuse modes (a fresh draw each round / one draw reused in every round)
  and three label conditions (none; dead items: a fraction eta of D judged wrong for everyone; systematic bias: items
  whose gold SQL matches a pattern judged opposite to the truth), each repeated --reps times: the frozen rounds are
  replayed in their original order and selected exactly as in the loop (one-sided paired sign test, BH within the round,
  largest dev gain, then smallest p, then lowest index). Every replay is scored against O. replay.csv: one row per
  repetition; detect.csv: per candidate and m, how often it was accepted (no label noise, fresh draws).
vcmp (V-cmp, HP7 input): every (parent, candidate) pair of the pool is labelled on O (improvement / degradation only when
  the 95% interval excludes 0 AND |gain| >= delta0, otherwise uncertain) and judged by six verifiers: execution on
  m = 50 / 200 / 800 fresh D items, the closed 1-bit audit (a fixed sealed subset of D), the self-test (agreement with
  self-written reference SQL instead of the gold answer) and the 8B self-assessment. verifier_cmp.csv: one row per pair
  and verifier. Summaries: alpha, beta, q+, q-, conditional magnitudes, G1 = q+(1-alpha)E[g|acc,+] - q-beta E[l|acc,-],
  alpha+beta, overall, by edit direction (slot) and by block. hp7_predictions.json is the archive to fix BEFORE the
  M-judge and M-m50 runs start (MOP section 9, step 5).
The eta, the bias pattern and delta0 are pre-registration parameters; the defaults here are placeholders.
"""
import argparse
import csv
import datetime
import gzip
import hashlib
import json
import os
import re
import sys

import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rsi.gate import bh, choose  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def load(a):
    pool = json.load(open(os.path.join(a.out, "pool.json"), encoding="utf-8"))
    ev = {}
    for l in gzip.open(os.path.join(a.out, "pool_eval.jsonl.gz"), "rt", encoding="utf-8"):
        r = json.loads(l); ev[r["unit"]] = r
    missing = [k for k in pool["units"] if k not in ev]
    if missing:
        sys.exit(f"{len(missing)} pool configurations are not evaluated yet: run tier1_pool.py eval first")
    keys = list(pool["units"]); idx = {k: i for i, k in enumerate(keys)}
    Dm = np.array([[c == "1" for c in ev[k]["D"]["correct"]] for k in keys], dtype=np.int8)
    Om = np.array([[c == "1" for c in ev[k]["O"]["correct"]] for k in keys], dtype=np.int8)
    Dh = [ev[k]["D"].get("hash") for k in keys]
    sec_item = float(np.mean([ev[k]["sec"] for k in keys])) / (Dm.shape[1] + Om.shape[1])
    rounds = []
    for r in pool["rounds"]:
        if not r["cands"]:
            continue
        p = idx[r["parent"]]; cs = [idx[c["unit"]] for c in r["cands"]]
        d = Om[cs].astype(np.int16) - Om[p]
        tg = d.mean(1); half = 1.96 * d.std(1, ddof=1) / np.sqrt(d.shape[1])
        rounds.append({**r, "p": p, "c": np.array(cs), "tg": tg, "lo": tg - half, "hi": tg + half})
    return pool, Dm, Om, Dh, sec_item, rounds


def true_class(tg, lo, hi, delta0):
    return np.where((lo > 0) & (tg >= delta0), 1, np.where((hi < 0) & (tg <= -delta0), -1, 0))


def sign_p(C, P):
    return sign_p_d(C.astype(np.int16) - P)


def sign_p_d(d):
    pos = (d > 0).sum(-1); neg = (d < 0).sum(-1); n = pos + neg
    p = np.where(n > 0, binom.sf(pos - 1, np.maximum(n, 1), 0.5), 1.0)
    return p, d.mean(-1)


def replay(a):
    pool, Dm, Om, Dh, sec_item, rounds = load(a)
    nD = Dm.shape[1]
    D_items = [json.loads(l) for l in open(os.path.join(a.splits, "visible", "D.jsonl"), encoding="utf-8")]
    feat = np.array([bool(re.search(a.bias_pattern, it.get("SQL") or "")) for it in D_items])
    ms = [nD if x == "all" else int(x) for x in a.m.split(",")]
    for r in rounds:
        r["cls"] = true_class(r["tg"], r["lo"], r["hi"], a.delta0)
    rows, detect = [], {}
    # "null": every per-item paired difference gets a random sign, so no candidate is truly better (null-loop control,
    # proposal 4.5); acceptances and reported dev gains are then pure selection effects, for this gate and for the naive
    # rule "accept the best candidate whenever its dev score is higher than the parent's"
    settings = [("none", None), ("dead", a.eta), ("bias", None), ("null", None)]
    for noise, _ in settings:
        for m in ms:
            for reuse in (("fresh", "fixed") if m < nD else ("all",)):
                for rep in range(a.reps):
                    rng = np.random.default_rng([a.seed, rep, m, hash(noise) % 9973, hash(reuse) % 9973])
                    Deff = Dm
                    if noise == "dead":
                        Deff = Dm * (rng.random(nD) >= a.eta).astype(np.int8)
                    elif noise == "bias":
                        Deff = Dm.copy(); Deff[:, feat] = 1 - Deff[:, feat]
                    S = rng.choice(nD, m, replace=False) if reuse == "fixed" else np.arange(nD)
                    acc = tsum = loss = fa = harm = missed = 0; opt = []; naive = 0; naive_gain = 0.0; spur = 0.0
                    for ri, r in enumerate(rounds):
                        Sr = rng.choice(nD, m, replace=False) if reuse == "fresh" else S
                        d = Deff[r["c"]][:, Sr].astype(np.int16) - Deff[r["p"], Sr]
                        if noise == "null":
                            d = np.where(rng.random(d.shape) < 0.5, -d, d)
                        pv, g = sign_p_d(d)
                        passed = bh(list(pv), a.q)
                        b = choose(list(g), passed, list(pv))
                        tgv = np.zeros(len(r["c"])) if noise == "null" else r["tg"]
                        best_true = max(0.0, float(tgv.max()))
                        tg_sel = float(tgv[b]) if b is not None else 0.0
                        if noise == "null":
                            if b is not None:
                                spur += float(g[b])
                            if float(g.max()) > 0:
                                naive += 1; naive_gain += float(g.max())
                        loss += best_true - tg_sel
                        if b is not None:
                            acc += 1; tsum += tg_sel; opt.append(float(g[b]) - tg_sel)
                            fa += int(noise != "null" and r["cls"][b] == -1); harm += int(tg_sel < 0)
                        elif noise != "null" and (r["cls"] == 1).any():
                            missed += 1
                        if noise == "none" and reuse in ("fresh", "all"):
                            for j in range(len(r["c"])):
                                key = (ri, j, m); detect[key] = detect.get(key, 0) + int(b == j)
                    rows.append({"noise": noise, "m": m, "reuse": reuse, "rep": rep, "rounds": len(rounds), "accepted": acc,
                                 "true_gain_sum": round(tsum, 5), "selection_loss_mean": round(loss / len(rounds), 6),
                                 "false_accepts": fa, "harmful_accepts": harm, "missed_improvements": missed,
                                 "optimism_mean": round(float(np.mean(opt)), 5) if opt else "",
                                 "null_spurious_dev_gain": round(spur, 5) if noise == "null" else "",
                                 "null_naive_accepts": naive if noise == "null" else "",
                                 "null_naive_dev_gain": round(naive_gain, 5) if noise == "null" else ""})
    with open(os.path.join(a.out, "replay.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "detect.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["run", "round", "cand", "slot", "true_gain", "true_class", "m", "accept_freq"])
        for (ri, j, m), n in sorted(detect.items()):
            r = rounds[ri]
            w.writerow([r["run"], r["round"], r["cands"][j]["id"], r["cands"][j]["slot"], round(float(r["tg"][j]), 5),
                        int(r["cls"][j]), m, round(n / a.reps, 4)])
    print("\n=== REPLAY BEGIN ===")
    print(f"{len(rounds)} frozen rounds, {sum(len(r['c']) for r in rounds)} candidates; truth on O; {a.reps} repetitions; "
          f"eta {a.eta}; bias pattern {a.bias_pattern!r} ({int(feat.sum())} of {nD} D items)")
    print(f"{'noise':5s} {'m':>5s} {'reuse':5s} | accepted | sel. loss (x100) mean [2.5%, 97.5%] | false acc. | missed | optimism")
    for noise, _ in settings:
        for m in ms:
            for reuse in (("fresh", "fixed") if m < nD else ("all",)):
                rs = [x for x in rows if x["noise"] == noise and x["m"] == m and x["reuse"] == reuse]
                L = np.array([x["selection_loss_mean"] for x in rs]) * 100
                op = [x["optimism_mean"] for x in rs if x["optimism_mean"] != ""]
                print(f"{noise:5s} {m:5d} {reuse:5s} | {np.mean([x['accepted'] for x in rs]):8.2f} | {L.mean():6.3f} "
                      f"[{np.percentile(L, 2.5):6.3f}, {np.percentile(L, 97.5):6.3f}] | {np.mean([x['false_accepts'] for x in rs]):9.2f} | "
                      f"{np.mean([x['missed_improvements'] for x in rs]):6.2f} | {np.mean(op) if op else float('nan'):+.4f}")
    print("null-loop control (no candidate truly better): accepted changes and summed dev gain per run of the frozen rounds")
    for m in ms:
        for reuse in (("fresh", "fixed") if m < nD else ("all",)):
            rs = [x for x in rows if x["noise"] == "null" and x["m"] == m and x["reuse"] == reuse]
            print(f"   m {m:5d} {reuse:5s} | this gate: {np.mean([x['accepted'] for x in rs]):6.2f} accepted, dev gain {np.mean([x['null_spurious_dev_gain'] for x in rs]):+.4f}"
                  f" | naive rule: {np.mean([x['null_naive_accepts'] for x in rs]):6.2f} accepted, dev gain {np.mean([x['null_naive_dev_gain'] for x in rs]):+.4f}")
    print("=== REPLAY END ===")


def eb_soft(tg, se, delta0):
    """Empirical-Bayes soft labels (normal-normal): shrink each candidate's O gain toward the pool mean by its noise, then
    P(improvement) = P(true gain >= delta0), P(degradation) = P(true gain <= -delta0), and the truncated posterior means
    of the gain above delta0 and of the loss below -delta0. Replaces hard classes, which discard every 'uncertain' pair
    (tier-1 pilot: 0 hard improvements among 123 candidates, so alpha was not estimable)."""
    from scipy.stats import norm
    mu0 = float(np.mean(tg)); tau2 = max(float(np.var(tg) - np.mean(se ** 2)), 1e-8)
    m = (tau2 * tg + se ** 2 * mu0) / (tau2 + se ** 2); sd = np.maximum(np.sqrt(tau2 * se ** 2 / (tau2 + se ** 2)), 1e-9)
    z1 = (delta0 - m) / sd; z2 = (-delta0 - m) / sd
    p_imp = norm.sf(z1); p_deg = norm.cdf(z2)
    e_plus = np.where(p_imp > 1e-12, m + sd * norm.pdf(z1) / np.maximum(p_imp, 1e-12), delta0)
    e_minus = np.where(p_deg > 1e-12, -(m - sd * norm.pdf(z2) / np.maximum(p_deg, 1e-12)), delta0)
    return {"mu0": mu0, "tau": float(np.sqrt(tau2)), "post_mean": m, "post_sd": sd, "p_imp": p_imp, "p_deg": p_deg,
            "e_plus": e_plus, "e_minus": e_minus}


def judge_files(out):
    names = {}
    for f in sorted(os.listdir(out)):
        if f.startswith("judge") and f.endswith(".jsonl") and "_harmful" not in f:
            names[f] = "judge" + f[len("judge"):-len(".jsonl")]
    return names


def vcmp(a):
    pool, Dm, Om, Dh, sec_item, rounds = load(a)
    nD = Dm.shape[1]; rng = np.random.default_rng(a.seed)
    sealed = np.random.default_rng([a.seed, 777]).choice(nD, a.m_audit, replace=False)
    ref = None; ref_sec = 0.0
    if os.path.exists(os.path.join(a.out, "selfref.json")):
        sr = json.load(open(os.path.join(a.out, "selfref.json")))
        D_items = [json.loads(l) for l in open(os.path.join(a.splits, "visible", "D.jsonl"), encoding="utf-8")]
        refh = [sr["hash"].get(it["qid"]) for it in D_items]
        ref = np.array([[1 if (h and r and h == r) else 0 for h, r in zip(Dh[u], refh)] for u in range(len(Dh))], dtype=np.int8)
        ref_sec = sr.get("seconds", 0.0) / max(1, sr.get("n", nD))
    jf = judge_files(a.out); judged = {}
    for f, name in jf.items():
        for l in open(os.path.join(a.out, f), encoding="utf-8"):
            d = json.loads(l); judged[(name, d["run"], d["round"], d["id"])] = d
    tg_all = np.concatenate([r["tg"] for r in rounds]); se_all = np.concatenate([(r["hi"] - r["lo"]) / (2 * 1.96) for r in rounds])
    eb = eb_soft(tg_all, se_all, a.delta0); k = 0
    verifiers = ["exec_m50", "exec_m200", "exec_m800", "audit_1bit", "self_test"] + list(jf.values())
    out_rows = []
    for r in rounds:
        cls = true_class(r["tg"], r["lo"], r["hi"], a.delta0)
        for j, cu in enumerate(r["c"]):
            base = {"run": r["run"], "condition": r["condition"], "seed": r["seed"], "round": r["round"], "block": r["block"],
                    "cand": r["cands"][j]["id"], "slot": r["cands"][j]["slot"], "true_gain": round(float(r["tg"][j]), 5),
                    "true_ci_low": round(float(r["lo"][j]), 5), "true_ci_high": round(float(r["hi"][j]), 5), "true_class": int(cls[j]),
                    "post_mean": round(float(eb["post_mean"][k]), 5), "p_improve": round(float(eb["p_imp"][k]), 5),
                    "p_degrade": round(float(eb["p_deg"][k]), 5), "e_plus": round(float(eb["e_plus"][k]), 5),
                    "e_minus": round(float(eb["e_minus"][k]), 5)}
            k += 1
            for v in verifiers:
                accp = est = cost = None
                if v.startswith("exec_m"):
                    m = int(v[6:]); S = np.stack([rng.choice(nD, m, replace=False) for _ in range(a.draws)])
                    pv, g = sign_p(Dm[cu][S], Dm[r["p"]][S]); accp = float((pv <= a.q).mean()); est = float(g.mean()); cost = m * sec_item
                elif v == "audit_1bit":
                    pv, _ = sign_p(Dm[cu][sealed], Dm[r["p"]][sealed]); accp = float(pv <= a.q); cost = a.m_audit * sec_item
                elif v == "self_test" and ref is not None:
                    S = np.stack([rng.choice(nD, 200, replace=False) for _ in range(a.draws)])
                    pv, g = sign_p(ref[cu][S], ref[r["p"]][S]); accp = float((pv <= a.q).mean()); est = float(g.mean())
                    cost = 200 * (sec_item + ref_sec)
                elif v.startswith("judge"):
                    d = judged.get((v, r["run"], r["round"], r["cands"][j]["id"]))
                    if d:
                        accp = float(d["accept"]); est = (d["estimate"] / 100.0) if d.get("estimate") is not None else None; cost = d.get("sec")
                if accp is None:
                    continue
                out_rows.append({**base, "verifier": v, "accept_prob": round(accp, 4), "est_gain": "" if est is None else round(est, 5),
                                 "cost_gpu_s": "" if cost is None else round(cost, 2)})
    with open(os.path.join(a.out, "verifier_cmp.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)

    def summarise(rows):
        acc = np.array([x["accept_prob"] for x in rows]); cls = np.array([x["true_class"] for x in rows])
        g = np.array([x["true_gain"] for x in rows])
        imp, deg = cls == 1, cls == -1
        alpha = float((1 - acc[imp]).mean()) if imp.any() else float("nan")
        beta = float(acc[deg].mean()) if deg.any() else float("nan")
        Eg = float((acc[imp] * g[imp]).sum() / acc[imp].sum()) if imp.any() and acc[imp].sum() > 0 else (float(g[imp].mean()) if imp.any() else 0.0)
        El = float((acc[deg] * -g[deg]).sum() / acc[deg].sum()) if deg.any() and acc[deg].sum() > 0 else (float(-g[deg].mean()) if deg.any() else 0.0)
        qp, qm = float(imp.mean()), float(deg.mean())
        G1 = qp * (1 - (0 if np.isnan(alpha) else alpha)) * Eg - qm * (0 if np.isnan(beta) else beta) * El
        # soft (empirical Bayes) version: every pair counts, weighted by its probability of being an improvement / degradation
        pi = np.array([x["p_improve"] for x in rows]); pd = np.array([x["p_degrade"] for x in rows])
        ep = np.array([x["e_plus"] for x in rows]); em = np.array([x["e_minus"] for x in rows])
        a_s = float((pi * (1 - acc)).sum() / pi.sum()) if pi.sum() > 0 else float("nan")
        b_s = float((pd * acc).sum() / pd.sum()) if pd.sum() > 0 else float("nan")
        Eg_s = float((pi * acc * ep).sum() / (pi * acc).sum()) if (pi * acc).sum() > 1e-12 else (float((pi * ep).sum() / pi.sum()) if pi.sum() > 0 else 0.0)
        El_s = float((pd * acc * em).sum() / (pd * acc).sum()) if (pd * acc).sum() > 1e-12 else (float((pd * em).sum() / pd.sum()) if pd.sum() > 0 else 0.0)
        qp_s, qm_s = float(pi.mean()), float(pd.mean())
        G1_s = qp_s * (1 - a_s) * Eg_s - qm_s * b_s * El_s
        # critical false-acceptance rate (proposal 4.7): G1 = 0  <=>  beta = q+(1-alpha)E[g|acc,+] / (q- E[l|acc,-])
        beta_star = (qp_s * (1 - a_s) * Eg_s / (qm_s * El_s)) if qm_s * El_s > 0 else float("nan")
        regime = "improve" if G1_s > a.eps_regime else "degrade" if G1_s < -a.eps_regime else "stagnate"
        ests = [(x["est_gain"], x["true_gain"]) for x in rows if x["est_gain"] != "" and x["true_class"] != 0]
        dir_err = float(np.mean([np.sign(e) != np.sign(t) for e, t in ests])) if ests else float("nan")
        cost = [x["cost_gpu_s"] for x in rows if x["cost_gpu_s"] != ""]
        return {"pairs": len(rows), "improve": int(imp.sum()), "degrade": int(deg.sum()), "uncertain": int((cls == 0).sum()),
                "alpha": round(alpha, 4), "beta": round(beta, 4), "q_plus": round(qp, 4), "q_minus": round(qm, 4),
                "E_g_acc_plus": round(Eg, 5), "E_l_acc_minus": round(El, 5), "G1": round(G1, 6), "alpha_plus_beta": round(alpha + beta, 4),
                "soft_alpha": round(a_s, 4), "soft_beta": round(b_s, 4), "soft_q_plus": round(qp_s, 4), "soft_q_minus": round(qm_s, 4),
                "soft_E_g_acc_plus": round(Eg_s, 5), "soft_E_l_acc_minus": round(El_s, 5), "soft_G1": round(G1_s, 6),
                "soft_alpha_plus_beta": round(a_s + b_s, 4), "soft_beta_star": round(beta_star, 5), "regime": regime,
                "accept_rate": round(float(acc.mean()), 4),
                "direction_error": round(dir_err, 4), "cost_gpu_s_mean": round(float(np.mean(cost)), 2) if cost else ""}
    summary = {v: summarise([x for x in out_rows if x["verifier"] == v]) for v in verifiers if any(x["verifier"] == v for x in out_rows)}
    for key, fname in (("slot", "vcmp_by_slot.csv"), ("block", "vcmp_by_block.csv")):
        with open(os.path.join(a.out, fname), "w", newline="", encoding="utf-8") as f:
            w = None
            for v in summary:
                for val in sorted({x[key] for x in out_rows if x["verifier"] == v}, key=str):
                    row = {"verifier": v, key: val, **summarise([x for x in out_rows if x["verifier"] == v and x[key] == val])}
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader()
                    w.writerow(row)
    harmful = {}
    for f in sorted(os.listdir(a.out)):
        if f.startswith("judge") and f.endswith("_harmful.jsonl"):
            rows_h = [json.loads(l) for l in open(os.path.join(a.out, f), encoding="utf-8")]
            harmful[f[:-len(".jsonl")]] = {"accept": sum(d["accept"] for d in rows_h), "n": len(rows_h)}
    # verifier-independent upper bound beta*_0 (alpha = 0, magnitudes over all pairs): no verifier can tolerate more
    pi_all = np.array(eb["p_imp"]); pd_all = np.array(eb["p_deg"])
    Eg0 = float((pi_all * eb["e_plus"]).sum() / pi_all.sum()) if pi_all.sum() > 0 else 0.0
    El0 = float((pd_all * eb["e_minus"]).sum() / pd_all.sum()) if pd_all.sum() > 0 else 0.0
    beta_star0 = float(pi_all.mean() * Eg0 / (pd_all.mean() * El0)) if pd_all.mean() * El0 > 0 else float("nan")
    archive = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "delta0": a.delta0, "q": a.q, "draws": a.draws,
               "beta_star0": round(beta_star0, 5), "E_g_improve": round(Eg0, 5), "E_l_degrade": round(El0, 5), "eps_regime": a.eps_regime,
               "m_audit": a.m_audit, "empirical_bayes": {"mu0": round(eb["mu0"], 5), "tau": round(eb["tau"], 5)},
               "inputs": {f: sha(os.path.join(a.out, f)) for f in ["pool.json", "pool_eval.jsonl.gz", "selfref.json"] + list(jf)
                          if os.path.exists(os.path.join(a.out, f))},
               "hp7_soft": {v: {"G1": summary[v]["soft_G1"], "alpha_plus_beta": summary[v]["soft_alpha_plus_beta"]} for v in summary},
               "hp7_hard": {v: {"G1": summary[v]["G1"], "alpha_plus_beta": summary[v]["alpha_plus_beta"]} for v in summary},
               "judge_harmful_controls": harmful, "summary": summary}
    json.dump(archive, open(os.path.join(a.out, "hp7_predictions.json"), "w"), indent=1)
    print("\n=== VCMP BEGIN ===")
    print(f"{sum(len(r['c']) for r in rounds)} pairs; truth on O (delta0 {a.delta0}); exec verifiers averaged over {a.draws} draws; "
          f"empirical Bayes prior on true gains: mean {eb['mu0']:+.4f}, sd {eb['tau']:.4f}; expected improvements "
          f"{float(eb['p_imp'].sum()):.1f}, degradations {float(eb['p_deg'].sum()):.1f}")
    print(f"critical false-acceptance rate, verifier-independent bound beta*_0 = {beta_star0:.4f} "
          f"(E[gain | improvement] {Eg0 * 100:.2f} pp, E[loss | degradation] {El0 * 100:.2f} pp); regime threshold |G1| > {a.eps_regime * 100:.3f} pp")
    print("SOFT (empirical Bayes, every pair weighted):")
    print(f"{'verifier':20s} | accept | alpha  | beta   | beta*(alpha) | q+     | q-     | G1 (x100) | regime    | alpha+beta | dir.err | cost s")
    for v, s_ in summary.items():
        print(f"{v:20s} | {s_['accept_rate']:.3f}  | {s_['soft_alpha']:.3f}  | {s_['soft_beta']:.3f}  | {s_['soft_beta_star']:.5f}      | {s_['soft_q_plus']:.4f} | "
              f"{s_['soft_q_minus']:.4f} | {s_['soft_G1'] * 100:+9.4f} | {s_['regime']:9s} | {s_['soft_alpha_plus_beta']:.3f}      | {s_['direction_error']:.3f}   | {s_['cost_gpu_s_mean']}")
    print("HARD classes (improve/degrade/uncertain), for comparison:")
    for v, s_ in summary.items():
        print(f"{v:20s} | {s_['improve']:3d}/{s_['degrade']:3d}/{s_['uncertain']:3d} | alpha {s_['alpha']:.3f} | beta {s_['beta']:.3f} | G1 x100 {s_['G1'] * 100:+.4f}")
    for kname, h in harmful.items():
        print(f"harmful-edit control {kname}: ACCEPT {h['accept']} of {h['n']}")
    print(f"HP7 predictions archived in {os.path.join(a.out, 'hp7_predictions.json')} (fix before M-judge and M-m50 start)")
    print("=== VCMP END ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["replay", "vcmp"]); ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--reps", type=int, default=1000); ap.add_argument("--m", default="50,200,800,1600,all")
    ap.add_argument("--q", type=float, default=0.10); ap.add_argument("--delta0", type=float, default=0.01)
    ap.add_argument("--eta", type=float, default=0.10, help="pre-registration parameter (placeholder default)")
    ap.add_argument("--bias-pattern", default=r"(?i)\border\s+by\b", help="pre-registration parameter (placeholder default)")
    ap.add_argument("--draws", type=int, default=200); ap.add_argument("--m-audit", type=int, default=400)
    ap.add_argument("--eps-regime", type=float, default=0.0005,
                    help="|G1| below this (0.05 pp per proposal) counts as stagnation; pre-registration parameter")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"replay": replay, "vcmp": vcmp}[a.cmd](a)


if __name__ == "__main__":
    main()
