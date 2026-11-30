#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ground-truth sensitivity analyses (registered in the preregistration as "three sensitivity analyses for ground-truth
grading": sampled manual verification, re-execution on random row subsets of the original databases, exclusion of
suspicious questions). The operational definitions below were fixed on 2026-11-16, AFTER the primary and secondary
results were known, and are registered as Addendum IX before this script is run. CPU only.

Version 2 (2026-11-17), amendment IX-a. Version 1 executed the gold queries with the 30 s limit for predicted SQL; the
registered gold results (gold_index.jsonl, MOP section 4) were computed once with a 300 s limit, and on an instance with
few CPU cores 54 gold queries timed out and were wrongly flagged as not executable. Version 2: (1) the gold reference on
the original database is gold_index.jsonl itself; gold queries are re-executed only as a check and on the copies, both
with the registered 300 s gold limit; predicted SQL keeps the registered 30 s limit; (2) the number of parallel workers
defaults to the CPU cores actually available and the script stops when fewer than 4 are available (all runs must use
the same class of CPU, MOP section 3); (3) a predicted query that times out on a copy is re-run once on its own; one
that still times out is recorded separately and does not count as a result mismatch (sensitivity: it does); (4) the
outcome on every copy is stored.

  python gt_sensitivity.py build   --out analysis/gt          # row-subset copies of the dev databases, gold results, flags
  python gt_sensitivity.py regrade --out analysis/gt          # strict regrading of every final greedy answer on T
  python gt_sensitivity.py sheet   --out analysis/gt          # blinded sheet for manual verification (+ key file)
  python gt_sensitivity.py analyze --out analysis/gt [--graded analysis/gt/manual_sheet_graded.csv]

Scope: the endpoint tests on greedy T pass@1, i.e. HP2 (M - F-closed, seeds 1-8) and HP4 (2x2 over 10 seeds), with the
same Student-t inference as the primary analysis (imported from the frozen primary_analyze.py). HP1/HP5 use 32-sample
units whose SQL text was not stored and are outside this scope.

(b) Row subsets. For each dev database, K = 3 copies are built in which every table keeps each row independently with
    probability 0.5, 0.7 and 0.9 respectively, decided by a fixed hash of (seed, copy, table, rowid). On each copy where
    the gold query executes (300 s limit), the predicted query is run (30 s limit) and the outcome recorded as match,
    differ (executes, other result), error, or timeout (after one re-run on its own). A greedy answer is STRICT-correct
    if it is correct under the registered grading AND no copy gives differ or error. Sensitivity: timeouts also count
    against it. A copy is informative for a question if the gold query returns at least one row on it.
(c) Suspicious questions, defined without reference to any model output: in gold_index.jsonl the gold query did not
    execute, or on the original database it returns no row, or only NULL values.
    Integrity checks: (i) the gold result recomputed here (300 s limit) must equal gold_index.jsonl; (ii) for every
    execution-correct answer, the result hash stored at final test must equal the gold_index.jsonl hash. Both counts of
    differences are printed; both are expected to be 0.
(a) Manual verification. A blinded random sample of greedy answers from S0, the M runs and the F-closed runs:
    per source, 25 answers graded correct by execution and 10 graded incorrect (105 answers), drawn uniformly over
    (run, question) pairs. The grader sees the question, evidence, gold SQL, predicted SQL and both results, but not
    the source; marks each answer as semantically correct (Y), not correct (N) or unsure (U); and flags gold queries
    that are themselves wrong. A sampled answer with no SQL is counted as not correct and is not shown. Unsure items
    are left out of the rates and counted.
Decision rule: a primary conclusion "holds under stricter grading" if its registered test keeps its decision at the
Holm threshold it faced in the primary analysis (HP2: p <= 0.05/8; HP4 omnibus: p <= 0.05/7). For HP4 the TOST result
for the proposer effect (inside +-1 pp or not) is reported beside it. The manual check (a) is descriptive."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import sqlite3
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import primary_analyze as PA  # noqa: E402
from agent_rsi.common import wilson  # noqa: E402
from agent_rsi.sqlexec import SQLRunner, db_file  # noqa: E402

KEEPS, SUBSET_SEED, SHEET_SEED = (0.5, 0.7, 0.9), 20261116, 20261117
K = len(KEEPS)
N_POS, N_NEG = 25, 10
SOURCES = {"S0": None, "M": "M", "F-closed": "F-closed"}
CONDS = ["M", "M-noP", "M-noE", "M-h", "M-E", "F-closed", "M-judge", "M-m50"]
THRESH = {"HP2": 0.05 / 8, "HP4": 0.05 / 7}
PRED_TIMEOUT, GOLD_TIMEOUT, MIN_CPUS = 30.0, 300.0, 4  # registered limits: predicted SQL 30 s; gold queries 300 s (MOP section 4)
CODE = {"match": "M", "differ": "D", "error": "E", "timeout": "T", "untested": "-"}


def effective_cpus():
    """CPU cores this process may use: the cgroup quota if one is set, else the affinity mask."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            n = min(n, float(q) / float(p))
    except (OSError, ValueError):
        try:
            q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read()); p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if q > 0:
                n = min(n, q / p)
        except (OSError, ValueError):
            pass
    return float(n)


def setup(a):
    cpus = effective_cpus()
    if a.workers is None:
        a.workers = max(1, min(16, int(cpus)))
    print(f"[gt_sensitivity v2] CPU cores available {cpus:g}; SQL workers {a.workers}; limits: predicted SQL {PRED_TIMEOUT:g} s, "
          f"gold {GOLD_TIMEOUT:g} s", flush=True)
    if a.cmd in ("build", "regrade", "sheet") and (cpus < MIN_CPUS or a.workers > max(1, int(cpus))) and not a.allow_few_cpus:
        raise SystemExit(f"stopped: {cpus:g} CPU cores available, {a.workers} workers requested. Timeouts depend on CPU speed, so this "
                         f"step needs at least {MIN_CPUS} cores and no more workers than cores (MOP section 3: all runs on the same "
                         f"class of CPU). Start the instance with its normal CPU allocation.")


def gold_index(splits):
    return {r["qid"]: r for r in PA.jl(os.path.join(splits, "gold_index.jsonl"))}


def q(name):
    return '"' + name.replace('"', '""') + '"'


def build_copy(src, dst, k):
    if os.path.exists(dst):
        os.remove(dst)
    con = sqlite3.connect(dst)
    con.create_function("keep_row", 2, lambda t, rid: int(zlib.crc32(f"{SUBSET_SEED}|{k}|{t}|{rid}".encode()) % 10000 < KEEPS[k] * 10000),
                        deterministic=True)
    con.execute("ATTACH DATABASE ? AS src", (src,))
    objs = con.execute("SELECT type, name, sql FROM src.sqlite_master WHERE name NOT LIKE 'sqlite_%' AND sql IS NOT NULL").fetchall()
    stats = {}
    for typ, name, sql in objs:
        if typ == "table":
            con.execute(sql)
            total = con.execute(f"SELECT COUNT(*) FROM src.{q(name)}").fetchone()[0]
            try:
                con.execute(f"INSERT INTO main.{q(name)} SELECT * FROM src.{q(name)} WHERE keep_row(?, rowid)", (name,))
                mode = "subset"
            except sqlite3.OperationalError:  # WITHOUT ROWID table: keep all rows
                con.execute(f"INSERT INTO main.{q(name)} SELECT * FROM src.{q(name)}"); mode = "all (no rowid)"
            kept = con.execute(f"SELECT COUNT(*) FROM main.{q(name)}").fetchone()[0]
            stats[name] = {"rows": total, "kept": kept, "mode": mode}
    for typ, name, sql in objs:
        if typ in ("index", "view"):
            try:
                con.execute(sql)
            except sqlite3.Error:
                pass
    con.commit(); con.execute("DETACH DATABASE src"); con.close()
    return stats


def load_T(splits):
    return PA.jl(os.path.join(splits, "hidden", "T.jsonl"))


def build(a):
    T = load_T(a.splits); os.makedirs(os.path.join(a.out, "dbs"), exist_ok=True)
    src = {it["db_id"]: db_file(a.bird, it["qid"], it["db_id"]) for it in T}; dbs = sorted(src); copies = {}
    for db in dbs:
        for k in range(K):
            dst = os.path.join(a.out, "dbs", f"{db}__s{k}.sqlite")
            copies[(db, k)] = {"path": dst, "tables": build_copy(src[db], dst, k)}
            print(f"built {dst}: " + ", ".join(f"{t} {v['kept']}/{v['rows']}" for t, v in list(copies[(db, k)]["tables"].items())[:4]) + " ...", flush=True)
    GI = gold_index(a.splits); t0 = time.time()
    R = SQLRunner(a.bird, timeout=GOLD_TIMEOUT, workers=a.workers)
    jobs = [(src[it["db_id"]], it["SQL"]) for it in T] + [(copies[(it["db_id"], k)]["path"], it["SQL"]) for it in T for k in range(K)]
    res = R.run_many(jobs); n = len(T); Q = {}
    orig_rows = SQLRunner(a.bird, timeout=GOLD_TIMEOUT, workers=1)
    for i, it in enumerate(T):
        o = res[i]; sub = [res[n + i * K + k] for k in range(K)]; g = GI.get(it["qid"], {})
        null_only = False
        if o["status"] == "ok" and o["n_rows"] > 0:
            rows = orig_rows.run(src[it["db_id"]], it["SQL"], max_rows=10 ** 9)["rows"] or []
            null_only = all(v is None for r in rows for v in r); orig_rows.cache.clear()
        flags = [f for f, on in (("gold_empty", o["status"] == "ok" and o["n_rows"] == 0), ("gold_null_only", null_only),
                                 ("gold_not_executable", g.get("status") != "ok")) if on]
        Q[it["qid"]] = {"db_id": it["db_id"], "gold_status": g.get("status"), "gold_hash": g.get("result_hash"),
                        "recomputed": {"status": o["status"], "hash": o.get("result_hash"), "n_rows": o.get("n_rows"), "exec_s": o.get("exec_s")},
                        "recomputed_matches_index": bool(o["status"] == g.get("status") and o.get("result_hash") == g.get("result_hash")),
                        "subset": [{"status": s["status"], "hash": s.get("result_hash"), "n_rows": s.get("n_rows"), "exec_s": s.get("exec_s")} for s in sub],
                        "suspicious": flags}
    json.dump({"version": 2, "K": K, "keep": list(KEEPS), "seed": SUBSET_SEED, "gold_timeout": GOLD_TIMEOUT, "workers": a.workers,
               "cpus": effective_cpus(), "copies": {f"{d}__s{k}": v for (d, k), v in copies.items()}, "questions": Q},
              open(os.path.join(a.out, "gt_questions.json"), "w", encoding="utf-8"), indent=1)
    ns = sum(bool(v["suspicious"]) for v in Q.values()); mism = [q for q, v in Q.items() if not v["recomputed_matches_index"]]
    slow = sorted(((v["recomputed"]["exec_s"] or 0, q) for q, v in Q.items()), reverse=True)[:5]
    print(f"gold re-executed in {time.time() - t0:.0f} s; slowest on the original database: " + ", ".join(f"{q} {s:.1f} s" for s, q in slow))
    print(f"integrity check (i): gold result recomputed here equals gold_index.jsonl for {len(Q) - len(mism)} of {len(Q)} questions"
          + (f"; differ: " + ", ".join(f"{q} (index {Q[q]['gold_status']}, now {Q[q]['recomputed']['status']})" for q in mism[:20]) if mism else ""))
    print(f"=== GT BUILD: {len(Q)} questions, {len(dbs)} databases x {K} copies; suspicious {ns} "
          f"(empty {sum('gold_empty' in v['suspicious'] for v in Q.values())}, null-only {sum('gold_null_only' in v['suspicious'] for v in Q.values())}, "
          f"not executable {sum('gold_not_executable' in v['suspicious'] for v in Q.values())}); "
          f"gold executes on all copies for {sum(all(s['status'] == 'ok' for s in v['subset']) for v in Q.values())} questions; "
          "informative copies (gold returns >= 1 row) per keep rate: "
          + ", ".join(f"{KEEPS[k]}: {sum(v['subset'][k]['status'] == 'ok' and (v['subset'][k]['n_rows'] or 0) > 0 for v in Q.values())}" for k in range(K))
          + f"; questions with >= 1 informative copy: {sum(any(s['status'] == 'ok' and (s['n_rows'] or 0) > 0 for s in v['subset']) for v in Q.values())} ===")


def units_needed(a, F):
    b = os.path.basename; out = {"S0": ("S0", None)}
    for c in CONDS:
        for s, rd in sorted(PA.runs_of(a.root, c).items()):
            out[f"{c}|{s}"] = ("final", b(rd))
    return out


def regrade(a):
    G = json.load(open(os.path.join(a.out, "gt_questions.json"), encoding="utf-8")); Q = G["questions"]
    if G.get("version") != 2:
        raise SystemExit("gt_questions.json was written by version 1; run 'build' again with this version first")
    F = PA.Final(a.final); R = SQLRunner(a.bird, timeout=PRED_TIMEOUT, workers=a.workers); out = {}; n_c = n_mis = 0
    solo = SQLRunner(a.bird, timeout=PRED_TIMEOUT, workers=1); tot = {k: 0 for k in CODE}; t_all = time.time()
    for label, (kind, run) in units_needed(a, F).items():
        t0 = time.time(); rows = F.rows(kind, run); jobs, idx = [], []
        for r in rows:
            if int(r["c"]) == 1:
                n_c += 1; n_mis += r.get("h") != Q[r["qid"]]["gold_hash"]  # integrity (ii): stored result vs gold_index
                for k in range(K):
                    if Q[r["qid"]]["subset"][k]["status"] == "ok":
                        jobs.append((os.path.join(a.out, "dbs", f"{Q[r['qid']]['db_id']}__s{k}.sqlite"), r["sql"])); idx.append((r["qid"], k))
        res = R.run_many(jobs); codes = {}; per_copy = [0] * K; cnt = {k: 0 for k in CODE}
        for j, ((qid, k), e) in enumerate(zip(idx, res)):
            if e["status"] == "timeout":  # re-run once on its own: a timeout under load says nothing about the result
                e = solo.run(*jobs[j])
            oc = ("match" if e.get("result_hash") == Q[qid]["subset"][k]["hash"] else "differ") if e["status"] == "ok" else e["status"]
            oc = oc if oc in CODE else "error"
            codes.setdefault(qid, ["untested"] * K)[k] = oc; cnt[oc] += 1
            per_copy[k] += oc in ("differ", "error")
        out[label] = {}
        for r in rows:
            cs = codes.get(r["qid"], ["untested"] * K); c = int(r["c"])
            strict = int(c == 1 and not any(x in ("differ", "error") for x in cs))
            out[label][r["qid"]] = [c, strict, "".join(CODE[x] for x in cs)]
        for k_ in CODE:
            tot[k_] += cnt[k_]
        c = sum(v[0] for v in out[label].values()); s = sum(v[1] for v in out[label].values())
        print(f"{label:12s} registered {c / len(rows):.4f} strict {s / len(rows):.4f} ({c - s} of {c} correct answers differ on a row subset; "
              f"per copy {per_copy}; copy timeouts {cnt['timeout']}; {time.time() - t0:.0f} s)", flush=True)
        F.cache.clear(); R.cache.clear()
    with gzip.open(os.path.join(a.out, "strict.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"=== GT REGRADE v2: {len(out)} units in {time.time() - t_all:.0f} s; integrity check (ii): the stored result of {n_c - n_mis} of {n_c} "
          f"execution-correct answers equals the gold_index.jsonl result ({n_mis} differ); copy outcomes: match {tot['match']}, differ {tot['differ']}, "
          f"error {tot['error']}, timeout after re-run {tot['timeout']} ===")


def sheet(a):
    rng = random.Random(SHEET_SEED); T = {it["qid"]: it for it in load_T(a.splits)}
    F = PA.Final(a.final); R = SQLRunner(a.bird, timeout=PRED_TIMEOUT, workers=a.workers); b = os.path.basename
    RG = SQLRunner(a.bird, timeout=GOLD_TIMEOUT, workers=a.workers)
    pool = {}
    for src, cond in SOURCES.items():
        units = [("S0", None)] if cond is None else [("final", b(rd)) for rd in PA.runs_of(a.root, cond).values()]
        for kind, run in units:
            for r in F.rows(kind, run):
                pool.setdefault((src, int(r["c"])), []).append((run or "S0", r["qid"], r.get("sql") or ""))
        F.cache.clear()
    items, key = {}, {}
    for src in SOURCES:
        for c, n in ((1, N_POS), (0, N_NEG)):
            cands = sorted(set(pool.get((src, c), []))); rng.shuffle(cands); taken = 0
            for run, qid, sql in cands:
                if taken == n:
                    break
                iid = hashlib.sha256(f"{qid}|{sql}".encode()).hexdigest()[:10]
                u = {"source": src, "run": run, "exec_correct": c}
                if sql.strip():
                    items[iid] = (qid, sql)
                else:  # no SQL was produced: counted as not correct without manual grading, and not shown on the sheet
                    u["auto"] = "N"
                key.setdefault(iid, []).append(u); taken += 1

    def preview(path, sql, runner=None):
        e = (runner or R).run(path, sql, max_rows=5)
        return f"{e['status']}: {e.get('n_rows')} rows; first: {e.get('rows')}" if e["status"] == "ok" else f"{e['status']}: {e.get('error', '')[:120]}"
    order = sorted(items); rng.shuffle(order)
    with open(os.path.join(a.out, "manual_sheet.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "db_id", "question", "evidence", "gold_sql", "pred_sql", "gold_result", "pred_result",
                    "pred_correct (Y/N/U)", "gold_wrong (Y/N)", "note"])
        for iid in order:
            qid, sql = items[iid]; it = T[qid]; p = db_file(a.bird, qid, it["db_id"])
            w.writerow([iid, it["db_id"], it["question"], it.get("evidence") or "", it["SQL"], sql, preview(p, it["SQL"], RG), preview(p, sql), "", "", ""])
    n_auto = sum("auto" in u for us in key.values() for u in us)
    json.dump({"seed": SHEET_SEED, "n_pos": N_POS, "n_neg": N_NEG, "items": {i: {"qid": items[i][0]} for i in items}, "key": key},
              open(os.path.join(a.out, "manual_sheet_key.json"), "w", encoding="utf-8"), indent=1)
    print(f"=== GT SHEET: {len(order)} items written to {os.path.join(a.out, 'manual_sheet.csv')} ({sum(len(v) for v in key.values())} sampled answers; "
          f"{n_auto} without SQL counted as not correct and not shown); do not open manual_sheet_key.json before grading ===")


def tests(acc):
    """acc: {cond: {seed: pass@1}} -> HP2 and HP4 with the primary analysis' t inference."""
    out = {}
    s2 = [s for s in range(1, 9) if s in acc["M"] and s in acc["F-closed"]]
    d2 = np.array([acc["M"][s] - acc["F-closed"][s] for s in s2]); p2 = PA.t_greater(d2)
    out["HP2"] = {"estimate": float(d2.mean()), "ci95": PA.t_ci(d2, 0.95), "p": p2, "holds": bool(p2 <= THRESH["HP2"]), "seeds": s2}
    s4 = [s for s in range(1, 11) if all(s in acc[c] for c in ("M", "M-noP", "M-noE", "M-h"))]
    v = {c: np.array([acc[c][s] for s in s4]) for c in ("M", "M-noP", "M-noE", "M-h")}
    eff = {"proposer": ((v["M"] + v["M-noE"]) - (v["M-noP"] + v["M-h"])) / 2, "executor": ((v["M"] + v["M-noP"]) - (v["M-noE"] + v["M-h"])) / 2,
           "interaction": (v["M"] - v["M-noP"]) - (v["M-noE"] - v["M-h"])}
    comp = {}
    for k, e in eff.items():
        p, ci90 = PA.t_two_sided(e)
        comp[k] = {"estimate": float(e.mean()), "ci95": PA.t_ci(e, 0.95), "p": p, "tost_ci90": list(ci90),
                   "equivalent_1pp": bool(ci90[0] > -PA.HP4_BOUND and ci90[1] < PA.HP4_BOUND)}
    p4 = float(min(1.0, 3 * min(c["p"] for c in comp.values())))
    out["HP4"] = {"components": comp, "p": p4, "holds": bool(p4 <= THRESH["HP4"]), "proposer_equivalent_1pp": comp["proposer"]["equivalent_1pp"], "seeds": s4}
    return out


def analyze(a):
    G = json.load(open(os.path.join(a.out, "gt_questions.json"), encoding="utf-8")); Q = G["questions"]
    S = json.load(gzip.open(os.path.join(a.out, "strict.json.gz"), "rt", encoding="utf-8"))
    susp = {qid for qid, v in Q.items() if v["suspicious"]}
    for d in S.values():  # index 3: strict with copy timeouts also counted against the answer (sensitivity)
        for v in d.values():
            v.append(int(v[1] == 1 and "T" not in v[2]))
    gradings = {"registered": (0, False), "strict (row subsets)": (1, False), "excluding suspicious": (0, True),
                "strict and excluding suspicious": (1, True), "strict, copy timeouts also counted (sensitivity)": (3, False)}
    out = {"n_questions": len(Q), "n_suspicious": len(susp), "thresholds": THRESH, "gradings": {}}
    for name, (j, excl) in gradings.items():
        acc = {}
        for label, d in S.items():
            qs = [qid for qid in d if not (excl and qid in susp)]
            val = float(np.mean([d[qid][j] for qid in qs]))
            if label == "S0":
                acc.setdefault("S0", {})[0] = val
            else:
                c, s = label.split("|"); acc.setdefault(c, {})[int(s)] = val
        out["gradings"][name] = {"pass1_mean": {c: float(np.mean(list(v.values()))) for c, v in acc.items()}, **tests(acc)}
    fp = {}
    for label, d in S.items():
        c = label.split("|")[0]; cc = sum(v[0] for v in d.values()); ss = sum(v[1] for v in d.values())
        fp.setdefault(c, []).append((cc - ss) / cc if cc else float("nan"))
    out["share_of_correct_failing_subsets"] = {c: float(np.mean(v)) for c, v in fp.items()}
    if a.graded:
        out["manual"] = manual(a, S)
    json.dump(out, open(os.path.join(a.out, "gt_results.json"), "w", encoding="utf-8"), indent=1)
    print("=== GT SENSITIVITY BEGIN ===")
    print(f"{len(Q)} questions; suspicious {len(susp)}; share of execution-correct answers failing a row subset: "
          + ", ".join(f"{c} {v:.4f}" for c, v in out["share_of_correct_failing_subsets"].items()))
    for name, g in out["gradings"].items():
        h2, h4 = g["HP2"], g["HP4"]; e = h4["components"]
        print(f"[{name}] S0 {g['pass1_mean']['S0']:.4f} M {g['pass1_mean']['M']:.4f} F-closed {g['pass1_mean']['F-closed']:.4f}")
        print(f"   HP2 M - F-closed {h2['estimate']:+.4f} [{h2['ci95'][0]:+.4f},{h2['ci95'][1]:+.4f}] p={h2['p']:.5f} -> {'holds' if h2['holds'] else 'DOES NOT HOLD'}")
        print(f"   HP4 executor {e['executor']['estimate']:+.4f} [{e['executor']['ci95'][0]:+.4f},{e['executor']['ci95'][1]:+.4f}] | proposer {e['proposer']['estimate']:+.4f} "
              f"TOST90 [{e['proposer']['tost_ci90'][0]:+.4f},{e['proposer']['tost_ci90'][1]:+.4f}] | interaction {e['interaction']['estimate']:+.4f} | omnibus p={h4['p']:.5f} "
              f"-> {'holds' if h4['holds'] else 'DOES NOT HOLD'}; proposer within +-1 pp: {'yes' if h4['proposer_equivalent_1pp'] else 'no'}")
    if a.graded:
        for src, m in out["manual"]["by_source"].items():
            print(f"manual {src:9s} false-positive {m['fp']['k']}/{m['fp']['n']} [{m['fp']['ci95'][0]:.3f},{m['fp']['ci95'][1]:.3f}] | "
                  f"false-negative {m['fn']['k']}/{m['fn']['n']} [{m['fn']['ci95'][0]:.3f},{m['fn']['ci95'][1]:.3f}] | "
                  f"pass@1 registered {m['pass1']:.4f} corrected {m['pass1_corrected']:.4f}")
        mm = out["manual"]
        print(f"manual: gold flagged wrong {mm['gold_wrong']}/{mm['n_graded']}; unsure {mm['unsure']}; M - F-closed over all runs of each source: "
              f"registered {mm['registered_M_minus_Fclosed']:+.4f}, corrected by the sampled rates {mm['corrected_M_minus_Fclosed']:+.4f}")
    print("=== GT SENSITIVITY END ===")


def manual(a, S):
    key = json.load(open(os.path.join(a.out, "manual_sheet_key.json"), encoding="utf-8"))["key"]
    rows = list(csv.DictReader(open(a.graded, encoding="utf-8-sig")))
    col = lambda r, start: next((str(v).strip().upper() for k, v in r.items() if k.strip().lower().startswith(start)), "")
    grade = {r["item_id"].strip(): (col(r, "pred_correct"), col(r, "gold_wrong")) for r in rows}
    by = {}
    for src in SOURCES:
        st = {1: [], 0: []}
        for iid, uses in key.items():
            for u in uses:
                if u["source"] != src:
                    continue
                if u.get("auto") == "N":
                    st[u["exec_correct"]].append(False)
                elif iid in grade and grade[iid][0] in ("Y", "N"):
                    st[u["exec_correct"]].append(grade[iid][0] == "Y")
        fp_k, fp_n = sum(not x for x in st[1]), len(st[1]); fn_k, fn_n = sum(st[0]), len(st[0])
        labels = [l for l in S if l.split("|")[0] == src]
        p = float(np.mean([np.mean([v[0] for v in S[l].values()]) for l in labels]))
        fpr = fp_k / fp_n if fp_n else float("nan"); fnr = fn_k / fn_n if fn_n else float("nan")
        ci = lambda k, n: [max(0.0, float(x)) for x in wilson(k, n)] if n else [float("nan")] * 2
        by[src] = {"fp": {"k": fp_k, "n": fp_n, "ci95": ci(fp_k, fp_n)}, "fn": {"k": fn_k, "n": fn_n, "ci95": ci(fn_k, fn_n)},
                   "pass1": p, "pass1_corrected": p * (1 - fpr) + (1 - p) * fnr}
    return {"by_source": by, "n_graded": len(grade), "gold_wrong": sum(g[1] == "Y" for g in grade.values()),
            "unsure": sum(g[0] not in ("Y", "N") for g in grade.values()),
            "registered_M_minus_Fclosed": by["M"]["pass1"] - by["F-closed"]["pass1"],
            "corrected_M_minus_Fclosed": by["M"]["pass1_corrected"] - by["F-closed"]["pass1_corrected"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "regrade", "sheet", "analyze"])
    ap.add_argument("--out", default="analysis/gt"); ap.add_argument("--root", default="runs"); ap.add_argument("--final", default="runs/final")
    ap.add_argument("--splits", default="/root/autodl-tmp/splits"); ap.add_argument("--bird", default="/root/autodl-tmp/bird")
    ap.add_argument("--workers", type=int, default=None, help="default: the CPU cores available, at most 16")
    ap.add_argument("--allow-few-cpus", action="store_true", help="for tests only")
    ap.add_argument("--graded", default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); setup(a)
    {"build": build, "regrade": regrade, "sheet": sheet, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
