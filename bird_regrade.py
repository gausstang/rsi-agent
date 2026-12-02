#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exploratory analysis E6, post hoc (entered in the preregistration log on 2026-12-02, before this script was run):
greedy T pass@1 graded with the comparison rule of the official BIRD evaluation script.

The registered grader (agent_rsi.common.result_hash, used by final_test.py) compares the predicted and the gold result as
sets of rows, each row in its text representation repr(tuple(row)). The official BIRD script (evaluation.py, execute_sql)
compares set(predicted_rows) == set(gold_rows), under which values that are equal in Python but differ in type, such as
1 and 1.0, count as the same. Every answer that the registered rule accepts, the official rule accepts, so re-grading
can only turn wrong answers into correct ones. E6 measures how many do, and whether HP2 and HP4 keep their decisions.

Read-only and CPU only. It reads runs/final (plan.json and the final-test units, through the frozen primary_analyze.Final),
the splits and the BIRD databases (opened read-only by agent_rsi.sqlexec), and writes only under --out, which must lie
outside the runs, splits and BIRD folders.

  python bird_regrade.py --out analysis/e6_bird_rule 2>&1 | tee analysis/e6_bird_rule_console.txt

1. Gold. Every gold query of T is executed on its original database with the registered 300 s limit; all rows are kept.
   A gold result whose hash differs from gold_index.jsonl (queries that use the current date) is marked "changed".
2. Answers. For S0 and the final configuration of every run of M, M-noP, M-noE, M-h, M-E, F-closed, M-judge and M-m50,
   the archived greedy SQL (field "sql" of the final-test unit) is re-executed on the original database with the
   registered 30 s limit, through the connections of the same agent_rsi.sqlexec.SQLRunner (read-only, same text
   decoding, same progress-handler time limit); a query that times out is re-run once on its own.
3. Self-check. The registered grade is recomputed from the re-executed result (status ok and hash equal to the
   gold_index.jsonl hash) and compared with the archived grade "c". A difference is explained when the re-executed
   result hash differs from the archived hash "h" or the query timed out. Any unexplained difference stops the script
   (exit code 2) after it writes the self-check report and before it computes any test.
4. Official-rule grade. An archived correct answer stays correct; the script also checks that the official rule accepts
   it. An archived wrong answer becomes correct only if set(predicted rows) == set(gold rows) AND its re-executed result
   equals the archived one (same hash) AND the gold result is unchanged. Answers that the official rule accepts but that
   fail either of the last two conditions keep their archived grade and are counted as "not re-gradable".
5. Tests, under the registered grades (from the archive) and the official-rule grades, with the Student-t functions of the
   frozen primary_analyze.py through gt_sensitivity.tests: HP2 (M - F-closed, seeds 1-8) and HP4 (2x2, seeds 1-10;
   omnibus and the TOST for the proposer effect at +-1 pp); exploratory paired M - M-E (seeds 1-8) and M - S0 (seeds 1-10).
Decision rule: HP2 and HP4 keep their decisions under the official comparison rule if their tests pass at the Holm
thresholds they faced in the primary analysis (HP2 0.05/8, HP4 0.05/7); the proposer effect is reported as inside or
outside +-1 pp. E6 enters no test family and changes no registered decision."""
import argparse
import gzip
import hashlib
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FROZEN = {  # files this script imports, with the SHA-256 they carry in the public repository (release 1.0.0)
    "primary_analyze.py": "c53af4fcb22fac27db4042e6588821498e93592c628ecd745bd7529bacda588a",
    "gt_sensitivity.py": "5e8eca62e6b78214581ce3a6144dfbd845637d99182aff025d7d2e258db84518",
    "agent_rsi/common.py": "974091ca46fca1cbdda9fc1048c9b7fe9f2f952a8d02a2c6354d00f7b2555f4f",
    "agent_rsi/sqlexec.py": "1f6240f77287a1c29faa6ec9c49fcda390251fee7a76744e4289bb3518b99d52",
}
CONDS = ["M", "M-noP", "M-noE", "M-h", "M-E", "F-closed", "M-judge", "M-m50"]
MAX_EXAMPLES = 5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_frozen():
    bad = [(f, sha256(os.path.join(HERE, f))) for f in FROZEN if sha256(os.path.join(HERE, f)) != FROZEN[f]]
    if bad:
        raise SystemExit("stopped: these files differ from release 1.0.0: " + ", ".join(f"{f} (now {h})" for f, h in bad))


def inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([path, root]) == root


def execute(R, path, sql):
    """Execute as agent_rsi.sqlexec.SQLRunner.run does (its connection, its time limit), keeping all rows."""
    con = R._conn(path)
    deadline = time.time() + R.timeout
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    t = time.time()
    try:
        rows = con.execute(sql).fetchall()
        return {"status": "ok", "exec_s": round(time.time() - t, 4), "n_rows": len(rows), "rows": rows}
    except sqlite3.OperationalError as e:
        return {"status": "timeout" if "interrupt" in str(e).lower() else "error", "exec_s": round(time.time() - t, 4)}
    except Exception:
        return {"status": "error", "exec_s": round(time.time() - t, 4)}


def norm(v):
    return int(v) if isinstance(v, float) and v.is_integer() else v


def kind_of_difference(pred, gold):
    """Why the registered rule rejects a pair that the official rule accepts."""
    np_ = {repr(tuple(norm(v) for v in r)) for r in pred}
    ng = {repr(tuple(norm(v) for v in r)) for r in gold}
    return "integer-valued float vs integer" if np_ == ng else "other"


def grade_unit(R, solo, bird, items, gold, rows, result_hash, db_file):
    """Returns {qid: [c_archived, c_recomputed, official_raw, c_official, flag]} and examples of flips."""
    jobs = []
    for r in rows:
        sql = r.get("sql") or ""
        if sql.strip():
            jobs.append((r["qid"], db_file(bird, r["qid"], items[r["qid"]]["db_id"]), sql))
    jobs.sort(key=lambda j: j[1])

    def work(j):
        qid, path, sql = j
        e = execute(R, path, sql)
        if e["status"] == "timeout":
            e = execute(solo, path, sql)
        g = gold[qid]
        out = {"status": e["status"]}
        if e["status"] == "ok":
            out["hash"] = result_hash(e["rows"])
            out["official"] = int(g["status"] == "ok" and set(e["rows"]) == g["set"])
            if out["official"] and out["hash"] != g["index_hash"]:
                out["kind"] = kind_of_difference(e["rows"], g["rows"])
                out["example"] = {"pred": [repr(x) for x in e["rows"][:3]], "gold": [repr(x) for x in g["rows"][:3]]}
        return qid, out

    with ThreadPoolExecutor(max_workers=R.workers) as ex:
        res = dict(ex.map(work, jobs, chunksize=4))
    grades, examples = {}, []
    for r in rows:
        qid, c, h = r["qid"], int(r["c"]), r.get("h")
        e = res.get(qid, {"status": "no_sql"}); g = gold[qid]
        c_re = int(e["status"] == "ok" and g["index_status"] == "ok" and e.get("hash") == g["index_hash"])
        same_pred = e["status"] == "ok" and e.get("hash") == h
        off = e.get("official", 0)
        if c == 1:
            c_off, flag = 1, ("" if off == 1 or not same_pred or g["changed"] else "official_rejects_registered_correct")
        elif off == 1 and same_pred and not g["changed"]:
            c_off, flag = 1, "flip"
            if len(examples) < MAX_EXAMPLES:
                examples.append({"qid": qid, "kind": e.get("kind"), **e.get("example", {})})
        else:
            c_off, flag = 0, ("not_regradable" if off == 1 else "")
        if c_re != c:
            flag = (flag + ";" if flag else "") + ("selfcheck_explained" if (not same_pred or e["status"] == "timeout") else "selfcheck_unexplained")
        grades[qid] = [c, c_re, off, c_off, flag, e.get("kind", "")]
    return grades, examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/e6_bird_rule"); ap.add_argument("--root", default="runs")
    ap.add_argument("--final", default="runs/final"); ap.add_argument("--splits", default="/root/autodl-tmp/splits")
    ap.add_argument("--bird", default="/root/autodl-tmp/bird"); ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--allow-few-cpus", action="store_true", help="for tests only")
    a = ap.parse_args()
    for name, root in (("runs", a.root), ("final", a.final), ("splits", a.splits), ("BIRD", a.bird)):
        if inside(a.out, root):
            raise SystemExit(f"stopped: --out {a.out} lies inside the {name} folder {root}; this script writes nothing there")
    check_frozen()
    import gt_sensitivity as GT  # noqa: E402  (frozen; imported for its CPU check and tests())
    import primary_analyze as PA  # noqa: E402
    from agent_rsi.common import result_hash  # noqa: E402
    from agent_rsi.sqlexec import SQLRunner, db_file  # noqa: E402
    cpus = GT.effective_cpus(); a.workers = a.workers or max(1, min(16, int(cpus)))
    if (cpus < GT.MIN_CPUS or a.workers > max(1, int(cpus))) and not a.allow_few_cpus:
        raise SystemExit(f"stopped: {cpus:g} CPU cores, {a.workers} workers; time limits need at least {GT.MIN_CPUS} cores "
                         "and no more workers than cores (MOP section 3)")
    os.makedirs(a.out, exist_ok=True)
    print(f"[bird_regrade E6] script SHA-256 {sha256(os.path.abspath(__file__))}; frozen imports verified; "
          f"plan.json SHA-256 {sha256(os.path.join(a.final, 'plan.json'))}; CPU cores {cpus:g}; workers {a.workers}; "
          f"limits: predicted SQL {GT.PRED_TIMEOUT:g} s, gold {GT.GOLD_TIMEOUT:g} s", flush=True)

    # 1. gold
    T = GT.load_T(a.splits); items = {it["qid"]: it for it in T}; GI = GT.gold_index(a.splits)
    RG = SQLRunner(a.bird, timeout=GT.GOLD_TIMEOUT, workers=a.workers); t0 = time.time()
    gjobs = sorted(((it["qid"], db_file(a.bird, it["qid"], it["db_id"]), it["SQL"]) for it in T), key=lambda j: j[1])
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        gres = dict(ex.map(lambda j: (j[0], execute(RG, j[1], j[2])), gjobs, chunksize=4))
    gold = {}
    for qid, e in gres.items():
        gi = GI.get(qid, {}); ok = e["status"] == "ok"; rows = e.get("rows") or []
        gold[qid] = {"status": e["status"], "rows": rows, "set": set(rows) if ok else None,
                     "index_status": gi.get("status"), "index_hash": gi.get("result_hash"),
                     "changed": not (ok and gi.get("status") == "ok" and result_hash(rows) == gi.get("result_hash"))}
    n_changed = sum(g["changed"] for g in gold.values())
    print(f"gold: {len(gold)} queries executed in {time.time() - t0:.0f} s; result equal to gold_index.jsonl for "
          f"{len(gold) - n_changed}, changed or not executable {n_changed}: "
          + ", ".join(q for q, g in sorted(gold.items()) if g["changed"]), flush=True)

    # 2-4. answers
    F = PA.Final(a.final); b = os.path.basename
    units = [("S0", "S0", None)] + [(f"{c}|{s}", "final", b(rd)) for c in CONDS for s, rd in sorted(PA.runs_of(a.root, c).items())]
    R = SQLRunner(a.bird, timeout=GT.PRED_TIMEOUT, workers=a.workers)
    solo = SQLRunner(a.bird, timeout=GT.PRED_TIMEOUT, workers=1)
    G, EX = {}, {}; t_all = time.time()
    for label, kind, run in units:
        t0 = time.time(); rows = F.rows(kind, run)
        G[label], ex_ = grade_unit(R, solo, a.bird, items, gold, rows, result_hash, db_file)
        cond = label.split("|")[0]
        EX.setdefault(cond, []).extend(ex_[: max(0, MAX_EXAMPLES - len(EX.get(cond, [])))])
        v = G[label].values(); n = len(rows)
        print(f"{label:12s} registered {sum(x[0] for x in v) / n:.4f} official rule {sum(x[3] for x in v) / n:.4f} "
              f"flips {sum('flip' in x[4] for x in v)} not re-gradable {sum('not_regradable' in x[4] for x in v)} "
              f"self-check differences {sum('selfcheck' in x[4] for x in v)} ({time.time() - t0:.0f} s)", flush=True)
        F.cache.clear()
    with gzip.open(os.path.join(a.out, "e6_grades.json.gz"), "wt", encoding="utf-8") as f:
        json.dump({"columns": ["c_archived", "c_recomputed_registered", "official_raw", "c_official", "flags", "kind"],
                   "units": G}, f)
    allv = [x for d in G.values() for x in d.values()]
    selfcheck = {"answers": len(allv), "reproduced": sum(x[0] == x[1] for x in allv),
                 "explained": sum("selfcheck_explained" in x[4] for x in allv),
                 "unexplained": sum("selfcheck_unexplained" in x[4] for x in allv),
                 "official_rejects_registered_correct": sum("official_rejects_registered_correct" in x[4] for x in allv),
                 "gold_changed": sorted(q for q, g in gold.items() if g["changed"])}
    json.dump(selfcheck, open(os.path.join(a.out, "e6_selfcheck.json"), "w", encoding="utf-8"), indent=1)
    print(f"self-check: archived grade reproduced for {selfcheck['reproduced']} of {selfcheck['answers']} answers; "
          f"explained differences {selfcheck['explained']}; unexplained {selfcheck['unexplained']}; "
          f"registered-correct answers the official rule rejects {selfcheck['official_rejects_registered_correct']} "
          f"({time.time() - t_all:.0f} s)", flush=True)
    if selfcheck["unexplained"]:
        bad = [(l, q) for l, d in G.items() for q, x in d.items() if "selfcheck_unexplained" in x[4]][:20]
        print("STOPPED: unexplained self-check differences, first: " + ", ".join(f"{l} {q}" for l, q in bad))
        sys.exit(2)

    # 5. tests
    def acc_of(j):
        acc = {}
        for label, d in G.items():
            val = float(np.mean([x[j] for x in d.values()]))
            if label == "S0":
                acc["S0"] = {0: val}
            else:
                c, s = label.split("|"); acc.setdefault(c, {})[int(s)] = val
        return acc

    out = {"script_sha256": sha256(os.path.abspath(__file__)), "frozen_imports": FROZEN, "selfcheck": selfcheck,
           "thresholds": GT.THRESH, "gradings": {}, "examples": EX}
    for name, j in (("registered", 0), ("official rule", 3)):
        acc = acc_of(j); t = GT.tests(acc)
        s8 = [s for s in range(1, 9) if s in acc["M"] and s in acc["M-E"]]
        d = np.array([acc["M"][s] - acc["M-E"][s] for s in s8]); p, ci90 = PA.t_two_sided(d)
        s10 = sorted(acc["M"]); d0 = np.array([acc["M"][s] - acc["S0"][0] for s in s10])
        flips = {c: int(sum("flip" in x[4] for l, dd in G.items() if l.split("|")[0] == c for x in dd.values())) for c in ["S0"] + CONDS}
        out["gradings"][name] = {
            "pass1_mean": {c: float(np.mean(list(v.values()))) for c, v in acc.items()}, **t,
            "M_minus_ME": {"estimate": float(d.mean()), "ci95": PA.t_ci(d, 0.95), "p_two_sided": p, "tost_ci90": list(ci90),
                           "equivalent_1pp": bool(ci90[0] > -PA.HP4_BOUND and ci90[1] < PA.HP4_BOUND), "seeds": s8},
            "M_minus_S0": {"estimate": float(d0.mean()), "ci95_t": PA.t_ci(d0, 0.95), "seeds": s10},
            "per_seed_1_8": {c: {s: acc[c][s] for s in range(1, 9) if s in acc.get(c, {})} for c in ("M", "F-closed", "M-E")},
            "flips_by_condition": flips if j == 3 else None}
    json.dump(out, open(os.path.join(a.out, "e6_results.json"), "w", encoding="utf-8"), indent=1)
    print("=== E6 BEGIN ===")
    for name, g in out["gradings"].items():
        pm = g["pass1_mean"]; h2, h4 = g["HP2"], g["HP4"]; e = h4["components"]; mm = g["M_minus_ME"]
        print(f"[{name}] pass@1: " + ", ".join(f"{c} {pm[c]:.4f}" for c in ["S0"] + CONDS if c in pm))
        print(f"   HP2 M - F-closed {h2['estimate']:+.4f} [{h2['ci95'][0]:+.4f},{h2['ci95'][1]:+.4f}] p={h2['p']:.5f} -> "
              f"{'holds' if h2['holds'] else 'DOES NOT HOLD'}")
        print(f"   HP4 executor {e['executor']['estimate']:+.4f} [{e['executor']['ci95'][0]:+.4f},{e['executor']['ci95'][1]:+.4f}] | "
              f"proposer {e['proposer']['estimate']:+.4f} TOST90 [{e['proposer']['tost_ci90'][0]:+.4f},{e['proposer']['tost_ci90'][1]:+.4f}] | "
              f"interaction {e['interaction']['estimate']:+.4f} [{e['interaction']['ci95'][0]:+.4f},{e['interaction']['ci95'][1]:+.4f}] | "
              f"omnibus p={h4['p']:.5f} -> {'holds' if h4['holds'] else 'DOES NOT HOLD'}; proposer within +-1 pp: "
              f"{'yes' if h4['proposer_equivalent_1pp'] else 'no'}")
        print(f"   M - M-E {mm['estimate']:+.4f} [{mm['ci95'][0]:+.4f},{mm['ci95'][1]:+.4f}] TOST90 [{mm['tost_ci90'][0]:+.4f},"
              f"{mm['tost_ci90'][1]:+.4f}]; M - S0 {g['M_minus_S0']['estimate']:+.4f}")
        if g["flips_by_condition"]:
            print("   flips (wrong -> correct) by condition, summed over runs: "
                  + ", ".join(f"{c} {n}" for c, n in g["flips_by_condition"].items()))
    kinds = {}
    for d in G.values():
        for x in d.values():
            if "flip" in x[4]:
                kinds[x[5]] = kinds.get(x[5], 0) + 1
    print("kinds of flipped differences: " + (", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) or "none"))
    print("=== E6 END ===")


if __name__ == "__main__":
    main()
