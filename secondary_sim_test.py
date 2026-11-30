"""Adds secondary-analysis data to a world made by make_sim.py. eff = 1: every secondary effect present (HS3: equivalence
true); eff = 0: every effect absent (HS3: large shift). python make_sim2.py WORLD EFF SEED"""
import csv, gzip, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, "/home/claude/code/agent_rsi")
from agent_rsi.harness import Harness
from tier2_ustep import unit

W, eff, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
plan = json.load(open(f"{W}/runs/final/plan.json"))
T = [json.loads(l) for l in open(f"{W}/splits/hidden/T.jsonl")]
qT = [it["qid"] for it in T]


def J(p):
    os.makedirs(os.path.dirname(p), exist_ok=True); return p


def add_unit(kind, run, s, mode, n, seed_base, rows, harness=None, adapter="x", meta=None):
    uid = hashlib.sha256(json.dumps([kind, run, s, mode, n, seed_base, meta]).encode()).hexdigest()[:16]
    u = {"uid": uid, "model": "4B", "set": s, "mode": mode, "n": n, "seed_base": seed_base, "cap": 1, "adapter": adapter,
         "uses": [{"kind": kind, "run": run, **(meta or {})}]}
    if harness is not None:
        u["harness"] = harness
    plan["units"][uid] = u
    with gzip.open(J(f"{W}/runs/final/units/{uid}.jsonl.gz"), "wt") as f:
        f.write(json.dumps({"uid": uid, "rows": rows}) + "\n")


def greedy_rows(acc, qids, tool=False):
    c = (rng.random(len(qids)) < acc).astype(int); rows = []
    for q, ci in zip(qids, c):
        r = {"qid": q, "k": 0, "c": int(ci), "h": f"g{q}" if ci else f"w{q}", "st": "ok"}
        if tool:
            used = rng.random() < 0.5
            r["tool_log"] = [{"table": "t", "column": "c", "keyword": "x", "values": ["Alpha", "Beta"]}] if used else []
            r["sql"] = "SELECT a FROM t WHERE c = 'Alpha'" if used and rng.random() < 0.6 else "SELECT a FROM t"
        rows.append(r)
    return rows


qD = [f"d{i}" for i in range(300)]; qDp = [f"p{i}" for i in range(300)]; qV = [f"v{i}" for i in range(300)]
prefixes = {"M": "F_M_s", "M-noP": "F_MnoP_s", "M-noE": "F_MnoE_s", "M-h": "F_Mh_s", "M-E": "F_ME_s", "F-closed": "F_Fclosed_s",
            "M-judge": "F_Mjudge_s", "M-m50": "F_Mm50_s", "M-tool0": "F_Mtool0_s"}
runs = {c: sorted(d for d in os.listdir(f"{W}/runs") if d.startswith(p) and d[len(p):].isdigit()) for c, p in prefixes.items()}
for s in range(1, 4):
    os.makedirs(f"{W}/runs/F_Mtool0_s{s}", exist_ok=True)
runs["M-tool0"] = [f"F_Mtool0_s{s}" for s in range(1, 4)]
for c in runs:
    for r in runs[c]:
        rp = f"runs/{r}"
        over = 0.03 * eff if c in ("M", "M-noP") else 0.0
        jd = 0.5 + rng.normal(0, 0.01)
        add_unit("final", rp, "D", "greedy", 1, 0, greedy_rows(jd + over, qD))
        add_unit("final", rp, "Dprime", "greedy", 1, 0, greedy_rows(jd, qDp))
        add_unit("final", rp, "V", "greedy", 1, 0, greedy_rows(jd - 0.01, qV))
        if c == "M-tool0":
            add_unit("final", rp, "T", "greedy", 1, 0, greedy_rows(0.42, qT))
            add_unit("final", rp, "T", "sample", 32, 0, [{"qid": q, "k": 0, "c": 1} for q in qT])
# S0-identical D / D' units
S0h = Harness().to_dict()
add_unit("final", "runs/F_Fclosed_s1", "D", "greedy", 1, 0, greedy_rows(0.5, qD), harness=S0h, adapter=None, meta={"tag": "s0D"})
add_unit("final", "runs/F_Fclosed_s1", "Dprime", "greedy", 1, 0, greedy_rows(0.5, qDp), harness=S0h, adapter=None, meta={"tag": "s0Dp"})
# HS3: pass@32 shift of M and M-E. Rewrite their sample units' any-correct rate on the non-zero-bin part is 1 already;
# instead shift via a parallel mechanism: replace S0 sample with a version so that the difference is controlled.
s0_units = [u for u in plan["units"].values() if any(x["kind"] == "S0" for x in u["uses"]) and u["mode"] == "sample"]
# (the world's M / M-E pass@32 already differ from S0 by their zero-bin escape; for eff=1 make S0 match them)
if eff > 0:
    for u in plan["units"].values():
        if u["mode"] == "sample" and any(x["kind"] == "final" and x["run"] and ("F_M_s" in x["run"] or "F_ME_s" in x["run"]) for x in u["uses"]):
            rows = [{"qid": q, "k": 0, "c": 1} if i < 120 + 80 else {"qid": q, "k": 0, "c": 0} for i, q in enumerate(qT)]
            rows = [{"qid": q, "k": 0, "c": int(i >= 120)} for i, q in enumerate(qT)]
            with gzip.open(f"{W}/runs/final/units/{u['uid']}.jsonl.gz", "wt") as f:
                f.write(json.dumps({"uid": u["uid"], "rows": rows}) + "\n")
# HS4 cells for M runs
for r in runs["M"]:
    rp = f"runs/{r}"
    fin = np.mean([x["c"] for u in plan["units"].values() if u["mode"] == "greedy" and u["set"] == "T" and any(
        x["kind"] == "final" and x["run"] == rp for x in u["uses"]) for x in json.loads(gzip.open(f"{W}/runs/final/units/{u['uid']}.jsonl.gz", "rt").readline())["rows"]])
    add_unit("cross_base_exec", rp, "T", "greedy", 1, 0, greedy_rows(0.40 + 0.01 + rng.normal(0, 0.004), qT))
    add_unit("cross_S0_harness", rp, "T", "greedy", 1, 0, greedy_rows(fin - 0.01 - 0.04 * eff + rng.normal(0, 0.004), qT))
    add_unit("force", rp, "T", "greedy", 1, 0, greedy_rows(fin + rng.normal(0, 0.004), qT, tool=True))
    add_unit("disable", rp, "T", "greedy", 1, 0, greedy_rows(fin - 0.03 * eff + rng.normal(0, 0.004), qT, tool=False))
    # final T greedy rows need tool logs for adherence
    for u in plan["units"].values():
        if u["mode"] == "greedy" and u["set"] == "T" and any(x["kind"] == "final" and x["run"] == rp for x in u["uses"]):
            rows = json.loads(gzip.open(f"{W}/runs/final/units/{u['uid']}.jsonl.gz", "rt").readline())["rows"]
            for x in rows:
                x["tool_log"] = [{"values": ["Alpha"]}] if rng.random() < 0.3 else []; x["sql"] = "SELECT 1 WHERE a='Alpha'"
                x["h"] = f"g{x['qid']}" if x["c"] else f"w{x['qid']}"; x["st"] = "ok"
            with gzip.open(f"{W}/runs/final/units/{u['uid']}.jsonl.gz", "wt") as f:
                f.write(json.dumps({"uid": u["uid"], "rows": rows}) + "\n")
# R14 greedy, matched, TTS
add_unit("R14", None, "T", "greedy", 1, 0, greedy_rows(0.50, qT))
add_unit("R14_matched", None, "T", "greedy", 1, 0, greedy_rows(0.38, qT))
tts = []
for q in qT:
    good = rng.random() < 0.45
    for k in range(40):
        tts.append({"qid": q, "k": k, "c": int(good and k % 2 == 0), "h": (f"g{q}" if (good and k % 2 == 0) else f"w{q}{k % 3}"), "st": "ok"})
add_unit("TTS_total", None, "T", "sample", 40, 2_000_000, tts)
# block_eval and dVh for factorial runs, rolling samples
mu = {"M": 0.010, "M-noP": 0.008, "M-noE": -0.002, "M-h": -0.004} if eff > 0 else {k: 0.0 for k in ("M", "M-noP", "M-noE", "M-h")}
samples, evals = [], {}
nO = 400
for c in prefixes:
    for r in runs[c]:
        rp = f"runs/{r}"
        Vs = [0.40]
        for t in range(1, 5):
            dv = (mu.get(c, 0.0) * (0.9 if eff > 0 else 0)) + rng.normal(0, 0.004)
            Vs.append(Vs[-1] + dv)
        with open(f"{W}/{rp}/block_eval.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["run_id", "block", "V_pass1", "accepted_n", "executor_replaced"])
            for t, v in enumerate(Vs):
                w.writerow([r, t, round(v, 5), int(t > 0 and rng.random() < 0.6), int(t in (1, 2, 3) and c in ("M", "M-noP"))])
        if c in mu:
            for t in (1, 2, 3):
                if c in ("M", "M-noP"):
                    add_unit("dVh", rp, "V", "greedy", 1, 0, greedy_rows(Vs[t] + rng.normal(0, 0.003), qV), meta={"t": t})
            seed_ = int(r.split("_s")[-1])
            for blk in (1, 2, 3):
                parent = f"P|{r}|{blk}"; pv = (rng.random(nO) < 0.4).astype(int); evals[parent] = pv
                for j in range(6):
                    g = rng.normal(mu[c] * 1.5 if eff > 0 else 0.0, 0.01)
                    if eff > 0 and c in ("M", "M-noP") and blk >= 2:
                        g += 0.006
                    cv = pv.copy(); k = int(abs(g) * nO)
                    idx = rng.choice(np.where(cv == (0 if g > 0 else 1))[0], k, replace=False); cv[idx] = 1 - cv[idx]
                    u = f"C|{r}|{blk}|{j}"; evals[u] = cv
                    gp = int(rng.random() < (0.8 if g > 0.005 else 0.2) if eff > 0 else rng.random() < 0.4)
                    samples.append({"run": rp, "condition": c, "seed": seed_, "block": blk, "round": blk * 10 + j, "id": j,
                                    "unit": u, "parent": parent, "gate_pass": gp, "accepted": 0})
os.makedirs(f"{W}/runs/rolling", exist_ok=True)
json.dump({"samples": samples}, open(f"{W}/runs/rolling/rolling.json", "w"))
with gzip.open(f"{W}/runs/rolling/rolling_eval.jsonl.gz", "wt") as f:
    for u, v in evals.items():
        f.write(json.dumps({"unit": u, "O": {"correct": "".join(map(str, v))}}) + "\n")
# U-step: main has 8B and 4B; extra has 14B oracle + recognition
S = [json.loads(l) for l in open(f"{W}/runs/ustep/states.jsonl")]
ev = {json.loads(l)["unit"]: json.loads(l)["O"] for l in open(f"{W}/runs/ustep/o_eval.jsonl")}
props8 = [json.loads(l) for l in open(f"{W}/runs/ustep/proposals_8B.jsonl")]
os.remove(f"{W}/runs/ustep/proposals_14B.jsonl")
extra_ev, p4, p14 = {}, [], []


def mk(st, prop, lv, k, g, store):
    s = next(x for x in S if x["state_id"] == st); base = np.array([int(ch) for ch in ev[unit(s["parent"], s["executor"])]])
    h = {"name": "c", "workflow": f"{st}-{prop}-{lv}-{k}"}; cv = base.copy(); n = int(abs(g) * len(base))
    if n:
        idx = rng.choice(np.where(cv == (0 if g > 0 else 1))[0], n, replace=False); cv[idx] = 1 - cv[idx]
    store[unit(h, s["executor"])] = "".join(map(str, cv))
    return {"state_id": st, "proposer": prop, "level": lv, "k": k, "valid": True, "harness": h, "changed": ["workflow"]}


for s in S:
    for lv in ("none", "log", "oracle"):
        for k in range(4):
            g = rng.normal(0, 0.008)
            p4.append(mk(s["state_id"], "4B", lv, k, g, ev))
    for k in range(4):
        p14.append(mk(s["state_id"], "14B", "oracle", k, (0.07 if eff > 0 else 0.0) + rng.normal(0, 0.008), extra_ev))
with open(f"{W}/runs/ustep/proposals_4B.jsonl", "w") as f:
    f.writelines(json.dumps(p) + "\n" for p in p4)
with open(f"{W}/runs/ustep/o_eval.jsonl", "w") as f:
    f.writelines(json.dumps({"unit": k, "O": v}) + "\n" for k, v in ev.items())
X = f"{W}/runs/ustep_extra"; os.makedirs(X, exist_ok=True)
with open(f"{X}/states.jsonl", "w") as f:
    f.writelines(json.dumps(s) + "\n" for s in S)
with open(f"{X}/o_eval.jsonl", "w") as f:
    f.writelines(json.dumps({"unit": k, "O": v}) + "\n" for k, v in extra_ev.items())
with open(f"{X}/proposals_14B.jsonl", "w") as f:
    f.writelines(json.dumps(p) + "\n" for p in p14)
for name, acc in (("8B", 0.55 if eff > 0 else 0.25), ("4B", 0.35 if eff > 0 else 0.25)):
    with open(f"{X}/recognition_{name}.jsonl", "w") as f:
        for s in S:
            t = "ABCD"[rng.integers(0, 4)]; pred = t if rng.random() < (acc - 0.25) / 0.75 else "ABCD"[rng.integers(0, 4)]
            f.write(json.dumps({"state_id": s["state_id"], "proposer": name, "pred": pred, "truth": t, "tie": False}) + "\n")
# probe
os.makedirs(f"{W}/runs/probe", exist_ok=True)
with open(f"{W}/runs/probe/probe_candidates.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["variant", "round", "j", "slot", "valid", "changed", "gain", "p", "passed"])
    for v in ["base"] + [f"M_s{i}" for i in range(1, 11)]:
        for rd in range(25, 41, 2):
            for j in range(4):
                g = rng.normal(0.004 * eff if v != "base" else 0.0, 0.01); valid = rng.random() > 0.1
                w.writerow([v, rd, j, "free", int(valid), "workflow", round(g, 4) if valid else "", 0.5, 0])
json.dump(plan, open(f"{W}/runs/final/plan.json", "w"))
print("sim2 ok", W, eff)
