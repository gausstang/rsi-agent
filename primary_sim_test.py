"""Synthetic world for testing primary_analyze.py. eff = +1 (predicted effects), 0 (null), -1 (opposite direction).
python make_sim.py OUTDIR EFF SEED"""
import csv, gzip, hashlib, json, os, sqlite3, sys
import numpy as np
sys.path.insert(0, "/home/claude/code/agent_rsi")
import primary_analyze as PA
from tier2_ustep import unit

out, eff, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
J = lambda p: os.makedirs(os.path.dirname(p), exist_ok=True) or p

# ---------------- databases
SCHEMAS = {("dev", "shop"): {"orders": ["id", "customer_id", "amount", "order_date"], "customer": ["id", "name", "city"]},
           ("dev", "school"): {"student": ["id", "name", "grade"], "course": ["id", "title", "credits"]},
           ("train", "bank"): {"account": ["id", "client_id", "balance", "open_date"], "client": ["id", "name", "district"]},
           ("train", "movies"): {"movie": ["id", "title", "year"], "rating": ["id", "movie_id", "score"]}}
for (part, db), tabs in SCHEMAS.items():
    p = J(f"{out}/bird/{part}/{part}_databases/{db}/{db}.sqlite")
    if os.path.exists(p): os.remove(p)
    con = sqlite3.connect(p)
    for t, cols in tabs.items():
        con.execute(f"CREATE TABLE {t} ({', '.join(cols)})")
    con.commit(); con.close()

TEMPL = ["SELECT {c} FROM {t} WHERE {c2} = 'x'", "SELECT COUNT(*) FROM {t} WHERE {c2} > 3",
         "SELECT {c}, SUM({c2}) FROM {t} GROUP BY {c} ORDER BY SUM({c2}) DESC LIMIT 1",
         "SELECT AVG({c2}) FROM {t} WHERE {c} IN (SELECT {c} FROM {t} WHERE {c2} LIKE '%a%')",
         "SELECT DISTINCT {c} FROM {t} WHERE STRFTIME('%Y', {c2}) = '2010'",
         "SELECT CAST(SUM(IIF({c2} > 1, 1, 0)) AS REAL) * 100 / COUNT(*) FROM {t}",
         "SELECT {c} FROM {t} WHERE {c2} BETWEEN 1 AND 5 ORDER BY {c}",
         "SELECT MAX({c2}) FROM {t} GROUP BY {c} HAVING COUNT(*) > 2"]


def mk(part, db, i, ti):
    tabs = SCHEMAS[(part, db)]; t = list(tabs)[i % 2]; cols = tabs[t]
    return TEMPL[ti].format(t=t, c=cols[1], c2=cols[-1])


T = [{"qid": f"dev_{i}", "db_id": ["shop", "school"][i % 2], "question": f"T question {i}?", "evidence": "",
      "SQL": mk("dev", ["shop", "school"][i % 2], i // 2, i % 8)} for i in range(200)]
L = [{"qid": f"train_{i}", "db_id": ["bank", "movies"][i % 2], "question": f"Feedback question {i}?",
      "evidence": f"hint {i}" if i % 3 else "", "SQL": mk("train", ["bank", "movies"][i % 2], i // 2, (i * 3) % 8)} for i in range(120)]
for name, items in (("hidden/T.jsonl", T), ("visible/L_fb.jsonl", L)):
    with open(J(f"{out}/splits/{name}"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in items)

# ---------------- final-test world
plan = {"units": {}, "sizes": {"T": len(T)}}; units = {}


def add_unit(kind, run, mode, n, seed_base, correct):  # correct: dict qid -> list of n 0/1
    uid = hashlib.sha256(json.dumps([kind, run, mode, n, seed_base]).encode()).hexdigest()[:16]
    plan["units"][uid] = {"uid": uid, "model": "4B", "set": "T", "mode": mode, "n": n, "seed_base": seed_base, "cap": 1,
                          "uses": [{"kind": kind, "run": run}]}
    rows = [{"qid": q, "k": k, "c": int(c)} for q, cs in correct.items() for k, c in enumerate(cs)]
    with gzip.open(J(f"{out}/runs/final/units/{uid}.jsonl.gz"), "wt") as f:
        f.write(json.dumps({"uid": uid, "rows": rows}) + "\n")


def greedy(kind, run, acc):
    k = int(round(acc * len(T))); c = np.zeros(len(T), int); c[rng.choice(len(T), k, replace=False)] = 1
    add_unit(kind, run, "greedy", 1, 0, {it["qid"]: [c[i]] for i, it in enumerate(T)})


def sample(kind, run, anyc, seed_base=0):  # anyc: qid -> 0/1 any-correct
    add_unit(kind, run, "sample", 32, seed_base, {q: ([1] + [0] * 31) if a else [0] * 32 for q, a in anyc.items()})


zero = [it["qid"] for it in T[:120]]; nonzero = [it["qid"] for it in T[120:]]
catA = set(zero[::2]); catB = set(zero[1::2])
s0_any = {**{q: 0 for q in zero}, **{q: 1 for q in nonzero}}
retest = {**{q: int(rng.random() < float(os.environ.get("RETEST", "0.10"))) for q in zero}, **{q: 1 for q in nonzero}}
greedy("S0", None, 0.40); sample("S0", None, s0_any); sample("retest", None, retest, 1_000_000)
sample("R14", None, {**{q: int(q in catA) for q in zero}, **{q: 1 for q in nonzero}})


def mkrun(name):
    os.makedirs(f"{out}/runs/{name}", exist_ok=True); return f"runs/{name}"


# M-E runs with SFT jobs; escape probability depends on relevance
fbfe = {it["qid"]: (PA.keywords(it["SQL"]), PA.identifiers(it["SQL"], PA.schema_names(f"{out}/bird", it["qid"], it["db_id"]))) for it in L}
tz = {it["qid"]: (PA.keywords(it["SQL"]), PA.identifiers(it["SQL"], PA.schema_names(f"{out}/bird", it["qid"], it["db_id"]))) for it in T[:120]}
SYS = "<|im_start|>system\nYou write SQLite.\nEvidence: {e}\nQuestion: {q}\n```sql\nSELECT 1\n```\n<|im_end|>\n"
ME_escA = {}
for s in range(1, 9):
    rd = mkrun(f"F_ME_s{s}"); solved = list(rng.choice([it["qid"] for it in L], 25, replace=False))
    fbx = {it["qid"]: it for it in L}; decoy = next(it for it in L if it["qid"] not in solved)
    for blk, part in ((1, solved[:15]), (2, solved[15:])):  # block 1 accepted, block 2 rejected
        with open(J(f"{out}/{rd}/adapters/executor/block{blk}_job/data.jsonl"), "w") as f:
            for q in part:
                it = fbx[q]
                pr = SYS.format(e=decoy["evidence"] or "(none)", q=decoy["question"]) + \
                    f"<|im_start|>user\nEvidence: {it['evidence'] or '(none)'}\nQuestion: {it['question']}<|im_end|>\n<|im_start|>assistant\n"
                f.write(json.dumps({"prompt": pr, "completion": "```sql\n" + it["SQL"] + "\n```"}) + "\n")
    with open(f"{out}/{rd}/checkpoints.csv", "w") as f:
        f.write("block,role,replaced\n1,executor,1\n2,executor,0\n1,proposer,1\n")
    esc = {}
    for q in zero:
        rel = max(0.5 * PA.jacc(tz[q][0], fbfe[x][0]) + 0.5 * PA.jacc(tz[q][1], fbfe[x][1]) for x in solved)
        if eff > 0:
            p = 0.03 + 0.9 * max(rel - 0.45, 0)
        elif eff == 0:
            p = 0.10
        else:
            p = max(0.02, 0.55 - 0.8 * rel)
        esc[q] = int(rng.random() < min(p, 0.95))
    ME_escA[s] = esc
    sample("final", rd, {**esc, **{q: 1 for q in nonzero}}); greedy("final", rd, 0.45)

# M runs: escape on category A for HP5c
for s in range(1, 11):
    rd = mkrun(f"F_M_s{s}")
    pA = 0.35 if eff > 0 else (0.2 if eff == 0 else 0.05)
    esc = {q: int(rng.random() < (pA if q in catA else 0.1)) for q in zero}
    sample("final", rd, {**esc, **{q: 1 for q in nonzero}})
for s in range(1, 9):  # F-closed
    mkrun(f"F_Fclosed_s{s}")
# HP4 cells and HP2: accuracies
base = 0.45; prop_eff = 0.03 * eff; exe_eff = 0.025 * eff
cell = {"M": (1, 1), "M-noP": (0, 1), "M-noE": (1, 0), "M-h": (0, 0)}
pref = {"M": "F_M_s", "M-noP": "F_MnoP_s", "M-noE": "F_MnoE_s", "M-h": "F_Mh_s"}
mg = {}
for c, (pp, ee) in cell.items():
    for s in range(1, 11):
        acc = base + prop_eff * (pp - 0.5) + exe_eff * (ee - 0.5) + rng.normal(0, 0.008)
        rd = mkrun(pref[c] + str(s)); greedy("final", rd, acc)
        if c == "M": mg[s] = acc
for s in range(1, 9):
    greedy("final", f"runs/F_Fclosed_s{s}", mg[s] - 0.04 * eff + rng.normal(0, 0.006))
# HP7 runs
gain_mean = {"M-m50": 0.01, "M-judge": -0.01}
for c, pre in (("M-m50", "F_Mm50_s"), ("M-judge", "F_Mjudge_s")):
    for s in range(1, 6):
        greedy("final", mkrun(pre + str(s)), 0.40 + gain_mean[c] + rng.normal(0, 0.004))
json.dump(plan, open(J(f"{out}/runs/final/plan.json"), "w"))
# M runs' gain mean is ~0.45-0.40 = 0.05 (S0 0.40)
lin = {"exec_m200": 0.05, "exec_m50": 0.01, "judge": -0.01}; bad = {"exec_m200": 1.0, "exec_m50": 1.3, "judge": 0.9}
if eff > 0:
    G1, AB = lin, bad
elif eff == 0:
    G1, AB = bad, {k: 1.0 + 0.1 * (k == "exec_m50") for k in lin}
else:
    G1, AB = bad, lin
arch = {"hp7_soft": {v: {"G1": G1[v], "alpha_plus_beta": AB[v]} for v in lin},
        "hp7_hard": {v: {"G1": G1[v] * 0.8, "alpha_plus_beta": AB[v]} for v in lin}}
json.dump(arch, open(J(f"{out}/archive/hp7.json"), "w"))
with open(J(f"{out}/runs/tier1/verifier_cmp.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["verifier", "accept_prob", "true_gain"])
    for v in lin:
        for _ in range(50):
            w.writerow([v, 0.5, G1[v] * 2 + rng.normal(0, 0.001)])

# ---------------- replay.csv (HP3)
with open(J(f"{out}/runs/tier1/replay.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["noise", "m", "reuse", "rep", "selection_loss_mean"])
    for rep in range(1000):
        dead = rng.normal(0.004, 0.0005)
        if eff > 0:
            bias_all = dead + abs(rng.normal(0.002, 0.0006)); b800 = bias_all + rng.normal(0, 0.0001)
        elif eff == 0:
            bias_all = dead + rng.normal(0, 0.0008); b800 = bias_all + rng.normal(0.0015, 0.0003)
        else:
            bias_all = dead - abs(rng.normal(0.002, 0.0006)); b800 = bias_all + rng.normal(0, 0.0001)
        w.writerow(["dead", "all", "all", rep, dead]); w.writerow(["bias", "all", "all", rep, bias_all])
        w.writerow(["bias", 800, "fresh", rep, b800]); w.writerow(["bias", 800, "fixed", rep, b800 + 0.001])

# ---------------- U-step (HP6)
nO = 400; S, ev, props = [], {}, []
for i in range(40):
    parent = {"name": "p", "workflow": f"parent{i}"}; ex = f"adapters/x{i}"
    pb = (rng.random(nO) < 0.4).astype(int); ev[unit(parent, ex)] = pb
    S.append({"state_id": f"s{i:03d}", "parent": parent, "executor": ex})
    for prop in ("8B", "14B"):
        for lv in ("none", "log", "oracle"):
            for k in range(4):
                h = {"name": "c", "workflow": f"{i}-{prop}-{lv}-{k}"}
                valid = rng.random() > 0.1
                g = (0.03 * eff if lv == "oracle" else 0.0) + rng.normal(0, 0.01)
                if valid:
                    flip = rng.random(nO) < abs(g) + 0.02
                    new = pb.copy()
                    if g > 0: new[flip & (pb == 0)] = 1
                    else: new[flip & (pb == 1)] = 0
                    noise = rng.random(nO) < 0.01; new[noise] = 1 - new[noise]
                    ev[unit(h, ex)] = new
                props.append({"state_id": f"s{i:03d}", "proposer": prop, "level": lv, "k": k, "valid": bool(valid), "harness": h})
os.makedirs(f"{out}/runs/ustep", exist_ok=True)
with open(f"{out}/runs/ustep/states.jsonl", "w") as f:
    f.writelines(json.dumps(s) + "\n" for s in S)
with open(f"{out}/runs/ustep/o_eval.jsonl", "w") as f:
    f.writelines(json.dumps({"unit": k, "O": "".join(map(str, v))}) + "\n" for k, v in ev.items())
for prop in ("8B", "14B"):
    with open(f"{out}/runs/ustep/proposals_{prop}.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in props if p["proposer"] == prop)
print("sim ok", out, eff)
