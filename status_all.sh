cd /root/autodl-tmp/agent_rsi
echo "=== now running ==="
ps -eo etime,args | grep -E "tier2_extra.py|tier2_ustep.py|proposer_probe.py|positive_control.py|final_test.py" | grep -v grep | awk '{print $1, $3, $4, $5, $6}' | cut -c1-120
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
python - << 'PY'
import os, re, glob, json
def last(path, pat):
    if not os.path.exists(path): return None
    hits = [l for l in open(path, errors="replace") if re.search(pat, l)]
    return hits[-1].strip() if hits else None
eta = 0.0
# tier-2 extensions
ev = last("extra.log", r"evaluated \d+/\d+")
if os.path.exists("extra.log") and last("extra.log", "tier2 extra GPU stages finished"):
    print("extra : finished")
elif ev:
    m = re.search(r"evaluated (\d+)/(\d+).*?(\d+) s", ev); d, n, s = int(m[1]), int(m[2]), int(m[3])
    left = (n - d) * s / 3600; eta += left
    print(f"extra : evaluating {d}/{n} units, about {left:.1f} h left")
else:
    st = sorted(os.path.basename(p) for p in glob.glob("runs/ustep_extra/*.jsonl"))
    print(f"extra : generating proposals / answers ({len(st)} files so far), then about 12 h of evaluation")
    eta += 12
# probe
done = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob("runs/probe/*/probe_candidates.csv"))
left = 11 - len(done); eta += left * 1.9
print(f"probe : {len(done)}/11 variants done {done} -> about {left * 1.9:.1f} h left")
# positive control
pc = last("pc.log", r"evaluated|finished")
print(f"pc    : {pc or 'waiting'}"); eta += 0 if pc and "finished" in pc else 1
# final test
if os.path.exists("runs/final/plan.json"):
    P = json.load(open("runs/final/plan.json")); n = len(P["units"]); d = len(glob.glob("runs/final/units/*.jsonl.gz"))
    print(f"final : {d}/{n} units done")
else:
    print("final : waiting (plan not built yet; about 2-3 days once it starts)")
print(f"=== rough time to finish everything before the final test: about {eta:.0f} h; the final test adds about 2-3 days ===")
PY
