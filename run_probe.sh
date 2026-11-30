cd /root/autodl-tmp/agent_rsi
source /root/autodl-tmp/venv/bin/activate
export OMP_NUM_THREADS=8
while pgrep -f run_extra.sh > /dev/null; do sleep 60; done
while [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -gt 1000 ]; do sleep 30; done
list="base="
for s in 1 2 3 4 5 6 7 8 9 10; do
  d=$(ls -d runs/F_M_s$s/adapters/proposer/block[0-9] | sort -V | tail -1)
  [ -f $d/adapter_config.json ] || { echo "no adapter in $d"; exit 1; }
  list="$list M$s=$d"
done
echo "variants: $list"
for v in $list; do
  name=${v%%=*}
  if [ -f runs/probe/$name/probe_candidates.csv ]; then echo "[skip] $name"; continue; fi
  echo "[$(date '+%m-%d %H:%M')] start $name"
  python proposer_probe.py --source-run runs/F_Mh_s2 --out runs/probe/$name --variants "$v" > runs/probe_$name.log 2>&1 || { echo "FAILED $name"; exit 1; }
  echo "[$(date '+%m-%d %H:%M')] done $name"
done
echo "probe finished"
