cd /root/autodl-tmp/agent_rsi
mkdir -p logs
run() {
  id=$1; shift
  if [ -f runs/$id/final_harness.json ]; then echo "[skip] $id"; return 0; fi
  while [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -gt 1000 ]; do sleep 5; done
  extra=""; [ -d runs/$id ] && extra="--resume"
  echo "[$(date '+%m-%d %H:%M')] start $id $extra"
  python run_loop.py --run-id $id "$@" --constrained --diversify $extra > logs/$id.log 2>&1 || { echo "[$(date '+%m-%d %H:%M')] FAILED $id"; return 1; }
  echo "[$(date '+%m-%d %H:%M')] done $id"
}
for s in 1 2 3 4 5; do run F_Mjudge_s$s --condition M-judge --seed $s || exit 1; done
for s in 1 2 3 4 5; do run F_Mm50_s$s --condition M --m 50 --seed $s || exit 1; done
echo "[$(date '+%m-%d %H:%M')] phase 4 finished"
