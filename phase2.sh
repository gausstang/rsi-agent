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
for s in 1 2; do run F_M_s$s --condition M --seed $s || exit 1; done
for s in 1 2; do run F_Mh_s$s --condition M-h --seed $s || exit 1; done
for s in 3 4 5 6 7 8 9 10; do run F_M_s$s --condition M --seed $s || exit 1; done
for s in 1 2 3 4 5 6 7 8 9 10; do run F_MnoP_s$s --condition M-noP --seed $s || exit 1; done
for s in 1 2 3 4 5 6 7 8 9 10; do run F_MnoE_s$s --condition M-noE --seed $s || exit 1; done
for s in 3 4 5 6 7 8 9 10; do run F_Mh_s$s --condition M-h --seed $s || exit 1; done
for s in 1 2 3 4 5 6 7 8; do run F_ME_s$s --condition M-E --seed $s || exit 1; done
for s in 1 2 3 4 5 6 7 8; do run F_Fclosed_s$s --condition F-closed --seed $s || exit 1; done
for s in 1 2 3; do run F_Mtool0_s$s --condition M --no-tool --seed $s || exit 1; done
echo "[$(date '+%m-%d %H:%M')] phase 2 finished"
