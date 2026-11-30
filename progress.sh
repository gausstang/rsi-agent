cd /root/autodl-tmp/agent_rsi
echo "=== phase 4 ==="
tail -3 phase4.log
cur=$(grep "start F_" phase4.log | tail -1 | awk '{print $4}')
if [ -n "$cur" ] && [ ! -f runs/$cur/final_harness.json ]; then
  r=$(( $(wc -l < runs/$cur/rounds.csv 2>/dev/null || echo 1) - 1 ))
  b=$(( $(wc -l < runs/$cur/block_eval.csv 2>/dev/null || echo 1) - 1 ))
  echo "running: $cur | rounds done $r / 40 | block evaluations $b / 5"
fi
echo "finished runs: $(grep -c 'done F_' phase4.log) / 10"
echo "=== GPU ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "=== replay (CPU) ==="
if ps aux | grep -v grep | grep -q "tier1_analyze.py replay"; then echo "still running"; else tail -1 tier1_replay.txt; fi
