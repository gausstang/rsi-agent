cd /root/autodl-tmp/agent_rsi
python tier2_ustep.py eval --out runs/ustep_pilot || exit 1
python tier2_ustep.py analyze --out runs/ustep_pilot > ustep_pilot.txt 2>&1
if [ ! -f runs/rank_s2/summary.json ]; then
  rm -rf runs/rank_s2
  python sft_lr_sweep.py --run-id rank_s2 --seed 2 --lrs 2e-4 --ranks 16,32,64,128 > rank2.log 2>&1
fi
