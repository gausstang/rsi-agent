cd /root/autodl-tmp/agent_rsi
python sft_lr_sweep.py --run-id rank_s1 --seed 1 --lrs 2e-4 --ranks 16,64,256 > rank.log 2>&1
python tier2_ustep.py logs --out runs/ustep_pilot || exit 1
python tier2_ustep.py diagnose --out runs/ustep_pilot || exit 1
python tier2_ustep.py propose --out runs/ustep_pilot --k 2 --proposer-name 8B --proposer /root/autodl-tmp/models/Qwen3-8B || exit 1
python tier2_ustep.py propose --out runs/ustep_pilot --k 2 --proposer-name 4B --proposer /root/autodl-tmp/models/Qwen3-4B || exit 1
python tier2_ustep.py eval --out runs/ustep_pilot || exit 1
