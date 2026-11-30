cd /root/autodl-tmp/agent_rsi
while [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -gt 1000 ]; do sleep 30; done
python tier2_ustep.py states --runs runs/F_M_s1,runs/F_M_s2,runs/F_M_s3,runs/F_M_s4,runs/F_M_s5,runs/F_M_s6,runs/F_M_s7,runs/F_M_s8,runs/F_M_s9,runs/F_M_s10 --out runs/ustep || exit 1
python tier2_ustep.py logs --out runs/ustep || exit 1
python tier2_ustep.py diagnose --out runs/ustep || exit 1
python tier2_ustep.py propose --out runs/ustep --proposer-name 8B --proposer /root/autodl-tmp/models/Qwen3-8B || exit 1
python tier2_ustep.py propose --out runs/ustep --proposer-name 4B --proposer /root/autodl-tmp/models/Qwen3-4B || exit 1
python tier2_ustep.py eval --out runs/ustep || exit 1
echo "ustep GPU stages finished"
