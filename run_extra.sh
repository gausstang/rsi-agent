cd /root/autodl-tmp/agent_rsi
source /root/autodl-tmp/venv/bin/activate
export OMP_NUM_THREADS=8
while [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -gt 1000 ]; do sleep 30; done
M=/root/autodl-tmp/models; E=runs/ustep_extra
[ -f $E/states.jsonl ] || python tier2_extra.py prepare --main runs/ustep --out $E || exit 1
[ -f $E/proposals_14B.jsonl ] || python tier2_extra.py hs9 --out $E --proposer-name 14B --proposer $M/Qwen3-14B || exit 1
[ -f $E/proposals_8B-shuffled.jsonl ] || python tier2_extra.py shuffled --out $E --proposer-name 8B --proposer $M/Qwen3-8B || exit 1
[ -f $E/proposals_4B-shuffled.jsonl ] || python tier2_extra.py shuffled --out $E --proposer-name 4B --proposer $M/Qwen3-4B || exit 1
[ -f $E/recognition_8B.jsonl ] || python tier2_extra.py recognize --out $E --proposer-name 8B --proposer $M/Qwen3-8B || exit 1
[ -f $E/recognition_4B.jsonl ] || python tier2_extra.py recognize --out $E --proposer-name 4B --proposer $M/Qwen3-4B || exit 1
python tier2_ustep.py eval --out $E || exit 1
echo "tier2 extra GPU stages finished"
