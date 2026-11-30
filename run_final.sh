cd /root/autodl-tmp/agent_rsi
source /root/autodl-tmp/venv/bin/activate
export OMP_NUM_THREADS=8
while pgrep -f "run_extra.sh|run_probe.sh|run_pc.sh" > /dev/null; do sleep 60; done
while [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -gt 1000 ]; do sleep 30; done
[ -f runs/final/plan.json ] || python final_test.py plan --out runs/final || exit 1
python final_test.py run --out runs/final --model 4B || exit 1
grep -q TTS_total runs/final/plan.json || python final_test.py tts --out runs/final || exit 1
python final_test.py run --out runs/final --model 4B || exit 1
python final_test.py run --out runs/final --model 14B --executor /root/autodl-tmp/models/Qwen3-14B || exit 1
echo "final test GPU stages finished"
