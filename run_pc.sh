cd /root/autodl-tmp/agent_rsi
source /root/autodl-tmp/venv/bin/activate
export OMP_NUM_THREADS=8
while pgrep -f "run_extra.sh|run_probe.sh" > /dev/null; do sleep 60; done
while [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -gt 1000 ]; do sleep 30; done
[ -f runs/pc/pc.json ] || python positive_control.py build --out runs/pc --parents S0,runs/P_M_s101/final_harness.json,runs/P_Mh_s101/final_harness.json || exit 1
python positive_control.py eval --out runs/pc || exit 1
echo "positive control GPU stage finished"
