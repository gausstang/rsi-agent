cd /root/autodl-tmp/agent_rsi
while pgrep -f phase4.sh > /dev/null; do sleep 60; done
while [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -gt 1000 ]; do sleep 30; done
python rolling_sample.py eval --out runs/rolling --chunk 5
