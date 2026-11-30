cd /root/autodl-tmp/agent_rsi
python dpo_retrain.py --run runs/P_M_s101 --upto-block 3 --out runs/probe_s101/dpo_think || exit 1
python proposer_probe.py --source-run runs/P_Mh_s101 --out runs/probe_s101 --variants "base=,old=runs/P_M_s101/adapters/proposer/block3,new=runs/probe_s101/dpo_think" || exit 1
