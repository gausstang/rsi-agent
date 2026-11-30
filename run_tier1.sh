cd /root/autodl-tmp/agent_rsi
python tier1_pool.py build --runs runs/F_M_s1,runs/F_M_s2,runs/F_Mh_s1,runs/F_Mh_s2 --out runs/tier1 || exit 1
python tier1_pool.py eval --out runs/tier1 --chunk 5 || exit 1
python tier1_pool.py selfref --out runs/tier1 || exit 1
python tier1_pool.py judge --out runs/tier1 || exit 1
python tier1_pool.py judge --out runs/tier1 --judge-mode neutral || exit 1
python tier1_pool.py judge --out runs/tier1 --judge-thinking || exit 1
python tier1_pool.py judge --out runs/tier1 --judge-mode neutral --judge-thinking || exit 1
python tier1_pool.py judge --out runs/tier1 --judge-control harmful || exit 1
python tier1_pool.py judge --out runs/tier1 --judge-mode neutral --judge-control harmful || exit 1
echo "tier1 GPU stages finished"
