#!/usr/bin/env bash
# Full experiment: train, evaluate, statistics. ~1 h 40 min on 4 CPU cores.
# Models run one after another so that their training times are comparable.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs results

python3 train.py --domain mod --steps 2000 --out runs/mod      > runs/mod.log 2>&1
python3 train.py --domain tf  --steps 2000 --out runs/tf       > runs/tf.log 2>&1
python3 train.py --domain mod --steps 8000 --out runs/mod_long > runs/mod_long.log 2>&1
python3 train.py --domain mod --steps 2000 --seed 1 --out runs/mod_s1 > runs/mod_s1.log 2>&1
python3 train.py --domain mod --steps 2000 --seed 2 --out runs/mod_s2 > runs/mod_s2.log 2>&1

python3 evaluate.py --runs tf=runs/tf/best.pt mod=runs/mod/best.pt mod_long=runs/mod_long/best.pt \
    --out results > runs/eval.log 2>&1
python3 evaluate.py --models_only --save_examples --runs mod_s1=runs/mod_s1/best.pt mod_s2=runs/mod_s2/best.pt \
    --out results/seeds > runs/eval_seeds.log 2>&1
python3 stats.py results/metrics.csv results/seeds/metrics.csv > results/stats.md
echo ALL_DONE
