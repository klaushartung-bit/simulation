#!/usr/bin/env bash
# Two more training seeds of the TF model (the modulation model already has three), so that the
# Mod-vs-TF comparison includes training randomness on both sides. ~90 min on 4 CPU cores.
set -euo pipefail
cd "$(dirname "$0")"
python3 train.py --domain tf --steps 2000 --seed 1 --out runs/tf_s1 > runs/tf_s1.log 2>&1
python3 train.py --domain tf --steps 2000 --seed 2 --out runs/tf_s2 > runs/tf_s2.log 2>&1
python3 evaluate.py --models_only --save_examples --runs tf_s1=runs/tf_s1/best.pt tf_s2=runs/tf_s2/best.pt \
    --out results/seeds_tf > runs/eval_seeds_tf.log 2>&1
echo TF_SEEDS_DONE
