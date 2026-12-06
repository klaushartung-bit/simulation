#!/usr/bin/env bash
# Stage 0 of the data-scale test (see stage0_babble.py). No new training beyond re-creating the
# three seed-0 checkpoints when they are missing (checkpoints are not stored in git):
# Mod ~6 min, ERB + power-law + octave modulation ~5 min, TF ~37 min on 4 CPU cores.
# Evaluation: ~15-25 min (estimate). Needs data/ from `python prepare_data.py`.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs results/stage0

[ -f runs/mod/best.pt ] || python3 train.py --domain mod --steps 2000 --out runs/mod > runs/mod.log 2>&1
[ -f runs/rep_erb-pow-log/best.pt ] || python3 train.py --rep erb-pow-log --steps 2000 --out runs/rep_erb-pow-log > runs/rep_erb-pow-log.log 2>&1
[ -f runs/tf/best.pt ] || python3 train.py --domain tf --steps 2000 --out runs/tf > runs/tf.log 2>&1
RUNS="tf=runs/tf/best.pt mod=runs/mod/best.pt erb-pow-log=runs/rep_erb-pow-log/best.pt"
[ -f runs/mod_long/best.pt ] && RUNS="$RUNS mod_long=runs/mod_long/best.pt"

# 1. Re-created checkpoints must match the stored results on the original test grid
#    (CPU training is not guaranteed bit-identical; compare means per model with results/metrics.csv).
python3 evaluate.py --models_only --save_examples --runs $RUNS --out results/stage0/regrid > runs/stage0_regrid.log 2>&1
# 2. Babble constructions and published metrics.
python3 stage0_babble.py --runs $RUNS --out results/stage0 > runs/stage0.log 2>&1
python3 stage0_summary.py results/stage0/metrics.csv > results/stage0/summary.md
echo STAGE0_DONE
