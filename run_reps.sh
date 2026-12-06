#!/usr/bin/env bash
# Log-frequency / log-amplitude / log-modulation experiment. ~1 h 30 min on 4 CPU cores.
# Representation names are freq-amp-mod (see modenh/reps.py). The baseline lin-pow-none (tf) and
# lin-pow-lin (mod) models come from run_all.sh.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs results/reps

for rep in erb-log-lin erb-log-log lin-log-lin erb-pow-lin erb-pow-log erb-log-none; do
    python3 train.py --rep "$rep" --steps 2000 --out "runs/rep_$rep" > "runs/rep_$rep.log" 2>&1
done

python3 evaluate.py --models_only --save_examples --out results/reps --runs \
    erb-log-none=runs/rep_erb-log-none/best.pt erb-log-lin=runs/rep_erb-log-lin/best.pt \
    erb-log-log=runs/rep_erb-log-log/best.pt lin-log-lin=runs/rep_lin-log-lin/best.pt \
    erb-pow-lin=runs/rep_erb-pow-lin/best.pt erb-pow-log=runs/rep_erb-pow-log/best.pt \
    > runs/eval_reps.log 2>&1
python3 oracles.py --per_cell 10 --out results/oracles.csv > runs/oracles.log 2>&1
echo REPS_DONE
