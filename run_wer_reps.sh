#!/usr/bin/env bash
# WER for the log-scale representation models (run_reps.sh) on the same set as run_wer.sh;
# clean/noisy/tf/mod rows are taken from run_wer.sh's CSV. ~50 min on 4 CPU cores.
set -euo pipefail
cd "$(dirname "$0")"
python3 wer_eval.py --per_cell 20 --out results/wer --skip_refs --tag _reps --runs \
    erb-log-none=runs/rep_erb-log-none/best.pt erb-log-lin=runs/rep_erb-log-lin/best.pt \
    erb-log-log=runs/rep_erb-log-log/best.pt lin-log-lin=runs/rep_lin-log-lin/best.pt \
    erb-pow-lin=runs/rep_erb-pow-lin/best.pt erb-pow-log=runs/rep_erb-pow-log/best.pt \
    > runs/wer_reps.log 2>&1
python3 wer_eval.py --summarize results/wer/wer_base.en.csv results/wer/wer_base.en_reps.csv \
    > results/wer/summary_reps.md
echo WER_REPS_DONE
