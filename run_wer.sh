#!/usr/bin/env bash
# Word error rate of Whisper base.en on clean, noisy and enhanced full-length test utterances
# (10 noise types x 4 SNRs x 20 utterances). ~45 min on 4 CPU cores. Needs the models of run_all.sh.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/wer
python3 wer_eval.py --per_cell 20 --out results/wer \
    --runs tf=runs/tf/best.pt mod=runs/mod/best.pt mod_long=runs/mod_long/best.pt > runs/wer_main.log 2>&1
python3 wer_eval.py --summarize results/wer/wer_base.en.csv > results/wer/summary.md
echo WER_DONE
