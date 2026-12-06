#!/usr/bin/env bash
# Word error rate of Whisper base.en on clean, noisy and enhanced full-length test utterances
# (10 noise types x 4 SNRs x 20 utterances = 800 mixtures per condition). Needs run_all.sh's models.
# Stage 1 (~35 min on 4 CPU cores): chunked enhancement (4 s, 50 % overlap); also decodes clean
#   and noisy. Its rows are then split into wer_base.en_refs.csv (clean, noisy) and
#   wer_base.en_chunked.csv (models relabelled tf_chunked, mod_chunked, mod_long_chunked).
# Stage 2 (~35 min): whole-utterance enhancement (the main condition) and the two oracle references.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/wer
if [ ! -f results/wer/wer_base.en_refs.csv ]; then
    python3 wer_eval.py --per_cell 20 --out results/wer \
        --runs tf=runs/tf/best.pt mod=runs/mod/best.pt mod_long=runs/mod_long/best.pt > runs/wer_main.log 2>&1
    python3 - <<'PY'
import csv
rows = list(csv.DictReader(open("results/wer/wer_base.en.csv")))
refs = [r for r in rows if r["condition"] in ("clean", "noisy")]
chunk = [dict(r, condition=r["condition"] + "_chunked") for r in rows if r["condition"] not in ("clean", "noisy")]
for path, rr in [("results/wer/wer_base.en_refs.csv", refs), ("results/wer/wer_base.en_chunked.csv", chunk)]:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rr)
PY
    rm results/wer/wer_base.en.csv
fi
python3 wer_eval.py --per_cell 20 --out results/wer --skip_refs --whole --oracles --tag _whole \
    --runs tf=runs/tf/best.pt mod=runs/mod/best.pt mod_long=runs/mod_long/best.pt > runs/wer_whole.log 2>&1
python3 wer_eval.py --summarize results/wer/wer_base.en_refs.csv results/wer/wer_base.en_whole.csv \
    results/wer/wer_base.en_chunked.csv > results/wer/summary.md
echo WER_DONE
