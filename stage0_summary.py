"""Summarise results/stage0/metrics.csv: improvement over the noisy input per babble build,
model and input SNR, and paired differences between builds with 95 % bootstrap CIs.

python stage0_summary.py results/stage0/metrics.csv > results/stage0/summary.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

METRICS = ["si_sdr", "snr_out", "stoi", "estoi"]
CONTRASTS = [  # (a, b, what a - b isolates)
    ("b20_unseen5", "b5_unseen5", "talker count 20 vs 5, same 5 unseen voices"),
    ("b5_unseen5", "b8_test3", "5 distinct unseen voices vs current build (8 utterances, <= 3 voices)"),
    ("b20_unseen5", "b8_test3", "20 utterances / 5 unseen voices vs current build"),
    ("b8_seen8", "b8_test3", "8 distinct (training) voices vs current build, same talker count"),
    ("b20_seen20", "b8_seen8", "talker count 20 vs 8, distinct training voices"),
]


def boot_ci(x: np.ndarray, n: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(path: str):
    d = pd.read_csv(path)
    noisy = d[d.condition == "noisy"].set_index(["noise", "snr", "k"])[METRICS]
    d = d.join(noisy, on=["noise", "snr", "k"], rsuffix="_in")
    for m in METRICS:
        d[f"d_{m}"] = d[m] - d[f"{m}_in"]
    conds = [c for c in d.condition.unique() if c != "noisy"]

    print("# Stage 0: babble construction and published-metric re-scoring\n")
    for m, lab in [("si_sdr", "SI-SDR improvement (dB)"), ("snr_out", "plain SNR improvement (dB)"),
                   ("stoi", "STOI improvement"), ("estoi", "ESTOI improvement")]:
        print(f"## {lab}\n")
        t = d[d.condition.isin(conds)].pivot_table(index=["condition", "noise"], columns="snr",
                                                   values=f"d_{m}", aggfunc="mean")
        print(t.round(2 if "stoi" in m else 1).to_markdown(), "\n")

    print("## Input-level check: noisy STOI by build (published reference, Chen et al. 2016 "
          "Table II, 20-talker babble: 0.541 at -5 dB, 0.612 at -2 dB)\n")
    t = d[d.condition == "noisy"].pivot_table(index="noise", columns="snr", values="stoi", aggfunc="mean")
    print(t.round(3).to_markdown(), "\n")

    print("## Paired build contrasts, SI-SDR improvement (dB), same targets; 95 % bootstrap CI over mixtures\n")
    print("| Model | SNR | Contrast | What it isolates | Difference [95 % CI] |\n|---|---|---|---|---|")
    for c in conds:
        for snr in sorted(d.snr.unique()):
            sub = d[(d.condition == c) & (d.snr == snr)].set_index(["noise", "k"])["d_si_sdr"]
            for a, b, what in CONTRASTS:
                x = (sub.loc[a] - sub.loc[b]).to_numpy()
                lo, hi = boot_ci(x)
                print(f"| {c} | {snr:+g} | {a} - {b} | {what} | {x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] |")


if __name__ == "__main__":
    main(sys.argv[1])
