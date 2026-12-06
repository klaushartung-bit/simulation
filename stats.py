"""Paired comparisons between conditions on the same test mixtures.

Confidence intervals: 95 % percentile bootstrap (10,000 resamples) that resamples *utterances*
(clusters), because one test utterance can appear in several noise/SNR cells.
There are only 4 test speakers, so per-speaker means are listed rather than bootstrapped.

python stats.py results/metrics.csv [results/seeds/metrics.csv] [results/reps/metrics.csv] > results/stats.md
Conditions other than the baseline set (e.g. the log-scale representations "erb-log-lin") are each
compared with TF (= lin-pow-none) and Mod (= lin-pow-lin) in a separate table.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

import numpy as np

METRICS = ["si_sdr", "pesq", "estoi"]
NAMES = {"tf": "TF", "mod": "Mod", "mod_long": "Mod 4x", "mod_s1": "Mod seed 1", "mod_s2": "Mod seed 2",
         "tf_s1": "TF seed 1", "tf_s2": "TF seed 2", "mod_3seeds": "Mod (mean of 3 seeds)",
         "tf_3seeds": "TF (mean of 3 seeds)"}
BASE = {"noisy", "tf", "mod", "mod_long", "mod_s1", "mod_s2", "tf_s1", "tf_s2", "mod_3seeds", "tf_3seeds"}
SEEDS = {"mod_3seeds": ("mod", "mod_s1", "mod_s2"), "tf_3seeds": ("tf", "tf_s1", "tf_s2")}


def name(c):
    return NAMES.get(c, c)


def load(paths):
    data = defaultdict(dict)    # (noise, snr, idx-in-cell) -> condition -> row
    meta = {}
    for path in paths:
        counter = defaultdict(int)
        for r in csv.DictReader(open(path)):
            cell = (r["noise"], float(r["snr"]), r["condition"])
            k = (r["noise"], float(r["snr"]), counter[cell])
            counter[cell] += 1
            data[k][r["condition"]] = {m: float(r[m]) for m in METRICS}
            meta[k] = (r["utt"], r["speaker"])
    return data, meta


def cluster_boot(diff, clusters, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=diff)
    cnts = np.bincount(inv)
    draws = rng.integers(0, len(ids), size=(n, len(ids)))
    means = sums[draws].sum(1) / cnts[draws].sum(1)
    return np.percentile(means, [2.5, 97.5])


def compare(data, meta, a, b, subset=None):
    keys = [k for k in data if a in data[k] and b in data[k] and (subset is None or subset(k))]
    out = {}
    for m in METRICS:
        d = np.array([data[k][a][m] - data[k][b][m] for k in keys])
        ok = ~np.isnan(d)
        d = d[ok]
        cl = np.array([meta[k][0] for k, o in zip(keys, ok) if o])
        lo, hi = cluster_boot(d, cl)
        out[m] = (d.mean(), lo, hi, (d > 0).mean(), len(d))
    return out


def fmt(m, v):
    mean, lo, hi, win, n = v
    f = "{:+.2f}" if m == "si_sdr" else "{:+.3f}"
    return f"{f.format(mean)} [{f.format(lo)}, {f.format(hi)}]"


def main():
    data, meta = load(sys.argv[1:])
    conds = set().union(*[set(v) for v in data.values()])
    # seed-averaged systems: per mixture, the mean over the three training seeds
    for avg, members in SEEDS.items():
        if all(c in conds for c in members):
            for k in data:
                if all(c in data[k] for c in members):
                    data[k][avg] = {m: float(np.mean([data[k][c][m] for c in members])) for m in METRICS}
    conds = set().union(*[set(v) for v in data.values()])
    pairs = [(a, b) for a, b in [("mod", "tf"), ("mod_long", "tf"), ("mod_long", "mod"),
                                 ("mod_s1", "tf"), ("mod_s2", "tf"), ("mod", "tf_s1"), ("mod", "tf_s2"),
                                 ("mod_3seeds", "tf_3seeds")] if a in conds and b in conds]
    n_utt = len({u for u, _ in meta.values()})
    print(f"Paired differences on {len(data)} test mixtures ({n_utt} distinct utterances, 4 speakers). "
          "Mean [95 % utterance-cluster bootstrap CI]; win = share of mixtures where the first system is better.\n")
    print("| Comparison | SI-SDR (dB) | PESQ | ESTOI | Win rate SI-SDR |")
    print("|---|---|---|---|---|")
    for a, b in pairs:
        r = compare(data, meta, a, b)
        print(f"| {NAMES[a]} − {NAMES[b]} | {fmt('si_sdr', r['si_sdr'])} | {fmt('pesq', r['pesq'])} | "
              f"{fmt('estoi', r['estoi'])} | {r['si_sdr'][3]:.0%} |")

    seeds = [c for c in ("tf", "tf_s1", "tf_s2", "mod", "mod_s1", "mod_s2") if c in conds]
    if len(seeds) > 2:
        print("\n**Mean over all test mixtures per training seed** (spread = training randomness, "
              "which the bootstrap CIs above do not include)\n")
        print("| System | SI-SDR (dB) | PESQ | ESTOI |\n|---|---|---|---|")
        for c in seeds:
            v = [data[k][c] for k in data if c in data[k]]
            print(f"| {NAMES[c]} | {np.mean([x['si_sdr'] for x in v]):.2f} | {np.nanmean([x['pesq'] for x in v]):.3f} | "
                  f"{np.mean([x['estoi'] for x in v]):.3f} |")

    reps = sorted(c for c in conds if c not in BASE and not c.startswith("oracle"))
    if reps:
        print("\n**Log-scale representations (freq-amp-mod) vs. the linear baselines** "
              "(TF = lin-pow-none, Mod = lin-pow-lin)\n")
        print("| Comparison | SI-SDR (dB) | PESQ | ESTOI | Win rate SI-SDR |")
        print("|---|---|---|---|---|")
        for a in reps:
            for b in ("tf", "mod"):
                if b not in conds:
                    continue
                r = compare(data, meta, a, b)
                print(f"| {a} − {NAMES[b]} | {fmt('si_sdr', r['si_sdr'])} | {fmt('pesq', r['pesq'])} | "
                      f"{fmt('estoi', r['estoi'])} | {r['si_sdr'][3]:.0%} |")

    for metric in ("si_sdr", "estoi"):
        print(f"\n**{metric.upper().replace('_', '-')} difference per noise type**\n")
        print("| Noise | " + " | ".join(f"{NAMES[a]} − {NAMES[b]}" for a, b in pairs) + " |")
        print("|---" * (len(pairs) + 1) + "|")
        for noise in dict.fromkeys(k[0] for k in data):
            cells = [fmt(metric, compare(data, meta, a, b, lambda k: k[0] == noise)[metric]) for a, b in pairs]
            n_mix = sum(1 for k in data if k[0] == noise and pairs[0][0] in data[k] and pairs[0][1] in data[k])
            print(f"| {noise} (n={n_mix}) | " + " | ".join(cells) + " |")

    print("\n**SI-SDR difference per test speaker (mean over that speaker's mixtures)**\n")
    spks = sorted({s for _, s in meta.values()}, key=int)
    print("| Comparison | " + " | ".join(f"spk {s}" for s in spks) + " |")
    print("|---" * (len(spks) + 1) + "|")
    for a, b in pairs:
        cells = []
        for s in spks:
            keys = [k for k in data if meta[k][1] == s and a in data[k] and b in data[k]]
            d = np.mean([data[k][a]["si_sdr"] - data[k][b]["si_sdr"] for k in keys])
            cells.append(f"{d:+.2f} (n={len(keys)})")
        print(f"| {NAMES[a]} − {NAMES[b]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
