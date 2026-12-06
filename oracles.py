"""Oracle ceilings for all 12 representations (freq x amp x mod), no training involved.

For each representation: ideal magnitude in that representation + the noisy phase *in that
representation* (acoustic phase; plus modulation phase for 'lin', band-signal phase for 'log').
This is the best a real-valued mask in that representation could do.

python oracles.py --per_cell 10 --out results/oracles.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
from multiprocessing import Pool

import numpy as np
import torch

from evaluate import metrics
from modenh import data as D
from modenh.common import TEST_SNRS, setup_split
from modenh.reps import Rep
from modenh.transforms import ModulationTransform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per_cell", type=int, default=10)
    p.add_argument("--seg", type=float, default=6.0)
    p.add_argument("--out", default="results/oracles.csv")
    a = p.parse_args()
    torch.set_num_threads(4)
    mt = ModulationTransform()
    reps = [Rep(f, am, mo, mt) for f, am, mo in itertools.product(["lin", "erb"], ["pow", "log"], ["none", "lin", "log"])]
    speech, noise = setup_split("test")
    seg = int(a.seg * D.SR)
    items = D.fixed_set(speech, noise, D.NOISE_TYPES, TEST_SNRS, a.per_cell, seg, seed=1234)
    rows = []
    pool = Pool(4)
    for c0 in range(0, len(items), a.per_cell):
        cell = items[c0:c0 + a.per_cell]
        y = torch.from_numpy(np.stack([i["mix"] for i in cell]))
        s = torch.from_numpy(np.stack([i["clean"] for i in cell]))
        refs = s.numpy()
        with torch.no_grad():
            X, S = mt.stft(y), mt.stft(s)
            outs = {"noisy": y.numpy()}
            for rep in reps:
                mag = rep.oracle(rep.analyze(X), rep.analyze(S))
                outs[rep.name] = mt.istft(mag * X / (X.abs() + 1e-12), seg).numpy()
        for cond, est in outs.items():
            res = pool.map(metrics, [(est[k], refs[k]) for k in range(len(cell))])
            for it, (sd, pq, es) in zip(cell, res):
                rows.append(dict(noise=it["noise"], snr=it["snr"], utt=it["utt"], speaker=it["speaker"],
                                 condition=cond, si_sdr=sd, pesq=pq, estoi=es))
        print(f"{cell[0]['noise']}:{cell[0]['snr']:g} done", flush=True)
    pool.close()
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # summary
    print("\n| Representation (freq-amp-mod) | SI-SDR (dB) | PESQ | ESTOI |\n|---|---|---|---|")
    for cond in outs:
        v = [r for r in rows if r["condition"] == cond]
        print(f"| {cond} | {np.mean([r['si_sdr'] for r in v]):.1f} | {np.nanmean([r['pesq'] for r in v]):.2f} | "
              f"{np.mean([r['estoi'] for r in v]):.3f} |")


if __name__ == "__main__":
    main()
