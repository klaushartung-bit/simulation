"""Evaluate all conditions on the fixed test grid (noise type x SNR) of unseen speakers.

Conditions
  noisy        unprocessed mixture
  oracle_mag   clean compressed magnitude + noisy phase   (ceiling for any magnitude-only method)
  oracle_mod   ideal ratio mask on |Z| (clipped to [0, mask_max]) + noisy modulation phase
               + noisy acoustic phase                    (ceiling for modulation-domain real masking)
  <run name>   each trained model passed via --runs name=path/to/best.pt

python evaluate.py --runs tf=runs/tf/best.pt mod=runs/mod/best.pt --out results
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np
import soundfile as sf
import torch
from pesq import pesq
from pystoi import stoi

from modenh import data as D
from modenh.common import TEST_SNRS, setup_split, si_sdr
from modenh.models import build_model
from modenh.transforms import ModulationTransform


def metrics(args):
    est, ref = args
    try:
        p = pesq(D.SR, ref, est, "wb")
    except Exception:
        p = float("nan")
    return si_sdr(est, ref), p, stoi(ref, est, D.SR, extended=True)


def load_run(path: str, mt: ModulationTransform):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    if a.get("rep"):
        from modenh.reps import Rep, RepMaskNet
        m = RepMaskNet(Rep(*a["rep"].split("-"), mt=mt), d_model=a["d_model"], n_layers=a["layers"],
                       n_heads=a["heads"], d_ff=a["d_ff"])
        m.load_state_dict(ck["state"])
        m.eval()
        return m
    m = build_model(a["domain"], mt, d_model=a["d_model"], n_layers=a["layers"], n_heads=a["heads"],
                    d_ff=a["d_ff"], mask_max=a.get("mask_max", 1.0))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--per_cell", type=int, default=30)
    p.add_argument("--seg", type=float, default=6.0)
    p.add_argument("--oracle_mask_max", type=float, default=2.0)
    p.add_argument("--out", default="results")
    p.add_argument("--models_only", action="store_true", help="skip noisy/oracle conditions")
    p.add_argument("--save_examples", nargs="*", default=["babble:0", "STRAFFIC:0", "PCAFETER:0", "TBUS:0"])
    a = p.parse_args()
    torch.set_num_threads(4)
    os.makedirs(a.out, exist_ok=True)
    mt = ModulationTransform()
    runs = {kv.split("=")[0]: load_run(kv.split("=")[1], mt) for kv in a.runs}

    speech, noise = setup_split("test")
    seg = int(a.seg * D.SR)
    items = D.fixed_set(speech, noise, D.NOISE_TYPES, TEST_SNRS, a.per_cell, seg, seed=1234)
    print(f"test mixtures: {len(items)} from {len({i['speaker'] for i in items})} speakers", flush=True)

    rows = []
    t0 = time.time()
    pool = Pool(4)
    ex_dir = os.path.join(a.out, "audio")
    for c0 in range(0, len(items), a.per_cell):
        cell = items[c0:c0 + a.per_cell]
        y = torch.from_numpy(np.stack([i["mix"] for i in cell]))
        s = torch.from_numpy(np.stack([i["clean"] for i in cell]))
        outs = {} if a.models_only else {"noisy": y.numpy()}
        with torch.no_grad():
            X, S = mt.stft(y), mt.stft(s)
            A_s = mt.compress(S)
            if not a.models_only:
                outs["oracle_mag"] = mt.synthesize_from_A(A_s, X, seg).numpy()
                Zy, Zs = mt.mod_forward(mt.compress(X)), mt.mod_forward(A_s)
                irm = (Zs.abs() / (Zy.abs() + 1e-8)).clamp(0, a.oracle_mask_max)
                outs["oracle_mod"] = mt.synthesize_from_Z(irm * Zy, X, seg).numpy()
            for name, m in runs.items():
                A_hat, _ = m(X)
                outs[name] = mt.synthesize_from_A(A_hat, X, seg).numpy()
        refs = s.numpy()
        for cond, est in outs.items():
            res = pool.map(metrics, [(est[k], refs[k]) for k in range(len(cell))])
            for it, (sd, pq, es) in zip(cell, res):
                rows.append(dict(noise=it["noise"], snr=it["snr"], utt=it["utt"], speaker=it["speaker"],
                                 condition=cond, si_sdr=sd, pesq=pq, estoi=es))
        tag = f"{cell[0]['noise']}:{cell[0]['snr']:g}"
        if tag in a.save_examples:
            os.makedirs(ex_dir, exist_ok=True)
            base = f"{cell[0]['noise']}_{cell[0]['snr']:+g}dB"
            sf.write(os.path.join(ex_dir, f"{base}_clean.wav"), refs[0], D.SR)
            for cond, est in outs.items():
                sf.write(os.path.join(ex_dir, f"{base}_{cond}.wav"), est[0] / max(1.0, np.abs(est[0]).max()), D.SR)
        print(f"{tag:>14s} done  ({time.time() - t0:.0f}s)", flush=True)
    pool.close()

    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", os.path.join(a.out, "metrics.csv"))


if __name__ == "__main__":
    main()
