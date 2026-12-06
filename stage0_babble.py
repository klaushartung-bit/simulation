"""Stage 0 of the data-scale test: re-score trained models on babble built in different ways,
with the metrics the published comparison uses. No training.

Question: is our near-zero babble gain caused by how our test babble is built (8 utterances drawn
from only the 3 test speakers who are not the target) rather than by too little training data?

Babble constructions (each mixture: target from the 4 unseen test speakers; every babble utterance
is normalised to unit RMS before summing, as in modenh.data.NoiseBank):
  b8_test3      current test babble: 8 utterances from the 3 non-target test speakers (<= 3 voices)
  b5_unseen5    5 distinct voices, one utterance each: 3 non-target test + 2 validation speakers
  b20_unseen5   20 utterances from the same 5 unseen voices (talker count up, voices fixed)
  b8_seen8      8 distinct voices from the 18 training + 2 validation speakers
  b20_seen20    20 distinct voices: all 18 training + 2 validation speakers
The *_seen* builds use voices the models heard as babble during training, so they are an
optimistic bound on voice diversity, not a clean unseen test.
Cafeteria (PCAFETER, test segment of the DEMAND recording) is scored as an unchanged reference.

Metrics per mixture: SI-SDR, plain SNR of the output (no scaling, as in the papers' "SNR
improvement"), STOI and ESTOI. Improvements are output minus input of the same metric.

python stage0_babble.py --runs tf=runs/tf/best.pt mod=runs/mod/best.pt erb=runs/rep_erb-pow-log/best.pt \
    --out results/stage0
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np
import torch
from pystoi import stoi

from modenh import data as D
from modenh.common import si_sdr

BUILDS = ["b8_test3", "b5_unseen5", "b20_unseen5", "b8_seen8", "b20_seen20"]
SNRS = [-5.0, -2.0, 0.0, 5.0]


def snr_out(est: np.ndarray, ref: np.ndarray) -> float:
    """Plain output SNR: 10 log10(|s|^2 / |s - s_hat|^2), no scaling or mean removal."""
    return float(10 * np.log10((np.sum(ref ** 2) + 1e-12) / (np.sum((ref - est) ** 2) + 1e-12)))


def metrics(args):
    est, ref = args
    return (si_sdr(est, ref), snr_out(est, ref),
            stoi(ref, est, D.SR, extended=False), stoi(ref, est, D.SR, extended=True))


def by_speaker(utts):
    out: dict[str, list] = {}
    for u in utts:
        out.setdefault(u.speaker, []).append(u)
    return out


def babble(build: str, n: int, rng, target_spk: str, test_sp, val_sp, train_sp) -> np.ndarray:
    """Sum of unit-RMS speech crops; voice pools depend on the build (see module docstring)."""
    test_nt = {k: v for k, v in test_sp.items() if k != target_spk}
    if build == "b8_test3":                       # identical rule to NoiseBank.sample
        pool = [u for v in test_nt.values() for u in v]
        picks = [pool[i] for i in rng.choice(len(pool), 8, replace=False)]
    elif build in ("b5_unseen5", "b20_unseen5"):
        voices = {**test_nt, **val_sp}
        assert len(voices) == 5, len(voices)
        if build == "b5_unseen5":
            picks = [v[rng.integers(len(v))] for v in voices.values()]
        else:                                     # 4 distinct utterances per voice
            picks = [u for v in voices.values() for u in (v[i] for i in rng.choice(len(v), 4, replace=False))]
    elif build in ("b8_seen8", "b20_seen20"):
        voices = {**train_sp, **val_sp}
        assert len(voices) == 20, len(voices)
        keys = sorted(voices)
        chosen = keys if build == "b20_seen20" else [keys[i] for i in rng.choice(len(keys), 8, replace=False)]
        picks = [voices[k][rng.integers(len(voices[k]))] for k in chosen]
    else:
        raise ValueError(build)
    x = np.zeros(n, np.float32)
    for u in picks:
        seg = D._crop(u.audio, n, rng)
        x += seg / (seg.std() + 1e-8)
    return x / (x.std() + 1e-8)


def build_items(per_cell: int, seg_len: int, seed: int = 4321):
    test = D.load_speech("test")
    test_sp, val_sp, train_sp = by_speaker(test), by_speaker(D.load_speech("val")), by_speaker(D.load_speech("train"))
    caf = D.load_demand("PCAFETER", "test")
    items = []
    for i, nt in enumerate(BUILDS + ["PCAFETER"]):
        for j, snr in enumerate(SNRS):
            # same target crops for every noise build at a given SNR -> paired comparisons
            rng_t = np.random.default_rng([seed, 99, j])
            rng_n = np.random.default_rng([seed, i, j])
            for k in range(per_cell):
                u = test[rng_t.integers(len(test))]
                s = D.crop_speech(u.audio, seg_len, rng_t)
                if nt == "PCAFETER":
                    nz = D._crop(caf, seg_len, rng_n).copy()
                    nz = nz / (nz.std() + 1e-8)
                else:
                    nz = babble(nt, seg_len, rng_n, u.speaker, test_sp, val_sp, train_sp)
                y, s = D.mix_at_snr(s, nz, snr)
                y, s = D.normalize_pair(y, s, -25.0)
                items.append(dict(noise=nt, snr=snr, utt=u.name, speaker=u.speaker, k=k, mix=y, clean=s))
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--per_cell", type=int, default=30)
    p.add_argument("--seg", type=float, default=6.0)
    p.add_argument("--out", default="results/stage0")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    from evaluate import load_run
    from modenh.transforms import ModulationTransform
    mt = ModulationTransform()
    runs = {kv.split("=")[0]: load_run(kv.split("=")[1], mt) for kv in a.runs}

    seg = int(a.seg * D.SR)
    items = build_items(a.per_cell, seg)
    print(f"mixtures: {len(items)}", flush=True)
    rows, t0 = [], time.time()
    with Pool(a.threads) as pool:
        for c0 in range(0, len(items), a.per_cell):
            cell = items[c0:c0 + a.per_cell]
            y = torch.from_numpy(np.stack([i["mix"] for i in cell]))
            s = torch.from_numpy(np.stack([i["clean"] for i in cell]))
            outs = {"noisy": y.numpy()}
            with torch.no_grad():
                X, S = mt.stft(y), mt.stft(s)
                outs["oracle_mag"] = mt.synthesize_from_A(mt.compress(S), X, seg).numpy()
                for name, m in runs.items():
                    A_hat, _ = m(X)
                    outs[name] = mt.synthesize_from_A(A_hat, X, seg).numpy()
            refs = s.numpy()
            for cond, est in outs.items():
                res = pool.map(metrics, [(est[k], refs[k]) for k in range(len(cell))])
                for it, (sd, sn, st, es) in zip(cell, res):
                    rows.append(dict(noise=it["noise"], snr=it["snr"], k=it["k"], utt=it["utt"],
                                     speaker=it["speaker"], condition=cond,
                                     si_sdr=sd, snr_out=sn, stoi=st, estoi=es))
            print(f"{cell[0]['noise']:>12s} {cell[0]['snr']:+g} dB done ({time.time() - t0:.0f}s)", flush=True)

    path = os.path.join(a.out, "metrics.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    main()
