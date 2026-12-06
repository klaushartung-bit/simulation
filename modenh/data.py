"""Clean speech, noise generation and speech+noise mixing at controlled SNR.

Speech : 2650 clean LibriSpeech utterances (24 speakers, 9.2 h, 16 kHz) distributed in the
         "Degraded Librispeech" Zenodo record (doi:10.5281/zenodo.8380442, file clean_ls.tar.gz).
         Split by speaker: 18 train / 2 validation / 4 test speakers.
Noise  : 9 types.
         Synthetic  white      flat spectrum, stationary
                    pink       1/f spectrum, stationary
                    ssn_am4    speech-shaped noise, 100 % amplitude-modulated at 4 Hz
                               (puts noise energy in the 2-8 Hz band where speech modulations live)
                    babble     sum of 8 talkers drawn from the same speaker split (never the target)
         Recorded   DEMAND channel 1 (doi:10.5281/zenodo.1227121, CC-BY-4.0): PCAFETER (cafeteria),
                    STRAFFIC (street), TMETRO (metro), DKITCHEN (kitchen), DWASHING (washing machine)
                    Each 300 s recording is split in time: 0-60 % train, 60-70 % val, 70-100 % test.
"""
from __future__ import annotations

import glob
import os
import zipfile
from dataclasses import dataclass

import numpy as np
import soundfile as sf

SR = 16000
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SYNTH_NOISES = ["white", "pink", "ssn_am4", "babble"]
DEMAND_NOISES = ["PCAFETER", "STRAFFIC", "TMETRO", "DKITCHEN", "DWASHING"]
NOISE_TYPES = SYNTH_NOISES + DEMAND_NOISES
DEMAND_SPLITS = {"train": (0.0, 0.6), "val": (0.6, 0.7), "test": (0.7, 1.0)}


# ----------------------------------------------------------------------------- speech
def speaker_split(seed: int = 0):
    files = sorted(glob.glob(os.path.join(ROOT, "clean_ls", "CLEAN", "*", "*", "*.wav")))
    if not files:
        raise FileNotFoundError("clean speech not found under data/clean_ls; run prepare_data.py")
    spks = sorted({f.split(os.sep)[-3] for f in files}, key=int)
    perm = np.random.default_rng(seed).permutation(len(spks))
    spks = [spks[i] for i in perm]
    groups = {"train": spks[:18], "val": spks[18:20], "test": spks[20:24]}
    return {k: [f for f in files if f.split(os.sep)[-3] in v] for k, v in groups.items()}, groups


@dataclass
class Utterance:
    audio: np.ndarray
    speaker: str
    name: str


def load_speech(split: str, seed: int = 0) -> list[Utterance]:
    files = speaker_split(seed)[0]
    out = []
    for f in files[split]:
        x, sr = sf.read(f, dtype="float32")
        assert sr == SR
        out.append(Utterance(x, f.split(os.sep)[-3], os.path.basename(f)[:-4]))
    return out


# ----------------------------------------------------------------------------- noise
def load_demand(name: str, split: str) -> np.ndarray:
    path = os.path.join(ROOT, "noise", f"{name}_ch01.wav")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with zipfile.ZipFile(os.path.join(ROOT, "raw", f"{name}_16k.zip")) as z:
            with z.open(f"{name}/ch01.wav") as fh, open(path, "wb") as out:
                out.write(fh.read())
    x, sr = sf.read(path, dtype="float32")
    assert sr == SR
    a, b = DEMAND_SPLITS[split]
    return x[int(a * len(x)): int(b * len(x))]


def long_term_spectrum(utts: list[Utterance], n_fft: int = 512) -> np.ndarray:
    """Average power spectrum of speech (used to shape speech-shaped noise)."""
    from scipy.signal import welch
    acc = np.zeros(n_fft // 2 + 1)
    for u in utts:
        _, p = welch(u.audio, fs=SR, nperseg=n_fft)
        acc += p
    return acc / len(utts)


def _shaped_noise(n: int, mag_fn, rng) -> np.ndarray:
    spec = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
    f = np.fft.rfftfreq(n, 1 / SR)
    x = np.fft.irfft(spec * mag_fn(f), n)
    return (x / (x.std() + 1e-12)).astype(np.float32)


def _crop(x: np.ndarray, n: int, rng) -> np.ndarray:
    if len(x) < n:
        x = np.tile(x, int(np.ceil(n / len(x))))
    s = rng.integers(0, len(x) - n + 1)
    return x[s: s + n]


class NoiseBank:
    def __init__(self, split: str, speech: list[Utterance], ltas: np.ndarray):
        self.split = split
        self.speech = speech
        self.demand = {k: load_demand(k, split) for k in DEMAND_NOISES}
        f_ltas = np.fft.rfftfreq(2 * (len(ltas) - 1), 1 / SR)
        amp = np.sqrt(ltas)
        self._ssn_mag = lambda f: np.interp(f, f_ltas, amp)

    def sample(self, ntype: str, n: int, rng, exclude_speaker: str | None = None) -> np.ndarray:
        if ntype == "white":
            x = rng.standard_normal(n).astype(np.float32)
        elif ntype == "pink":
            x = _shaped_noise(n, lambda f: 1.0 / np.sqrt(np.maximum(f, 20.0)), rng)
        elif ntype == "ssn_am4":
            ssn = _shaped_noise(n, self._ssn_mag, rng)
            t = np.arange(n) / SR
            x = ssn * (1.0 + np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 2 * np.pi))).astype(np.float32)
        elif ntype == "babble":
            pool = [u for u in self.speech if u.speaker != exclude_speaker]
            x = np.zeros(n, np.float32)
            for i in rng.choice(len(pool), 8, replace=False):
                seg = _crop(pool[i].audio, n, rng)
                x += seg / (seg.std() + 1e-8)
        elif ntype in self.demand:
            x = _crop(self.demand[ntype], n, rng).copy()
        else:
            raise ValueError(ntype)
        return x / (x.std() + 1e-8)


# ----------------------------------------------------------------------------- mixing
def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float):
    """Scale noise so that 10*log10(P_clean / P_noise) = snr_db; return (mixture, clean)."""
    ps = np.mean(clean ** 2) + 1e-12
    pn = np.mean(noise ** 2) + 1e-12
    g = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return clean + g * noise, clean


def normalize_pair(mix: np.ndarray, clean: np.ndarray, level_db: float):
    """Apply the same gain to mixture and clean so the mixture RMS is level_db dBFS, no clipping."""
    g = 10 ** (level_db / 20) / (np.sqrt(np.mean(mix ** 2)) + 1e-12)
    peak = np.max(np.abs(mix)) * g
    if peak > 0.99:
        g *= 0.99 / peak
    return (mix * g).astype(np.float32), (clean * g).astype(np.float32)


def crop_speech(x: np.ndarray, n: int, rng) -> np.ndarray:
    if len(x) >= n:
        s = rng.integers(0, len(x) - n + 1)
        return x[s: s + n]
    out = np.zeros(n, np.float32)
    s = rng.integers(0, n - len(x) + 1)
    out[s: s + len(x)] = x
    return out


class MixtureSampler:
    """On-the-fly training mixtures: random utterance crop, random noise type, random SNR."""

    def __init__(self, speech, noise: NoiseBank, seg_len: int, snr_range=(-7.5, 17.5),
                 level_range=(-35.0, -15.0), noise_types=NOISE_TYPES, seed: int = 0):
        self.speech, self.noise, self.n = speech, noise, seg_len
        self.snr_range, self.level_range, self.noise_types = snr_range, level_range, noise_types
        self.rng = np.random.default_rng(seed)

    def batch(self, bs: int):
        mixes, cleans = [], []
        for _ in range(bs):
            u = self.speech[self.rng.integers(len(self.speech))]
            s = crop_speech(u.audio, self.n, self.rng)
            nt = self.noise_types[self.rng.integers(len(self.noise_types))]
            nz = self.noise.sample(nt, self.n, self.rng, exclude_speaker=u.speaker)
            y, s = mix_at_snr(s, nz, self.rng.uniform(*self.snr_range))
            y, s = normalize_pair(y, s, self.rng.uniform(*self.level_range))
            mixes.append(y)
            cleans.append(s)
        return np.stack(mixes), np.stack(cleans)


def fixed_set(speech, noise: NoiseBank, noise_types, snrs, per_cell: int, seg_len: int, seed: int):
    """Deterministic evaluation set: per (noise type, SNR) cell, `per_cell` mixtures."""
    items = []
    for i, nt in enumerate(noise_types):
        for j, snr in enumerate(snrs):
            rng = np.random.default_rng([seed, i, j])
            for k in range(per_cell):
                u = speech[rng.integers(len(speech))]
                s = crop_speech(u.audio, seg_len, rng)
                nz = noise.sample(nt, seg_len, rng, exclude_speaker=u.speaker)
                y, s = mix_at_snr(s, nz, snr)
                y, s = normalize_pair(y, s, -25.0)
                items.append(dict(noise=nt, snr=snr, utt=u.name, speaker=u.speaker, mix=y, clean=s))
    return items
