"""Shared helpers: data setup, metrics."""
from __future__ import annotations

import os

import numpy as np
import torch

from . import data as D

VAL_SNRS = [-5.0, 5.0, 15.0]
TEST_SNRS = [-5.0, 0.0, 5.0, 10.0, 15.0]


def ltas_train(seed: int = 0) -> np.ndarray:
    """Long-term speech spectrum from training speakers only (cached)."""
    path = os.path.join(D.ROOT, f"ltas_train_seed{seed}.npy")
    if os.path.exists(path):
        return np.load(path)
    ltas = D.long_term_spectrum(D.load_speech("train", seed))
    np.save(path, ltas)
    return ltas


def setup_split(split: str, seed: int = 0):
    speech = D.load_speech(split, seed)
    noise = D.NoiseBank(split, speech, ltas_train(seed))
    return speech, noise


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    est = est - est.mean()
    ref = ref - ref.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return float(10 * np.log10((np.sum(t ** 2) + 1e-12) / (np.sum((est - t) ** 2) + 1e-12)))


def si_sdr_torch(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    a = (est * ref).sum(-1, keepdim=True) / ((ref ** 2).sum(-1, keepdim=True) + 1e-12)
    t = a * ref
    return 10 * torch.log10(((t ** 2).sum(-1) + 1e-12) / (((est - t) ** 2).sum(-1) + 1e-12))
