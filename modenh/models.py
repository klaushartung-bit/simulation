"""Transformer mask estimators for the time-frequency (TF) and modulation domains.

Both systems share the same Transformer core (pre-norm encoder, GELU, sinusoidal positions,
non-causal self-attention) and the same training target: the compressed acoustic magnitude
A_clean = |S|**0.3. They differ only in the representation the Transformer sees and masks:

  TFMaskNet   token = one STFT frame (8 ms hop, 125 tokens/s)
              features = log|X[:, t]|          (F = 257)
              output   = real mask on A[:, t]  (F = 257)

  ModMaskNet  token = one modulation frame (64 ms hop, 15.6 tokens/s)
              features = log|Z[:, :, k]|       (F x M = 257 x 17 = 4369)
              output   = real mask on complex Z[:, :, k] (noisy modulation phase kept)
              -> inverse modulation STFT -> A_hat

In both cases the waveform is rebuilt with the noisy acoustic phase.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .transforms import ModulationTransform


class SinusoidalPE(nn.Module):
    def __init__(self, d: int, max_len: int = 8000):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.pe[: h.shape[1]].unsqueeze(0)


class MaskTransformer(nn.Module):
    """(B, L, in_dim) features -> (B, L, out_dim) mask in [0, mask_max]."""

    def __init__(self, in_dim: int, out_dim: int, d_model: int = 128, n_layers: int = 4,
                 n_heads: int = 4, d_ff: int = 512, dropout: float = 0.1, mask_max: float = 1.0,
                 raw_output: bool = False):
        super().__init__()
        self.raw_output = raw_output
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model))
        self.pe = SinusoidalPE(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, out_dim))
        self.mask_max = mask_max

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h = self.pe(self.inp(feats))
        h = self.encoder(h)
        if self.raw_output:
            return self.out(h)
        return self.mask_max * torch.sigmoid(self.out(h))


class TFMaskNet(nn.Module):
    domain = "tf"

    def __init__(self, mt: ModulationTransform, **kw):
        super().__init__()
        self.mt = mt
        F = mt.cfg.n_freq
        self.net = MaskTransformer(F, F, **kw)

    def forward(self, X: torch.Tensor):
        """X: noisy complex STFT (B, F, T) -> (A_hat (B, F, T), mask)."""
        A = self.mt.compress(X)
        feats = torch.log(X.abs() + 1e-5).transpose(1, 2)          # (B, T, F)
        mask = self.net(feats).transpose(1, 2)                      # (B, F, T)
        return mask * A, mask


class ModMaskNet(nn.Module):
    domain = "mod"

    def __init__(self, mt: ModulationTransform, **kw):
        super().__init__()
        self.mt = mt
        F, M = mt.cfg.n_freq, mt.cfg.n_mod
        self.F, self.M = F, M
        self.net = MaskTransformer(F * M, F * M, **kw)

    def forward(self, X: torch.Tensor):
        A = self.mt.compress(X)
        Z = self.mt.mod_forward(A)                                  # (B, F, M, K)
        B, F, M, K = Z.shape
        feats = torch.log(Z.abs() + 1e-5).permute(0, 3, 1, 2).reshape(B, K, F * M)
        mask = self.net(feats).reshape(B, K, F, M).permute(0, 2, 3, 1)  # (B, F, M, K)
        A_hat = self.mt.mod_inverse(mask * Z, X.shape[-1]).clamp_min(0.0)
        return A_hat, mask


def build_model(domain: str, mt: ModulationTransform, **kw) -> nn.Module:
    if domain == "tf":
        return TFMaskNet(mt, **kw)
    if domain == "mod":
        return ModMaskNet(mt, **kw)
    raise ValueError(domain)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
