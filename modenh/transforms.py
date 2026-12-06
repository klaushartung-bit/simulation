"""Two-stage signal representation: waveform -> time-frequency (STFT) -> modulation domain.

Stage 1 (acoustic STFT):   x[n]          -> X[f, t]        complex, F = n_fft/2 + 1 bins
Compression:               A[f, t] = |X[f, t]| ** power   (power-law compressed magnitude)
Stage 2 (modulation STFT): A[f, :]       -> Z[f, m, k]     complex, a second STFT taken
                           along the frame axis t of every acoustic frequency bin f.
                           m indexes modulation frequency, k indexes modulation frame.

Both stages use Hann windows with 75 % overlap, so each STFT is exactly invertible by
weighted overlap-add (torch.istft). The only information that is *not* carried by Z is the
acoustic phase angle(X), which is discarded when taking the magnitude. Reconstruction
therefore re-uses a phase from elsewhere (here: the phase of the noisy mixture).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class TFConfig:
    sr: int = 16000
    n_fft: int = 512        # 32 ms analysis window at 16 kHz
    hop: int = 128          # 8 ms hop  -> 125 frames / s
    mod_win: int = 32       # 32 frames = 256 ms modulation window
    mod_hop: int = 8        # 8 frames  = 64 ms modulation hop -> 15.6 modulation frames / s
    power: float = 0.3      # magnitude compression exponent
    eps: float = 1e-8

    @property
    def n_freq(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def n_mod(self) -> int:
        return self.mod_win // 2 + 1

    @property
    def frame_rate(self) -> float:
        return self.sr / self.hop

    def mod_freqs_hz(self) -> torch.Tensor:
        return torch.arange(self.n_mod) * self.frame_rate / self.mod_win

    def acoustic_freqs_hz(self) -> torch.Tensor:
        return torch.arange(self.n_freq) * self.sr / self.n_fft


class ModulationTransform:
    """Forward / inverse transforms between waveform, STFT and modulation domain."""

    def __init__(self, cfg: TFConfig | None = None, device: str | torch.device = "cpu"):
        self.cfg = cfg or TFConfig()
        self.device = torch.device(device)
        self.win = torch.hann_window(self.cfg.n_fft, device=self.device)
        self.mod_window = torch.hann_window(self.cfg.mod_win, device=self.device)

    # ---------------- stage 1: acoustic STFT ----------------
    def stft(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N) real -> X: (B, F, T) complex."""
        c = self.cfg
        return torch.stft(x, c.n_fft, c.hop, window=self.win, center=True,
                          return_complex=True)

    def istft(self, X: torch.Tensor, length: int) -> torch.Tensor:
        c = self.cfg
        return torch.istft(X, c.n_fft, c.hop, window=self.win, center=True, length=length)

    def compress(self, X: torch.Tensor) -> torch.Tensor:
        """Complex STFT -> compressed magnitude A = |X|**power."""
        return (X.abs() + self.cfg.eps) ** self.cfg.power

    def decompress(self, A: torch.Tensor) -> torch.Tensor:
        return A.clamp_min(0.0) ** (1.0 / self.cfg.power)

    # ---------------- stage 2: modulation STFT ----------------
    def mod_forward(self, A: torch.Tensor) -> torch.Tensor:
        """A: (B, F, T) real -> Z: (B, F, M, K) complex."""
        c = self.cfg
        B, F, T = A.shape
        Z = torch.stft(A.reshape(B * F, T), c.mod_win, c.mod_hop, window=self.mod_window,
                       center=True, return_complex=True, pad_mode="reflect")
        return Z.reshape(B, F, Z.shape[-2], Z.shape[-1])

    def mod_inverse(self, Z: torch.Tensor, n_frames: int) -> torch.Tensor:
        """Z: (B, F, M, K) complex -> A: (B, F, T) real."""
        c = self.cfg
        B, F, M, K = Z.shape
        A = torch.istft(Z.reshape(B * F, M, K), c.mod_win, c.mod_hop, window=self.mod_window,
                        center=True, length=n_frames)
        return A.reshape(B, F, n_frames)

    # ---------------- full chain ----------------
    def analyze(self, x: torch.Tensor):
        """waveform -> (X, A, Z)."""
        X = self.stft(x)
        A = self.compress(X)
        Z = self.mod_forward(A)
        return X, A, Z

    def synthesize_from_A(self, A: torch.Tensor, phase_src: torch.Tensor, length: int) -> torch.Tensor:
        """Compressed magnitude + phase taken from complex STFT `phase_src` -> waveform."""
        mag = self.decompress(A)
        phase = phase_src / (phase_src.abs() + 1e-12)
        return self.istft(mag * phase, length)

    def synthesize_from_Z(self, Z: torch.Tensor, phase_src: torch.Tensor, length: int) -> torch.Tensor:
        A = self.mod_inverse(Z, phase_src.shape[-1]).clamp_min(0.0)
        return self.synthesize_from_A(A, phase_src, length)
