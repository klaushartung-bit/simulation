"""Alternative representations: log-frequency (ERB) axis, log amplitude, log-spaced modulation axis.

A representation is chosen by three factors:

  freq  'lin'  257 STFT bins (31.25 Hz spacing)
        'erb'  ERB-spaced bands: hat (triangular) weights centred on STFT bins whose ERB-rates
               are uniformly spaced (Glasberg & Moore ERB-rate scale, 64 nominal bands; bands that
               would fall on the same bin at low frequencies are merged). The hats form a partition
               of unity, so band gains interpolate back to bins exactly.
  amp   'pow'  R = E ** 0.15  (E = band power, i.e. magnitude ** 0.3, as in the main experiment)
        'log'  R = log(E + eps)
  mod   'none' the network works on R[b, t] directly (one token per 8 ms frame)
        'lin'  modulation STFT of R along time: 256 ms Hann window, 64 ms hop, 17 linear bins 0-62.5 Hz
        'log'  octave-spaced modulation filterbank on R along time: lowpass + bands centred at
               0.5, 1, 2, 4, 8, 16, 32 Hz (raised cosine on a log2 axis, partition of unity, zero
               phase, analytic band signals). One token per 64 ms; features are band envelopes.

Every representation reconstructs the STFT magnitude on the full 257-bin grid and re-uses the noisy
phase, so all variants are trained with the same loss and evaluated identically. With an identity
mask every representation reconstructs the input exactly (tested in tests/test_reps.py).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .transforms import ModulationTransform

EPS = 1e-10
TOKEN_HOP = 8                       # frames per token for modulation representations (64 ms)
MOD_CENTERS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


# ----------------------------------------------------------------------------- ERB axis
def erb_rate(f):
    return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=float))


def erb_hat_weights(n_bins: int = 257, sr: int = 16000, n_bands: int = 64):
    f = np.arange(n_bins) * sr / (2 * (n_bins - 1))
    e = erb_rate(f)
    targets = np.linspace(0.0, e[-1], n_bands)
    centers = np.unique([int(np.argmin(np.abs(e - t))) for t in targets])
    W = np.zeros((len(centers), n_bins))
    for i, c in enumerate(centers):
        lo = centers[i - 1] if i > 0 else c
        hi = centers[i + 1] if i < len(centers) - 1 else c
        for k in range(lo, hi + 1):
            if k < c:
                W[i, k] = (k - lo) / (c - lo)
            elif k == c:
                W[i, k] = 1.0
            else:
                W[i, k] = (hi - k) / (hi - c)
    assert centers[0] == 0 and centers[-1] == n_bins - 1, "ERB bands must span bin 0 .. Nyquist"
    assert np.allclose(W.sum(0), 1.0), "hat weights must be a partition of unity"
    return W, centers, f[centers]


# ----------------------------------------------------------------------------- octave modulation filterbank
def octave_weights(n: int, frame_rate: float, centers=MOD_CENTERS) -> np.ndarray:
    """(K+1, n) one-sided analytic weights for an n-point FFT; rows sum to the analytic operator."""
    f = np.fft.fftfreq(n, 1.0 / frame_rate)
    af = np.abs(f)
    lf = np.log2(np.maximum(af, 1e-12))
    H = []
    for c in centers:
        x = lf - math.log2(c)
        h = np.where(np.abs(x) < 1, np.cos(np.pi / 2 * x) ** 2, 0.0)
        H.append(h)
    H = np.array(H)
    H[-1][af >= centers[-1]] = 1.0                     # top band extends to Nyquist
    low = 1.0 - H.sum(0)                               # lowpass takes the rest (DC .. c0)
    low[af >= centers[0]] = 0.0
    H = np.vstack([low, H])
    assert np.allclose(H.sum(0), 1.0)
    side = np.where(f > 0, 2.0, np.where(f == 0, 1.0, 0.0))
    if n % 2 == 0:
        side[n // 2] = 1.0                             # Nyquist bin counted once
    return H * side[None, :]


def mod_band_centers_hz():
    return [0.0] + list(MOD_CENTERS)


# ----------------------------------------------------------------------------- representation
class Rep:
    def __init__(self, freq: str, amp: str, mod: str, mt: ModulationTransform | None = None, n_erb: int = 64):
        assert freq in ("lin", "erb") and amp in ("pow", "log") and mod in ("none", "lin", "log")
        self.freq, self.amp, self.mod = freq, amp, mod
        self.mt = mt or ModulationTransform()
        F = self.mt.cfg.n_freq
        if freq == "erb":
            W, _, self.band_hz = erb_hat_weights(F, self.mt.cfg.sr, n_erb)
            self.W = torch.tensor(W, dtype=torch.float32)                      # (Nb, F), columns sum to 1
            self.Wn = self.W / self.W.sum(1, keepdim=True)                     # rows normalised: band mean
        else:
            self.W = None
            self.band_hz = self.mt.cfg.acoustic_freqs_hz().numpy()
        self.Nb = len(self.band_hz)
        self.K = {"none": 1, "lin": self.mt.cfg.n_mod, "log": len(MOD_CENTERS) + 1}[mod]
        self._fb_cache = {}

    @property
    def name(self):
        return f"{self.freq}-{self.amp}-{self.mod}"

    def dims(self):
        d = self.Nb * self.K
        return d, d

    # ---- analysis
    def band_power(self, X):
        P = X.real ** 2 + X.imag ** 2
        E = torch.einsum("bf,nft->nbt", self.Wn, P) if self.W is not None else P
        return P, E

    def amp_fwd(self, E):
        return (E + EPS) ** 0.15 if self.amp == "pow" else torch.log(E + EPS)

    def amp_inv(self, R):
        return R.clamp_min(0.0) ** (1 / 0.15) if self.amp == "pow" else torch.exp(R.clamp(max=30.0))

    def _fb(self, n):
        if n not in self._fb_cache:
            self._fb_cache[n] = torch.tensor(octave_weights(n, self.mt.cfg.frame_rate), dtype=torch.complex64)
        return self._fb_cache[n]

    def logmod_fwd(self, R):
        """R (B, Nb, T) -> analytic band signals M (B, Nb, K, T)."""
        T = R.shape[-1]
        p = T // 2
        Rp = Fn.pad(R, (p, p), mode="reflect")
        n = Rp.shape[-1]
        S = torch.fft.fft(Rp, dim=-1)                                       # (B, Nb, n)
        M = torch.fft.ifft(S.unsqueeze(2) * self._fb(n)[None, None], dim=-1)  # (B, Nb, K, n)
        return M[..., p:p + T]

    def analyze(self, X):
        P, E = self.band_power(X)
        R = self.amp_fwd(E)
        st = dict(X=X, P=P, E=E, R=R, T=X.shape[-1])
        if self.mod == "lin":
            st["Z"] = self.mt.mod_forward(R)
        elif self.mod == "log":
            st["M"] = self.logmod_fwd(R)
        return st

    def features(self, st):
        B = st["X"].shape[0]
        if self.mod == "none":
            return 0.5 * torch.log(st["E"] + EPS).transpose(1, 2)                         # (B, T, Nb)
        if self.mod == "lin":
            Z = st["Z"]                                                                   # (B, Nb, M, K)
            return torch.log(Z.abs() + 1e-5).permute(0, 3, 1, 2).reshape(B, Z.shape[-1], -1)
        env = st["M"].abs()                                                               # (B, Nb, K, T)
        Bn, Nb, K, T = env.shape
        pooled = Fn.avg_pool1d(env.reshape(Bn, Nb * K, T), TOKEN_HOP, TOKEN_HOP, ceil_mode=True)
        return torch.log(pooled + 1e-5).transpose(1, 2)                                   # (B, Ktok, Nb*K)

    # ---- synthesis
    def synth_from_R(self, st, R_hat):
        E_hat = self.amp_inv(R_hat)
        if self.W is not None:
            G = (E_hat / (st["E"] + EPS)).clamp(0.0, 1e4)                                 # band power gain
            Gf = torch.einsum("bf,nbt->nft", self.W, G)                                   # interpolate to bins
            return torch.sqrt(Gf * st["P"] + 1e-20)
        return torch.sqrt(E_hat + 1e-20)

    def apply(self, st, out):
        """Network output -> reconstructed STFT magnitude (B, F, T)."""
        B, T = st["X"].shape[0], st["T"]
        if self.mod == "none":
            o = out.transpose(1, 2)                                                       # (B, Nb, T)
            if self.amp == "pow":
                R_hat = 2.0 * torch.sigmoid(o) * st["R"]
            else:  # additive offset in log energy: -60 dB .. +20 dB, identity at o = 0
                th = torch.tanh(o)
                R_hat = st["R"] + torch.where(th >= 0, 4.6 * th, 13.8 * th)
        elif self.mod == "lin":
            Z = st["Z"]
            mask = (2.0 * torch.sigmoid(out)).reshape(B, Z.shape[-1], self.Nb, self.K).permute(0, 2, 3, 1)
            R_hat = self.mt.mod_inverse(mask * Z, T)
        else:
            M = st["M"]
            Kt = out.shape[1]
            g = (2.0 * torch.sigmoid(out)).transpose(1, 2)                                # (B, Nb*K, Kt)
            g = Fn.interpolate(g, size=T, mode="linear", align_corners=False)
            g = g.reshape(B, self.Nb, self.K, T)
            R_hat = (g * M).real.sum(2)
        return self.synth_from_R(st, R_hat)

    def identity_out(self, st):
        """Network output that leaves the input unchanged (for testing)."""
        feats = self.features(st)
        return torch.zeros_like(feats)

    def oracle(self, st_x, st_s):
        """Ideal magnitude in this representation + noisy phase in this representation."""
        if self.mod == "none":
            R_hat = st_s["R"]
        elif self.mod == "lin":
            Zx = st_x["Z"]
            R_hat = self.mt.mod_inverse(st_s["Z"].abs() * Zx / (Zx.abs() + 1e-12), st_x["T"])
        else:
            Mx = st_x["M"]
            R_hat = (st_s["M"].abs() * Mx / (Mx.abs() + 1e-12)).real.sum(2)
        return self.synth_from_R(st_x, R_hat)


class RepMaskNet(nn.Module):
    def __init__(self, rep: Rep, **kw):
        super().__init__()
        from .models import MaskTransformer
        self.rep = rep
        self.domain = rep.name
        d_in, d_out = rep.dims()
        kw = {k: v for k, v in kw.items() if k != "mask_max"}
        self.net = MaskTransformer(d_in, d_out, raw_output=True, **kw)

    def forward(self, X):
        st = self.rep.analyze(X)
        out = self.net(self.rep.features(st))
        mag = self.rep.apply(st, out)
        return (mag + 1e-8) ** 0.3, out
