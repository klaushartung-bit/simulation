"""Checks for modenh/reps.py: exact reconstruction with an identity mask, oracle sanity, gradients.

python tests/test_reps.py
"""
import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modenh.reps import Rep, RepMaskNet, erb_hat_weights, octave_weights  # noqa: E402
from modenh.transforms import ModulationTransform  # noqa: E402

torch.manual_seed(0)
mt = ModulationTransform()
n = 2 * 16000
t = torch.arange(n) / 16000
x = (0.3 * torch.sin(2 * np.pi * 300 * t) * (1 + 0.8 * torch.sin(2 * np.pi * 3 * t)) + 0.05 * torch.randn(n))[None]
s = (0.3 * torch.sin(2 * np.pi * 300 * t) * (1 + 0.8 * torch.sin(2 * np.pi * 3 * t)))[None]
X, S = mt.stft(x), mt.stft(s)

W, centers, hz = erb_hat_weights()
print(f"ERB bands: {len(centers)} (from 64 nominal), centres {hz[0]:.0f} .. {hz[-1]:.0f} Hz")
assert np.allclose(W.sum(0), 1)
ow = octave_weights(1000, 125.0)
print(f"octave modulation filterbank: {ow.shape[0]} bands; analytic weights sum check "
      f"{np.abs(ow.sum(0) - np.where(np.fft.fftfreq(1000) > 0, 2, np.where(np.fft.fftfreq(1000) == 0, 1, 0)) - (np.arange(1000) == 500)).max():.1e}")

worst = 0.0
for freq, amp, mod in itertools.product(["lin", "erb"], ["pow", "log"], ["none", "lin", "log"]):
    rep = Rep(freq, amp, mod, mt)
    st = rep.analyze(X)
    mag = rep.apply(st, rep.identity_out(st))
    err = ((mag - X.abs()).norm() / X.abs().norm()).item()
    worst = max(worst, err)
    feats = rep.features(st)
    print(f"{rep.name:14s} features {tuple(feats.shape)}  identity rel. error {err:.1e}")
    assert err < 1e-3, rep.name
print(f"worst identity error {worst:.1e}")

# oracle for lin-pow-none must equal the clean magnitude
rep = Rep("lin", "pow", "none", mt)
o = rep.oracle(rep.analyze(X), rep.analyze(S))
assert ((o - S.abs()).norm() / S.abs().norm()).item() < 1e-3

# gradient flows through every trainable variant that will be trained
for name in ["erb-log-none", "erb-log-lin", "erb-log-log", "lin-log-lin", "erb-pow-lin", "erb-pow-log"]:
    rep = Rep(*name.split("-"), mt=mt)
    m = RepMaskNet(rep, d_model=32, n_layers=1, n_heads=2, d_ff=64)
    A_hat, _ = m(X)
    loss = ((A_hat - mt.compress(S)) ** 2).mean()
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
    assert np.isfinite(loss.item()) and g > 0, name
    print(f"{name:14s} trainable: loss {loss.item():.4f}, grad norm sum {g:.2e}")
print("ALL TESTS PASSED")
