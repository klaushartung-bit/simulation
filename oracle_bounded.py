"""Is "ideal magnitude + noisy phase" a valid ceiling for the log-amplitude modulation representations?

For each modulation representation, reconstruct with the ideal mask |Z_s| / |Z_x| on the noisy coefficients,
(a) unbounded, as in oracles.py, and (b) clipped to [0, 2], the range the trained networks can output.
100 mixtures (10 noises x 5 SNRs x 2), 6 s segments, same item generator and seed as oracles.py.

python oracle_bounded.py > results/reps/oracle_bounded.txt
"""
import numpy as np
import torch

from evaluate import metrics
from modenh import data as D
from modenh.common import setup_split
from modenh.reps import Rep
from modenh.transforms import ModulationTransform

torch.set_num_threads(2)
mt = ModulationTransform()
speech, noise = setup_split("test")
items = D.fixed_set(speech, noise, D.NOISE_TYPES, [-5, 0, 5, 10, 15], 2, int(6 * D.SR), seed=1234)
y = torch.from_numpy(np.stack([i["mix"] for i in items]))
s = torch.from_numpy(np.stack([i["clean"] for i in items]))
X, S = mt.stft(y), mt.stft(s)
ref = s.numpy()


def score(mag):
    est = mt.istft(mag * X / (X.abs() + 1e-12), y.shape[-1]).numpy()
    return np.mean([metrics((est[k], ref[k]))[0] for k in range(len(items))])


print(f"{len(items)} mixtures; noisy {np.mean([metrics((y.numpy()[k], ref[k]))[0] for k in range(len(items))]):.1f} dB")
for name in ["lin-pow-lin", "lin-pow-log", "lin-log-lin", "lin-log-log", "erb-log-lin", "erb-log-log"]:
    rep = Rep(*name.split("-"), mt=mt)
    sx, ss = rep.analyze(X), rep.analyze(S)
    key = "Z" if rep.mod == "lin" else "M"
    Zx, Zs = sx[key], ss[key]
    out = {}
    for tag, cap in [("unbounded", None), ("mask<=2", 2.0)]:
        g = Zs.abs() / (Zx.abs() + 1e-12)
        if cap:
            g = g.clamp(max=cap)
        R_hat = mt.mod_inverse(g * Zx, sx["T"]) if rep.mod == "lin" else (g * Zx).real.sum(2)
        out[tag] = score(rep.synth_from_R(sx, R_hat))
    # how far the reconstructed amplitude representation overshoots the clean one (unbounded mask)
    g = Zs.abs() / (Zx.abs() + 1e-12)
    R_hat = mt.mod_inverse(g * Zx, sx["T"]) if rep.mod == "lin" else (g * Zx).real.sum(2)
    err = (R_hat - ss["R"]).numpy()
    print(f"{name}: SI-SDR unbounded {out['unbounded']:.1f} dB, mask clipped to [0,2] {out['mask<=2']:.1f} dB; "
          f"R_hat - R_clean 99th percentile {np.percentile(err, 99):.2f}, max {err.max():.1f}")
