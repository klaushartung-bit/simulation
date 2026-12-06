"""Figures for the report.

python make_figures.py modspec               # modulation spectra of speech and the 9 noises
python make_figures.py results  results/metrics.csv
python make_figures.py training runs/mod runs/tf runs/mod_long
python make_figures.py example  runs/tf/best.pt runs/mod/best.pt
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

# ---- palette (validated: scripts/validate_palette.js, light mode) -------------------------
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"tf": "#257de0", "mod": "#f47230", "mod_long": "#00b894"}
REF = {"noisy": "#191919", "oracle_mag": "#9c9c9c", "oracle_mod": "#9c9c9c"}
MARK = {"noisy": "o", "oracle_mag": "^", "oracle_mod": "v", "tf": "o", "mod": "s", "mod_long": "D"}
LABEL = {"noisy": "Noisy input", "oracle_mag": "Oracle: clean STFT magnitude + noisy phase",
         "oracle_mod": "Oracle: ideal modulation mask", "tf": "Transformer, TF domain",
         "mod": "Transformer, modulation domain", "mod_long": "Transformer, modulation domain (4x steps)"}
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
NOISE_LABEL = {"babble": "Babble (8 talkers)", "PCAFETER": "Cafeteria", "STRAFFIC": "Street traffic",
               "TMETRO": "Metro", "DKITCHEN": "Kitchen", "DWASHING": "Washing machine", "OOFFICE": "Office",
               "TBUS": "Bus", "PSTATION": "Train station", "SPSQUARE": "Town square"}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 9.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})
OUT = "results/figures"


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


# ------------------------------------------------------------------------------ modspec
def fig_modspec(n_seg: int = 24):
    from modenh import data as D
    from modenh.common import setup_split
    from modenh.transforms import ModulationTransform
    torch.set_num_threads(1)
    mt = ModulationTransform()
    speech, noise = setup_split("test")
    rng = np.random.default_rng(5)
    n = 4 * D.SR
    sources = {"Clean speech": lambda: D.crop_speech(speech[rng.integers(len(speech))].audio, n, rng)}
    for nt in D.NOISE_TYPES:
        sources[NOISE_LABEL[nt]] = (lambda nt=nt: noise.sample(nt, n, rng))
    # Long-window view (whole 4 s segment, 0.25 Hz resolution) of the same compressed-magnitude
    # trajectories the model works on. The model's own representation uses a 256 ms modulation
    # window (3.9 Hz bins), whose Hann main lobe leaks the 0 Hz (mean level) bin into the 3.9 Hz
    # bin; this figure avoids that leakage by removing each band's mean and using a 4 s window.
    facs = mt.cfg.acoustic_freqs_hz().numpy() / 1000
    T = None
    fig, axes = plt.subplots(2, 6, figsize=(15.5, 5.4), sharex=True, sharey=True, constrained_layout=True)
    for ax in axes.flat[len(sources):]:
        ax.set_visible(False)
    for ax, (name, gen) in zip(axes.flat, sources.items()):
        x = torch.from_numpy(np.stack([gen() for _ in range(n_seg)]).astype(np.float32))
        A = mt.compress(mt.stft(x)).numpy()                      # (B, F, T)
        T = A.shape[-1]
        w = np.hanning(T)
        mean = A.mean(-1, keepdims=True)
        spec = np.abs(np.fft.rfft((A - mean) * w, axis=-1)) / (w.sum() * mean / 2)  # modulation index
        depth = 20 * np.log10(spec.mean(0) + 1e-9)                # (F, n_fm)
        fm = np.fft.rfftfreq(T, 1 / mt.cfg.frame_rate)
        sel = (fm >= 0.5) & (fm <= 32)
        im = ax.pcolormesh(fm[sel], facs, depth[:, sel], cmap=SEQ, vmin=-45, vmax=-15, shading="nearest")
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
        ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32"])
        ax.set_title(name)
        ax.grid(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Acoustic frequency (kHz)")
    for ax in axes[-1]:
        ax.set_xlabel("Modulation frequency (Hz)")
    axes[0, -1].set_xlabel("Modulation frequency (Hz)")
    axes[0, -1].xaxis.set_tick_params(labelbottom=True)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("Modulation index (dB)", color=TEXT2)
    cb.outline.set_visible(False)
    fig.suptitle("Modulation spectra of clean speech and the 10 noise types (babble + 9 DEMAND recordings): "
                 "speech carries most modulation energy below ~8 Hz", color=TEXT, fontsize=10.5)
    _save(fig, "modulation_spectra.png")


# ------------------------------------------------------------------------------ results
def load_metrics(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("snr", "si_sdr", "pesq", "estoi"):
            r[k] = float(r[k])
    return rows


def summarize(rows):
    """mean metric per (condition, noise, snr)."""
    acc = defaultdict(list)
    for r in rows:
        acc[(r["condition"], r["noise"], r["snr"])].append(r)
    return {k: {m: float(np.nanmean([r[m] for r in v])) for m in ("si_sdr", "pesq", "estoi")}
            for k, v in acc.items()}


def fig_results(path):
    rows = load_metrics(path)
    S = summarize(rows)
    conds = [c for c in ["noisy", "oracle_mag", "oracle_mod", "tf", "mod", "mod_long"]
             if any(k[0] == c for k in S)]
    noises = [n for n in NOISE_LABEL if any(k[1] == n for k in S)]
    snrs = sorted({k[2] for k in S})

    # (1) averaged over noise types: three metrics vs input SNR
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), constrained_layout=True)
    for ax, (m, lab) in zip(axes, [("si_sdr", "SI-SDR (dB)"), ("pesq", "PESQ (wide-band)"), ("estoi", "ESTOI")]):
        for c in conds:
            y = [np.mean([S[(c, n, s)][m] for n in noises]) for s in snrs]
            ref = c in REF
            ax.plot(snrs, y, color=REF.get(c, SERIES.get(c)), marker=MARK[c], ms=5 if ref else 6,
                    lw=1.2 if ref else 2, label=LABEL[c], alpha=0.9,
                    markeredgecolor="white", markeredgewidth=1.2)
        ax.set_xlabel("Input SNR (dB)")
        ax.set_title(lab)
        ax.set_xticks(snrs)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=8)
    fig.suptitle("Mean over 10 noise types, 4 unseen test speakers, 30 mixtures per noise type x SNR cell "
                 "(values: results/tables.md)", color=TEXT, fontsize=10.5)
    _save(fig, "metrics_vs_snr.png")

    # (2) per noise type: SI-SDR improvement over noisy, small multiples
    models = [c for c in ["tf", "mod", "mod_long"] if c in conds]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.8), sharex=True, sharey=True, constrained_layout=True)
    for ax, n in zip(axes.flat, noises):
        for c in models + ["oracle_mod"]:
            y = [S[(c, n, s)]["si_sdr"] - S[("noisy", n, s)]["si_sdr"] for s in snrs]
            ref = c in REF
            ax.plot(snrs, y, color=REF.get(c, SERIES.get(c)), marker=MARK[c], ms=5, lw=1.2 if ref else 2,
                    label=LABEL[c], markeredgecolor="white", markeredgewidth=1.0)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_title(NOISE_LABEL[n])
        ax.set_xticks(snrs)
    for ax in axes[-1]:
        ax.set_xlabel("Input SNR (dB)")
    for ax in axes[:, 0]:
        ax.set_ylabel("SI-SDR improvement (dB)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle("SI-SDR improvement over the noisy input, per noise type (below 0 = output worse than input)",
                 color=TEXT, fontsize=10.5)
    _save(fig, "si_sdr_improvement_per_noise.png")

    # (3) markdown tables
    lines = ["| Condition | " + " | ".join(f"{s:+g} dB" for s in snrs) + " | Mean |", "|---" * (len(snrs) + 2) + "|"]
    tables = {}
    for m in ("si_sdr", "pesq", "estoi"):
        t = list(lines)
        for c in conds:
            v = [np.mean([S[(c, n, s)][m] for n in noises]) for s in snrs]
            fmt = "{:.2f}" if m != "si_sdr" else "{:.1f}"
            t.append(f"| {LABEL[c]} | " + " | ".join(fmt.format(x) for x in v) + f" | {fmt.format(np.mean(v))} |")
        tables[m] = "\n".join(t)
    t = ["| Noise type | " + " | ".join(LABEL[c] for c in conds if c != "noisy") + " |",
         "|---" * len(conds) + "|"]
    for n in noises:
        cells = []
        for c in conds:
            if c == "noisy":
                continue
            d = np.mean([S[(c, n, s)]["si_sdr"] - S[("noisy", n, s)]["si_sdr"] for s in snrs])
            cells.append(f"{d:+.1f}")
        t.append(f"| {NOISE_LABEL[n]} | " + " | ".join(cells) + " |")
    tables["delta_per_noise"] = "\n".join(t)
    with open("results/tables.md", "w") as f:
        for k, v in tables.items():
            f.write(f"### {k}\n\n{v}\n\n")
    print("wrote results/tables.md")


# ------------------------------------------------------------------------------ training
def fig_training(*run_dirs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for d in run_dirs:
        name = os.path.basename(d.rstrip("/"))
        log = json.load(open(os.path.join(d, "log.json")))
        v = log["val"]
        col = SERIES.get(name, TEXT2)
        for ax, xkey in zip(axes, ["step", "t"]):
            x = [e[xkey] / (60 if xkey == "t" else 1) for e in v]
            y = [e["si_sdr"] for e in v]
            ax.plot(x, y, color=col, marker=MARK.get(name, "o"), ms=5, label=f"{LABEL.get(name, name)} "
                    f"({log['params'] / 1e6:.2f} M params)", markeredgecolor="white", markeredgewidth=1.0,
                    zorder=3 if name == "mod" else 2)
            if not (name == "mod" and any(r.rstrip("/").endswith("mod_long") for r in run_dirs)):
                ax.annotate(f"{y[-1]:.1f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=7.5, color=TEXT2)
    axes[0].set_xlabel("Training step (batch 16 x 4 s)")
    axes[1].set_xlabel("Wall-clock training time on 4 CPU cores (min)")
    for ax in axes:
        ax.set_ylabel("Validation SI-SDR (dB)")
    axes[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle("Validation SI-SDR during training (108 mixtures, 2 held-out speakers)", color=TEXT, fontsize=10.5)
    _save(fig, "training_curves.png")


# ------------------------------------------------------------------------------ example
def fig_example(tf_ckpt, mod_ckpt, noise_type="babble", snr=0.0):
    snr = float(snr)
    from evaluate import load_run
    from modenh import data as D
    from modenh.common import setup_split
    from modenh.transforms import ModulationTransform
    torch.set_num_threads(2)
    mt = ModulationTransform()
    speech, noise = setup_split("test")
    it = D.fixed_set(speech, noise, [noise_type], [snr], 1, 4 * D.SR, seed=77)[0]
    y = torch.from_numpy(it["mix"])[None]
    s = torch.from_numpy(it["clean"])[None]
    with torch.no_grad():
        X = mt.stft(y)
        outs = {"Clean": s, f"Noisy ({NOISE_LABEL[noise_type]}, {snr:+g} dB)": y}
        for lab, ck in [("Transformer, TF domain", tf_ckpt), ("Transformer, modulation domain", mod_ckpt)]:
            A_hat, _ = load_run(ck, mt)(X)
            outs[lab] = mt.synthesize_from_A(A_hat, X, y.shape[-1])
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3), sharey=True, constrained_layout=True)
    from modenh.common import si_sdr
    for ax, (lab, w) in zip(axes, outs.items()):
        P = 20 * np.log10(mt.stft(w).abs()[0].numpy() + 1e-6)
        t = np.arange(P.shape[1]) * mt.cfg.hop / D.SR
        f = mt.cfg.acoustic_freqs_hz().numpy() / 1000
        ref = 20 * np.log10(mt.stft(s).abs().max().item())
        ax.pcolormesh(t, f, P - ref, cmap=SEQ, vmin=-70, vmax=0, shading="nearest")
        sub = "" if lab == "Clean" else f"\nSI-SDR {si_sdr(w[0].numpy(), s[0].numpy()):.1f} dB"
        ax.set_title(lab + sub)
        ax.set_xlabel("Time (s)")
        ax.grid(False)
    axes[0].set_ylabel("Frequency (kHz)")
    _save(fig, f"example_{noise_type}_{snr:+g}dB.png")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"modspec": fig_modspec, "results": fig_results, "training": fig_training, "example": fig_example}[cmd](*sys.argv[2:])
