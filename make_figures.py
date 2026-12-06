"""Figures for the report.

python make_figures.py modspec               # modulation spectra of speech and the 9 noises
python make_figures.py results  results/metrics.csv
python make_figures.py training runs/mod runs/tf runs/mod_long
python make_figures.py example  runs/tf/best.pt runs/mod/best.pt
python make_figures.py wer      results/wer/wer_base.en.csv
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


# ------------------------------------------------------------------------------ WER
def fig_wer(*paths):
    from wer_eval import _corpus, _paired
    rows = []
    for path in paths:
        rows += list(csv.DictReader(open(path)))
    for r in rows:
        r["snr"] = float(r["snr"])
        for k in ("n_ref", "sub", "dele", "ins"):
            r[k] = int(r[k])
    snrs = sorted({r["snr"] for r in rows})
    models = [c for c in ["tf", "mod", "mod_long"] if any(r["condition"] == c for r in rows)]
    noises = [n for n in NOISE_LABEL if any(r["noise"] == n for r in rows)]
    n_mix = sum(1 for r in rows if r["condition"] == "noisy")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1, 1.25]})
    # (1) corpus WER vs input SNR
    clean = _corpus([r for r in rows if r["condition"] == "clean"])
    a1.axhline(clean, color="#9c9c9c", lw=1.2, ls="--", label=f"Clean speech ({clean:.1f} %)")
    oracles = [c for c in ["oracle_mag", "oracle_mod"] if any(r["condition"] == c for r in rows)]
    for c in ["noisy"] + oracles + models:
        y = [_corpus([r for r in rows if r["condition"] == c and r["snr"] == s]) for s in snrs]
        ref = c in REF
        col = TEXT2 if c == "oracle_mod" else REF.get(c, SERIES.get(c))
        a1.plot(snrs, y, color=col, marker=MARK[c], ms=5 if ref else 6,
                lw=1.2 if ref else 2, ls=":" if c in oracles else "-", label=LABEL[c],
                markeredgecolor="white", markeredgewidth=1.2)
    a1.set_xticks(snrs)
    a1.set_xlabel("Input SNR (dB)")
    a1.set_ylabel("Word error rate (%)")
    a1.set_ylim(bottom=0)
    a1.set_title(f"Whisper base.en corpus word error rate, {len(noises)} noise types pooled")

    # (2) WER change vs noisy input per noise type, all SNRs pooled, with 95 % bootstrap CI
    off = np.linspace(-0.22, 0.22, len(models)) if len(models) > 1 else [0.0]
    for j, c in enumerate(models):
        for i, n in enumerate(noises):
            v = [r for r in rows if r["noise"] == n]
            d, lo, hi = _paired(v, c, "noisy", n_boot=2000)
            a2.plot([lo, hi], [i + off[j]] * 2, color=SERIES[c], lw=1.5, alpha=0.6, solid_capstyle="butt")
            a2.plot(d, i + off[j], marker=MARK[c], color=SERIES[c], ms=6, markeredgecolor="white",
                    markeredgewidth=1.0, ls="none", label=LABEL[c] if i == 0 else None)
    a2.axvline(0, color=TEXT2, lw=0.8)
    a2.set_yticks(range(len(noises)), [NOISE_LABEL[n] for n in noises])
    a2.set_ylim(len(noises) - 0.5, -0.5)
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("WER change vs. noisy input (percentage points; < 0 = fewer errors)")
    a2.set_title("Change in WER from enhancement per noise type (SNRs -5 to +10 dB pooled), 95 % CI")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=8)
    fig.suptitle(f"Every trained model raised Whisper's word error rate above the noisy input, although ideal masks "
                 f"with the same noisy-phase resynthesis bring it down to clean-speech level\n{n_mix} full-length "
                 f"mixtures per condition, 4 unseen test speakers, whole-utterance enhancement "
                 f"(values: results/wer/summary.md)", color=TEXT, fontsize=10.5)
    _save(fig, "wer.png")


REP_ORDER = ["lin-pow-lin", "erb-pow-lin", "erb-pow-log", "erb-log-none", "lin-log-lin", "erb-log-lin",
             "erb-log-log"]
AMP_COL = {"pow": "#257de0", "log": "#f47230"}
MOD_MARK = {"none": "o", "lin": "s", "log": "D"}


def _rep_label(rep):
    f, a, m = rep.split("-")
    mod = {"none": "no modulation axis", "lin": "linear modulation", "log": "octave modulation"}[m]
    return f"{'Linear' if f == 'lin' else 'ERB'} freq · {'power-law' if a == 'pow' else 'log'} amp · {mod}"


def fig_reps(main_csv, reps_csv, *wer_csvs):
    """Paired difference of every representation to the TF baseline (lin-pow-none), 1500 mixtures;
    with WER csvs (whole-utterance run + reps run), a fourth panel with the WER difference."""
    from stats import load, compare
    data, meta = load([main_csv, reps_csv])
    for k in data:                                  # main-experiment names -> representation names
        if "mod" in data[k]:
            data[k]["lin-pow-lin"] = data[k]["mod"]
    reps = [r for r in REP_ORDER if any(r in v for v in data.values())]
    res = {r: compare(data, meta, r, "tf") for r in reps}
    wer = None
    if wer_csvs:
        from wer_eval import _paired
        wer = []
        for path in wer_csvs:
            wer += list(csv.DictReader(open(path)))
        for r in wer:
            for k in ("n_ref", "sub", "dele", "ins"):
                r[k] = int(r[k])
            if r["condition"] == "mod":
                wer.append({**r, "condition": "lin-pow-lin"})
    n_ax = 4 if wer else 3
    fig, axes = plt.subplots(1, n_ax, figsize=(4.3 * n_ax + 0.4, 4.0), sharey=True, constrained_layout=True)
    titles = {"si_sdr": "SI-SDR (dB)", "pesq": "PESQ-WB", "estoi": "ESTOI"}
    if wer:
        ax = axes[3]
        for i, r in enumerate(reps):
            d, lo, hi = _paired(wer, r, "tf", n_boot=2000)
            _, a, mo = r.split("-")
            ax.plot([lo, hi], [i, i], color=AMP_COL[a], lw=1.5, alpha=0.6, solid_capstyle="butt")
            ax.plot(d, i, marker=MOD_MARK[mo], color=AMP_COL[a], ms=7, ls="none",
                    markeredgecolor="white", markeredgewidth=1.0)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.invert_xaxis()                                  # right = better, as in the other panels
        ax.set_title("Whisper WER (points): difference to TF\n(axis reversed: right = fewer errors)")
        ax.grid(axis="y", visible=False)
    for ax, m in zip(axes, METRICS_FIG):
        for i, r in enumerate(reps):
            mean, lo, hi, _, _ = res[r][m]
            _, a, mo = r.split("-")
            ax.plot([lo, hi], [i, i], color=AMP_COL[a], lw=1.5, alpha=0.6, solid_capstyle="butt")
            ax.plot(mean, i, marker=MOD_MARK[mo], color=AMP_COL[a], ms=7, ls="none",
                    markeredgecolor="white", markeredgewidth=1.0)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_title(f"{titles[m]}: difference to TF baseline")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(reps)), [_rep_label(r) + (" (= Mod)" if r == "lin-pow-lin" else "")
                                          for r in reps])
    axes[0].set_ylim(len(reps) - 0.5, -0.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=AMP_COL["pow"], lw=2, label="Power-law amplitude (|X|^0.3)"),
         Line2D([], [], color=AMP_COL["log"], lw=2, label="Log amplitude"),
         *[Line2D([], [], marker=MOD_MARK[k], color=TEXT2, ls="none", ms=6, label=v)
           for k, v in [("none", "Tokens = 8 ms frames"), ("lin", "Tokens = linear modulation frames (64 ms)"),
                        ("log", "Tokens = octave modulation frames (64 ms)")]]]
    fig.legend(handles=h, loc="outside lower center", ncol=5, fontsize=8)
    fig.suptitle("Log amplitude costs about 2.5 dB SI-SDR once a modulation axis is added; ERB bands with octave "
                 "modulation are best on all metrics" + (", including WER" if wer else "") +
                 "\n(mean and 95 % utterance-cluster CI, 1500 test mixtures" + (" and 800 WER mixtures" if wer else "") +
                 "; TF baseline = linear freq, power-law amp, no modulation axis)", color=TEXT, fontsize=10)
    _save(fig, "representations.png")


METRICS_FIG = ["si_sdr", "pesq", "estoi"]


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"modspec": fig_modspec, "results": fig_results, "training": fig_training, "example": fig_example,
     "wer": fig_wer, "reps": fig_reps}[cmd](*sys.argv[2:])
