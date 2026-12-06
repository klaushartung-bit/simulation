"""Word error rate of a Whisper recogniser on clean, noisy and enhanced speech.

Test set : full-length utterances (no cropping) of the 4 unseen test speakers, mixed with the
           realistic noise types at the given SNRs (test-split noise segments).
Enhance  : --whole: each model processes the full utterance in one pass (as in evaluate.py).
           Default: 4 s chunks (the training length) with 50 % overlap, cross-faded with a periodic
           Hann window, which sums to one at 50 % overlap. On 60 mixtures at 0 dB the whole-utterance
           pass gave ~0.55 dB higher SI-SDR than chunking for both the TF and the modulation model.
ASR      : OpenAI Whisper (default base.en), greedy decoding, no prompt, no timestamps, identical
           for all conditions; audio <= 30 s so each utterance is one decoding window.
Reference: LibriSpeech transcripts recovered from the word alignments of Lugosch et al.
           (Zenodo doi:10.5281/zenodo.2619474). Hypothesis and reference are normalised with
           Whisper's EnglishTextNormalizer before scoring.

python wer_eval.py --runs tf=runs/tf/best.pt mod=runs/mod/best.pt --out results/wer [--whole] [--oracles]
"""
from __future__ import annotations

import argparse
import csv
import os
import time
import zipfile
import zlib

import jiwer
import numpy as np
import torch
import whisper
from whisper.normalizers import EnglishTextNormalizer

from evaluate import load_run
from modenh import data as D
from modenh.common import setup_split, si_sdr
from modenh.transforms import ModulationTransform

ALIGN_ZIP = os.path.join(D.ROOT, "raw", "librispeech_alignments.zip")


def load_transcripts(utt_ids: set[str]) -> dict[str, str]:
    """Utterance id -> transcript, read from the 'words' tier of each utterance's TextGrid.

    The archive holds one Montreal-Forced-Aligner TextGrid per LibriSpeech utterance
    (<subset>/<speaker>/<chapter>/<utt>.TextGrid); empty intervals are silences."""
    out = {}
    with zipfile.ZipFile(ALIGN_ZIP) as z:
        for name in z.namelist():
            utt = os.path.basename(name)[: -len(".TextGrid")]
            if not name.endswith(".TextGrid") or utt not in utt_ids:
                continue
            words, in_words = [], False
            for line in z.read(name).decode().splitlines():
                line = line.strip()
                if line.startswith("name ="):
                    in_words = line == 'name = "words"'
                elif in_words and line.startswith("text ="):
                    w = line[len("text ="):].strip().strip('"')
                    if w:
                        words.append(w)
            out[utt] = " ".join(words)
    return out


def enhance_chunked(model, mt: ModulationTransform, y: torch.Tensor, win: int = 4 * D.SR) -> torch.Tensor:
    hop = win // 2
    n = y.shape[-1]
    total = n + 2 * hop
    extra = (hop - (total - win) % hop) % hop
    yp = torch.nn.functional.pad(y, (hop, hop + extra))
    frames = yp.unfold(0, win, hop)                                    # (n_chunks, win)
    with torch.no_grad():
        X = mt.stft(frames)
        A_hat, _ = model(X)
        out = mt.synthesize_from_A(A_hat, X, win)
    w = torch.hann_window(win, periodic=True)
    acc = torch.zeros(yp.shape[-1])
    for i in range(out.shape[0]):
        acc[i * hop: i * hop + win] += out[i] * w
    return acc[hop: hop + n]


def enhance_whole(model, mt: ModulationTransform, y: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        X = mt.stft(y[None])
        A_hat, _ = model(X)
        return mt.synthesize_from_A(A_hat, X, y.shape[-1])[0]


def oracle_outputs(mt: ModulationTransform, y: torch.Tensor, s: torch.Tensor) -> dict:
    """Ideal-mask references with the noisy phase, as in oracles.py, on the whole utterance."""
    from modenh.reps import Rep
    with torch.no_grad():
        X, S = mt.stft(y[None]), mt.stft(s[None])
        ph = X / (X.abs() + 1e-12)
        rep = Rep("lin", "pow", "lin", mt)
        mod = rep.oracle(rep.analyze(X), rep.analyze(S))
        return {"oracle_mag": mt.istft(S.abs() * ph, y.shape[-1])[0],
                "oracle_mod": mt.istft(mod * ph, y.shape[-1])[0]}


def build_set(speech, noise, noise_types, snrs, per_cell, seed=4321):
    items = []
    for i, nt in enumerate(noise_types):
        for j, snr in enumerate(snrs):
            rng = np.random.default_rng([seed, i, j])
            for k in rng.choice(len(speech), per_cell, replace=False):
                u = speech[k]
                nz = noise.sample(nt, len(u.audio), rng, exclude_speaker=u.speaker)
                y, s = D.mix_at_snr(u.audio, nz, snr)
                y, s = D.normalize_pair(y, s, -25.0)
                items.append(dict(noise=nt, snr=snr, utt=u.name, speaker=u.speaker, mix=y, clean=s))
    return items


class ASR:
    """Whisper decoding with the fallback rule of whisper.transcribe(), applied to a batch.

    Greedy decoding (t = 0) first; an output that is too repetitive (gzip compression ratio > 2.4)
    or too unlikely (mean token log-prob < -1) is decoded again at t = 0.2, 0.4, ... 1.0 until it
    passes, exactly as decode_with_fallback() in whisper/transcribe.py. As in transcribe(), a window
    with no-speech probability > 0.6 and mean log-prob < -1 is returned as empty. Sampling at t > 0
    is seeded from the item keys, so results are reproducible. Timestamps are not predicted and no
    previous text is used as a prompt (every utterance fits one 30 s window).
    """
    TEMPS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    CR_MAX, LOGP_MIN, NOSPEECH = 2.4, -1.0, 0.6

    def __init__(self, name: str):
        self.model = whisper.load_model(name, device="cpu", download_root=os.path.join(D.ROOT, "whisper"))
        self.norm = EnglishTextNormalizer()

    def _decode(self, mel: torch.Tensor, t: float):
        opts = whisper.DecodingOptions(language="en", without_timestamps=True, fp16=False, temperature=t)
        with torch.no_grad():
            return whisper.decode(self.model, mel, opts)

    def __call__(self, audios: list[np.ndarray], keys: list[str], bs: int = 8) -> list[dict]:
        out = []
        for i in range(0, len(audios), bs):
            mel = torch.stack([whisper.log_mel_spectrogram(whisper.pad_or_trim(torch.from_numpy(a.astype(np.float32))),
                                                           self.model.dims.n_mels) for a in audios[i:i + bs]])
            res = [None] * len(mel)
            todo = list(range(len(mel)))
            for t in self.TEMPS:
                if t > 0:
                    torch.manual_seed(zlib.crc32(("|".join(keys[i + j] for j in todo) + f"|{t}").encode()))
                for j, r in zip(todo, self._decode(mel[todo], t)):
                    res[j] = (r, t)
                todo = [j for j in todo if (res[j][0].compression_ratio > self.CR_MAX or res[j][0].avg_logprob < self.LOGP_MIN)
                        and not (res[j][0].no_speech_prob > self.NOSPEECH and res[j][0].avg_logprob < self.LOGP_MIN)]
                if not todo:
                    break
            for r, t in res:
                skip = r.no_speech_prob > self.NOSPEECH and r.avg_logprob < self.LOGP_MIN
                out.append(dict(hyp="" if skip else r.text, temp=t, cr=round(r.compression_ratio, 3),
                                logp=round(r.avg_logprob, 3), skipped=int(skip)))
        return out


def score(ref: str, hyp: str, norm) -> dict:
    """Word-level edit counts after normalisation (an empty hypothesis counts as all deletions)."""
    r, h = norm(ref), norm(hyp)
    o = jiwer.process_words(r, h)
    return dict(n_ref=len(r.split()), sub=o.substitutions, dele=o.deletions, ins=o.insertions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--asr", default="base.en")
    p.add_argument("--snrs", nargs="*", type=float, default=[-5.0, 0.0, 5.0, 10.0])
    p.add_argument("--per_cell", type=int, default=15)
    p.add_argument("--out", default="results/wer")
    p.add_argument("--noises", nargs="*", default=D.NOISE_TYPES)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--skip_refs", action="store_true",
                   help="do not decode clean/noisy (already in another CSV on the same set)")
    p.add_argument("--tag", default="", help="suffix of the output CSV name")
    p.add_argument("--whole", action="store_true",
                   help="enhance each utterance in one pass instead of 4 s chunks with 50 %% overlap")
    p.add_argument("--oracles", action="store_true",
                   help="also decode the ideal-mask references (clean magnitude / ideal modulation mask, noisy phase)")
    p.add_argument("--summarize", nargs="+", help="only print the tables for existing wer_*.csv files")
    a = p.parse_args()
    if a.summarize:
        rows = []
        for path in a.summarize:
            with open(path) as f:
                rows += list(csv.DictReader(f))
        print(summarize(rows))
        return
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    mt = ModulationTransform()
    runs = {kv.split("=")[0]: load_run(kv.split("=")[1], mt) for kv in a.runs}
    speech, noise = setup_split("test")
    refs = load_transcripts({u.name for u in speech})
    missing = [u.name for u in speech if u.name not in refs]
    print(f"transcripts: {len(refs)} of {len(speech)} test utterances ({len(missing)} missing)", flush=True)
    # Whisper decodes one 30 s window; drop longer utterances so nothing is truncated.
    n0 = len(speech)
    # The aligner replaced out-of-vocabulary words by <unk>; those references are incomplete.
    speech = [u for u in speech if u.name in refs and "<unk>" not in refs[u.name]
              and len(u.audio) <= 29.5 * D.SR]
    print(f"{len(speech)} of {n0} utterances kept (<= 29.5 s, complete transcript)", flush=True)
    items = build_set(speech, noise, a.noises, a.snrs, a.per_cell)
    print(f"WER set: {len(items)} mixtures, {sum(len(i['mix']) for i in items) / D.SR / 3600:.2f} h per condition", flush=True)
    asr = ASR(a.asr)

    rows = []
    clean_cache = {}
    t0 = time.time()
    per = a.per_cell
    for c0 in range(0, len(items), per):
        cell = items[c0:c0 + per]
        audios = {} if a.skip_refs else {"noisy": [i["mix"] for i in cell]}
        enh = enhance_whole if a.whole else enhance_chunked
        for name, m in runs.items():
            audios[name] = [enh(m, mt, torch.from_numpy(i["mix"])).numpy() for i in cell]
        if a.oracles:
            outs = [oracle_outputs(mt, torch.from_numpy(i["mix"]), torch.from_numpy(i["clean"])) for i in cell]
            for k in ("oracle_mag", "oracle_mod"):
                audios[k] = [o[k].numpy() for o in outs]
        hyps = {}
        if not a.skip_refs:
            new_clean = [i for i in cell if i["utt"] not in clean_cache]
            if new_clean:
                for i, h in zip(new_clean, asr([i["clean"] for i in new_clean], [f"clean|{i['utt']}" for i in new_clean])):
                    clean_cache[i["utt"]] = h
            hyps["clean"] = [clean_cache[i["utt"]] for i in cell]
        for cond, aud in audios.items():
            hyps[cond] = asr(aud, [f"{cond}|{it['noise']}|{it['snr']}|{it['utt']}" for it in cell])
        for cond, hs in hyps.items():
            for j, (it, h) in enumerate(zip(cell, hs)):
                sc = score(refs[it["utt"]], h["hyp"], asr.norm)
                sd = round(float(si_sdr(audios[cond][j], it["clean"])), 3) if cond in audios else ""
                rows.append(dict(noise=it["noise"], snr=it["snr"], utt=it["utt"], speaker=it["speaker"],
                                 condition=cond, si_sdr=sd, **sc, **h))
        print(f"{cell[0]['noise']}:{cell[0]['snr']:g} done ({time.time() - t0:.0f}s)", flush=True)

    path = os.path.join(a.out, f"wer_{a.asr}{a.tag}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)
    print(summarize(rows))


def _corpus(rows) -> float:
    return 100 * sum(r["sub"] + r["dele"] + r["ins"] for r in rows) / max(1, sum(r["n_ref"] for r in rows))


def _paired(rows, a: str, b: str, n_boot: int = 10000, seed: int = 0):
    """Corpus WER(a) - WER(b) in points, with a 95 % bootstrap CI over utterances (clusters)."""
    err = {}
    for r in rows:
        if r["condition"] in (a, b):
            k = (r["noise"], r["snr"], r["utt"])
            e = r["sub"] + r["dele"] + r["ins"]
            d = err.setdefault(k, [0, 0, r["n_ref"], r["utt"]])
            d[0 if r["condition"] == a else 1] += e
    utts = sorted({v[3] for v in err.values()})
    idx = {u: i for i, u in enumerate(utts)}
    D, N = np.zeros(len(utts)), np.zeros(len(utts))
    for ea, eb, n, u in err.values():
        D[idx[u]] += ea - eb
        N[idx[u]] += n
    rng = np.random.default_rng(seed)
    bs = rng.integers(0, len(utts), (n_boot, len(utts)))
    boot = 100 * D[bs].sum(1) / N[bs].sum(1)
    return 100 * D.sum() / N.sum(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def summarize(rows) -> str:
    for r in rows:
        for k in ("snr",):
            r[k] = float(r[k])
        for k in ("n_ref", "sub", "dele", "ins", "skipped"):
            r[k] = int(r[k])
        for k in ("temp", "cr"):
            r[k] = float(r[k])
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    keys = {c: sorted((r["noise"], r["snr"], r["utt"]) for r in rows if r["condition"] == c) for c in conds}
    for c in conds:
        assert keys[c] == keys[conds[0]], f"condition {c} was scored on a different set"
    snrs = sorted({r["snr"] for r in rows})
    noises = list(dict.fromkeys(r["noise"] for r in rows))
    L = [f"Mixtures per condition: {len(keys[conds[0]])}, "
         f"unique utterances: {len({r['utt'] for r in rows})}, "
         f"reference words per condition: {sum(r['n_ref'] for r in rows if r['condition'] == conds[0])}", ""]
    L += ["Corpus WER (%) by input SNR", "",
          "| Condition | " + " | ".join(f"{x:+g} dB" for x in snrs) + " | All |",
          "|---" * (len(snrs) + 2) + "|"]
    for c in conds:
        v = [r for r in rows if r["condition"] == c]
        L.append(f"| {c} | " + " | ".join(f"{_corpus([r for r in v if r['snr'] == x]):.1f}" for x in snrs)
                 + f" | {_corpus(v):.1f} |")
    L += ["", "Corpus WER (%) by noise type, all SNRs pooled", "",
          "| Noise | " + " | ".join(conds) + " |", "|---" * (len(conds) + 1) + "|"]
    for nz in noises:
        v = [r for r in rows if r["noise"] == nz]
        L.append(f"| {nz} | " + " | ".join(f"{_corpus([r for r in v if r['condition'] == c]):.1f}" for c in conds) + " |")
    pairs = [(c, "noisy") for c in conds if c not in ("clean", "noisy") and "noisy" in conds]
    pairs += [(c, "tf") for c in conds if c not in ("clean", "noisy", "tf") and "tf" in conds]
    L += ["", "Paired WER differences (points; negative = fewer errors), 95 % utterance-cluster bootstrap CI", "",
          "| Comparison | " + " | ".join(f"{x:+g} dB" for x in snrs) + " | All |",
          "|---" * (len(snrs) + 2) + "|"]
    for a_, b_ in pairs:
        cells = []
        for x in snrs + [None]:
            v = [r for r in rows if x is None or r["snr"] == x]
            d, lo, hi = _paired(v, a_, b_)
            cells.append(f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        L.append(f"| {a_} - {b_} | " + " | ".join(cells) + " |")
    sd = {c: [float(r["si_sdr"]) for r in rows if r["condition"] == c and r.get("si_sdr") not in (None, "")]
          for c in conds}
    if any(sd.values()):
        L += ["", "Mean SI-SDR (dB) of the decoded signals on these mixtures (the clean signal is the reference)", "",
              "| Condition | SI-SDR (dB) |", "|---|---|"]
        L += [f"| {c} | {np.mean(v):.2f} |" for c, v in sd.items() if v]
    L += ["", "Decoder behaviour: share of outputs that needed temperature fallback, that are still repetitive "
          "after it (compression ratio > 2.4), or that were dropped as no-speech; mean insertions per utterance", "",
          "| Condition | Fallback (%) | Still repetitive (%) | No-speech (%) | Insertions / utt |", "|---|---|---|---|---|"]
    for c in conds:
        v = [r for r in rows if r["condition"] == c]
        L.append(f"| {c} | {100 * np.mean([r['temp'] > 0 for r in v]):.1f} | {100 * np.mean([r['cr'] > 2.4 for r in v]):.1f} | "
                 f"{100 * np.mean([r['skipped'] for r in v]):.1f} | {np.mean([r['ins'] for r in v]):.2f} |")
    return "\n".join(L)


if __name__ == "__main__":
    main()
