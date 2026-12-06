# Speech enhancement in the modulation domain with a Transformer

This experiment mixes clean speech with nine kinds of noise at five SNRs. It converts the
mixtures to a time-frequency (STFT) representation and from there to a modulation-domain
representation, and trains a Transformer on each representation to reconstruct the clean
speech waveform.

**Results and conclusions: see [REPORT.md](REPORT.md).**

## Pipeline

```
waveform x[n] ──STFT (32 ms Hann, 8 ms hop)──► X[f,t]  (257 bins, 125 frames/s)
            │
            ├─ phase ∠X  (kept aside; re-used for synthesis)
            └─ A = |X|^0.3 ──STFT along t, per bin f (256 ms Hann, 64 ms hop)──► Z[f,m,k]
                                                       (17 modulation bins 0–62.5 Hz, 15.6 frames/s)

Transformer: tokens = modulation frames k, features = log|Z[:, :, k]| (257×17)
             → real mask on Z (noisy modulation phase kept)
inverse:     Ẑ ──inverse modulation STFT──► Â ──|·|^(1/0.3), × e^{j∠X}──► inverse STFT ──► ŝ[n]
```

The baseline is the same Transformer core operating directly on STFT frames: tokens = 8 ms
frames, features = log|X[:, t]|, giving a real mask on A.

Both transforms are exactly invertible (round-trip SNR 176 dB in float64 with the true phase,
`modenh/transforms.py`). The only information that the pipeline discards is the acoustic phase.
The modulation-domain model also keeps the noisy modulation phase.

## Data

| | Source | Use |
|---|---|---|
| Clean speech | 2,650 LibriSpeech utterances, 24 speakers, 9.2 h, 16 kHz, distributed in the *Degraded Librispeech* Zenodo record (doi:10.5281/zenodo.8380442, CC-BY-4.0, file `clean_ls.tar.gz`) | split by speaker: 18 train / 2 val / 4 test |
| Recorded noise | DEMAND (doi:10.5281/zenodo.1227121, CC-BY-4.0), channel 1 of nine environments: cafeteria, street traffic, metro, kitchen, washing machine, office, bus, train station, public square | each 300 s recording split in time: 60 % train / 10 % val / 30 % test |
| Babble | 8 LibriSpeech talkers summed, drawn from the same speaker split, never the target talker | generated on the fly |
| Transcripts (WER only) | word tier of the Montreal-Forced-Aligner TextGrids of Lugosch et al. (doi:10.5281/zenodo.2619474); all 380 test utterances are from LibriSpeech train-clean-100 | references for `wer_eval.py`; 6 utterances whose alignment contains `<unk>` are excluded |

Training mixtures are generated on the fly with SNR drawn uniformly from −7.5 to 17.5 dB and a
random level. The test grid is 10 noise types × {−5, 0, 5, 10, 15} dB × 30 mixtures of 6 s =
1,500 mixtures from the 4 unseen test speakers. No synthetic stationary noise (white, pink) is used.

The WER test set uses full-length utterances instead (mean 12.5 s, at most 17.2 s): 10 noise types ×
{−5, 0, 5, 10} dB × 20 utterances = 800 mixtures per condition, 28,384 reference words. The main
WER condition enhances each utterance in one pass; a second run on 4 s chunks with 50 % overlap and
periodic-Hann cross-fades (exact reconstruction for an identity model) is kept as `*_chunked`. Two
oracle references (clean STFT magnitude or ideal modulation mask, both with the noisy phase) show what
the resynthesis itself costs the recogniser. Whisper base.en decodes every condition with the fallback rule of
`whisper.transcribe()` (greedy first; temperatures 0.2–1.0 when the output is repetitive or
improbable), which prevents the repetition loops that plain greedy decoding produced on noisy babble.

LibriSpeech itself (openslr.org) and Hugging Face were not reachable from this environment;
the Zenodo copy above was.

## Reproduce

```bash
pip install torch scipy soundfile pystoi matplotlib openai-whisper jiwer
pip install "setuptools<75" wheel cython && pip install --no-build-isolation pesq
python prepare_data.py --wer               # ~3.1 GB into data/ (without --wer: ~1.9 GB, no WER)
./run_all.sh        # train TF, modulation and long-trained modulation models, evaluate, statistics
./run_wer.sh        # Whisper WER on clean, noisy and enhanced speech
./run_reps.sh       # log-frequency / log-amplitude / log-modulation variants and oracle ceilings
./run_wer_reps.sh   # WER of those variants
./run_tf_seeds.sh   # two more TF training seeds (the modulation model's extra seeds are in run_all.sh)
python oracle_bounded.py > results/reps/oracle_bounded.txt   # log-amplitude oracle, mask clipped to [0, 2]
python stats.py results/metrics.csv results/seeds/metrics.csv results/seeds_tf/metrics.csv \
    results/reps/metrics.csv > results/stats.md   # all paired comparisons, incl. three-seed means
python make_figures.py reps results/metrics.csv results/reps/metrics.csv \
    results/wer/wer_base.en_whole.csv results/wer/wer_base.en_reps.csv
python make_figures.py wer results/wer/wer_base.en_refs.csv results/wer/wer_base.en_whole.csv
# or step by step:
python train.py --domain mod --steps 2000 --out runs/mod        # ~7 min on 4 CPU cores
python train.py --domain tf  --steps 2000 --out runs/tf         # ~40 min on 4 CPU cores
python train.py --domain mod --steps 8000 --out runs/mod_long   # ~28 min
python evaluate.py --runs tf=runs/tf/best.pt mod=runs/mod/best.pt mod_long=runs/mod_long/best.pt
python make_figures.py modspec
python make_figures.py results results/metrics.csv
python make_figures.py training runs/mod runs/tf runs/mod_long
python make_figures.py example runs/tf/best.pt runs/mod/best.pt
```

## Layout

| Path | Content |
|---|---|
| `modenh/transforms.py` | STFT → modulation transform and its exact inverse |
| `modenh/data.py` | speech loading, speaker split, noise generation, SNR mixing |
| `modenh/models.py` | Transformer mask estimators for both domains |
| `modenh/reps.py` | ERB / log-amplitude / octave-modulation representations |
| `train.py`, `evaluate.py`, `oracles.py`, `oracle_bounded.py`, `wer_eval.py`, `stats.py`, `make_figures.py` | experiment scripts |
| `results/wer/` | per-utterance Whisper hypotheses and edit counts, WER summary tables |
| `results/metrics.csv` | per-mixture SI-SDR, PESQ-WB, ESTOI for every condition |
| `results/seeds/`, `results/seeds_tf/` | the same metrics for the extra training seeds of Mod and TF |
| `results/reps/` | metrics, oracle ceilings and summary of the log-scale representation variants |
| `results/stats.md` | paired differences with bootstrap CIs, per seed, noise type and speaker |
| `results/tables.md`, `results/figures/` | summary tables and figures |
| `results/audio/` | example mixtures and outputs (0 dB SNR) |
| `runs/*/log.json` | training logs |
