# A modulation-domain Transformer rebuilds cleaner speech than the same model on STFT frames, at about one-sixth of the training time, but no enhanced output helped a speech recogniser

*Speech-enhancement experiment on 10 realistic noise types. Pipeline and reproduction: [README.md](README.md).
All numbers are from the files in `results/`; uncertainties are stated where they apply.*

## Summary

**Situation.** Neural speech enhancement usually predicts a mask on short-time Fourier transform (STFT)
frames. A second transform along time, the modulation domain, separates the slow envelope
fluctuations of speech (mostly below ~8 Hz, Figure 1) from those of many noises.
**Complication.** The modulation route discards phase twice, it had not been tried here with a
Transformer on realistic noise, and it was open whether log-scaled axes (ERB frequency bands, log
amplitude, octave-spaced modulation bands) help, or whether any of it helps a downstream recogniser.
**Question.** Does a Transformer that enhances speech in the modulation domain beat the same
Transformer on STFT frames, which axis scaling works best, and does the output help speech recognition?

**Answer.** Yes for signal quality, no for recognition: averaged over three training seeds each, the modulation-domain Transformer beat the STFT-domain Transformer by 0.40 dB SI-SDR and 0.07 PESQ at about one-sixth of the training time (ERB bands with octave modulation bands added about 0.4 dB, log amplitude cost about 2.5 dB), yet every trained model raised Whisper's word error rate 2–4 points above the unprocessed noisy input.

The three findings follow the processing chain: what the representation allows, what the trained
models achieve and at what cost, and whether the output is more useful downstream.

| System | SI-SDR (dB) | PESQ-WB | ESTOI | Whisper WER (%) | Training time | Tokens / s audio | Parameters |
|---|---|---|---|---|---|---|---|
| Noisy input | 5.0 | 1.95 | 0.740 | 13.7 | – | – | – |
| TF: Transformer on STFT frames, 2,000 steps | 13.0 | 2.35 | 0.756 | 16.9 | 37.3 min | 125 | 0.86 M |
| Mod: Transformer in the modulation domain, 2,000 steps | 13.4 | 2.41 | 0.751 | 17.5 | 6.2 min | 15.6 | 1.93 M |
| Mod 4x: same, 8,000 steps | 14.4 | 2.50 | 0.762 | 17.8 | 24.7 min | 15.6 | 1.93 M |
| ERB bands + power-law amplitude + octave modulation, 2,000 steps | 13.8 | 2.48 | 0.759 | 15.8 | 5.3 min | 15.6 | 0.92 M |
| ERB bands + log amplitude + octave modulation, 2,000 steps | 10.5 | 2.28 | 0.747 | 16.5 | 5.4 min | 15.6 | 0.92 M |
| *Oracle: clean STFT magnitude + noisy phase* | *21.6* | *3.96* | *0.957* | *4.5* | – | – | – |
| *Oracle: ideal modulation mask + noisy modulation phase* | *19.8* | *3.24* | *0.876* | *5.1* | – | – | – |
| *Clean speech* | – | – | – | *4.8* | – | – | – |

SI-SDR, PESQ and ESTOI: means over 1,500 test mixtures (10 noises × 5 SNRs from −5 to +15 dB × 30,
6 s each, 4 unseen speakers). WER: 800 full-length utterances (10 noises × 4 SNRs from −5 to +10 dB ×
20). Training on 4 CPU threads. TF and Mod rows are the seed-0 models, the only ones transcribed;
their three-seed means are 12.99 vs 13.39 dB SI-SDR, 2.34 vs 2.41 PESQ, 0.755 vs 0.751 ESTOI and
35.9 vs 6.2 min of training. All other trained rows are single runs.

---

## 1. The modulation transform loses only phase, which costs 1.8 dB of ceiling with power-law amplitude; with log amplitude the noisy-phase ceiling collapses below the noisy input

- **The transform chain is exactly invertible.** Waveform → STFT (32 ms Hann, 8 ms hop, 257 bins)
  → |X|^0.3 → STFT along time in each bin (256 ms window, 64 ms hop, 17 modulation bins 0–62.5 Hz)
  reconstructs a test signal at 176 dB SNR (float64) when the true phase is kept
  (`modenh/transforms.py`). Only the acoustic phase and the modulation phase are lost when masking.
- **Keeping the noisy modulation phase costs 1.8 dB SI-SDR and 0.72 PESQ of ceiling.** On the
  1,500 test mixtures, the clean STFT magnitude with the noisy phase reaches 21.6 dB SI-SDR, PESQ
  3.96, ESTOI 0.957. The ideal modulation mask with the noisy modulation phase reaches 19.8 dB,
  3.24, 0.876. ERB bands cost a further 0.2–0.8 dB of ceiling, and octave instead of linear
  modulation bands 1.7–1.8 dB (`results/reps/summary.md`, 500 mixtures).
- **With log amplitude, the "ideal magnitude + noisy phase" oracle is not a ceiling.** For the four
  log-amplitude representations with a modulation axis it scores −17.6, −13.4, −12.7 and −9.1 dB
  (500 mixtures). The noisy modulation phase of *log* energy differs so much from the clean one that
  the rebuilt log energy overshoots by up to ~55 nats (99th percentile 7.7–16.4, versus 0.2–0.3
  for power-law amplitude). exp() turns that into spikes holding most of the output energy. Clipping
  the mask to the networks' range [0, 2] only lifts the oracle to −1.3 to +0.3 dB, below the
  5.0 dB input, while trained networks with the same mask family reach 10.5 dB
  (`results/reps/oracle_bounded.txt`, 100 mixtures). The oracle ceilings also did not rank the
  trained models: ERB + octave modulation had the lowest power-law ceiling (17.8 dB) and the best
  trained score (13.8 dB).

## 2. Averaged over three seeds, the modulation model beat the STFT model by 0.4 dB SI-SDR and 0.07 PESQ after equal training steps, at about one-sixth of the training time; ERB bands with octave modulation added 0.4 dB, log amplitude lost 2.4–2.5 dB

Paired differences on the same 1,500 test mixtures; brackets are 95 % bootstrap confidence intervals
that resample the 368 distinct utterances. They cover test-sample uncertainty, not training randomness.

| Comparison | SI-SDR (dB) | PESQ-WB | ESTOI | Mixtures where first is better (SI-SDR) |
|---|---|---|---|---|
| Mod − TF, 2,000 steps each, mean of 3 seeds each | +0.40 [+0.30, +0.50] | +0.072 [+0.064, +0.080] | −0.004 [−0.005, −0.003] | 61 % |
| Mod − TF, seed 0 only | +0.39 [+0.29, +0.49] | +0.069 [+0.060, +0.078] | −0.005 [−0.006, −0.004] | 60 % |
| Mod 4x (8,000 steps) − TF (2,000 steps) | +1.41 [+1.31, +1.51] | +0.153 [+0.143, +0.163] | +0.006 [+0.005, +0.008] | 86 % |
| ERB + power-law + octave modulation − Mod | +0.43 [+0.35, +0.51] | +0.067 [+0.058, +0.076] | +0.008 [+0.007, +0.009] | 64 % |
| ERB + log amplitude + octave modulation − Mod | −2.87 [−3.00, −2.74] | −0.138 [−0.151, −0.126] | −0.003 [−0.005, −0.002] | 6 % |

- **The advantage held across training seeds, but it is small.** Mean SI-SDR of the three Mod
  seeds was 13.40, 13.19 and 13.58 dB (spread 0.39 dB); of the three TF seeds 13.01, 12.92 and
  13.04 dB (spread 0.12 dB). Every Mod seed scored above every TF seed on SI-SDR (by +0.15 to
  +0.66 dB) and on PESQ (by +0.044 to +0.104), and below every TF seed on ESTOI (by 0.002 to
  0.006). With three seeds per side, that complete separation would occur by chance with
  probability 1/20 if both models' seed results came from the same distribution (one-sided rank test, p = 0.05; Welch t-test on the
  seed means p = 0.06). The seed evidence therefore supports a real but small advantage; it does
  not prove it.
- **It is cheaper: 15.6 instead of 125 tokens per second of audio, 5.8× less training time.**
  2,000 steps took 370 s for Mod (369–373 s over three seeds) versus 2,155 s for TF (2,086–2,237 s)
  on 4 CPU threads, including data generation and validation. The 8,000-step modulation model
  needed 1,480 s, 69 % of the mean TF time, and beat TF seed 0 on 86 % of mixtures. Timings were taken on a shared CPU; some runs overlapped with other jobs, so
  differences below ~20 % are not meaningful.
- **The gain depends on the noise.** Averaged over three seeds each, Mod − TF ranged from +1.45 dB
  (cafeteria) to −0.84 dB (office). The CI was above zero for six noises (cafeteria, babble, train
  station, metro, town square, street traffic), below zero for office, washing machine and kitchen,
  and included zero for bus (Figure 3 shows seed 0; all seeds in `results/stats.md`). Which property of the noise drives this was not tested.
- **Log amplitude hurt; log frequency and log modulation spacing helped slightly.** With no
  modulation axis, log amplitude cost 0.8 dB versus TF; with a modulation axis (linear or octave,
  linear or ERB frequency) it cost 2.4–2.5 dB versus TF in every variant. ERB bands with power-law
  amplitude matched Mod (+0.05 dB) with 54 % of its parameters; adding octave modulation bands gave
  the best model (13.8 dB, PESQ 2.48), with 0.92 M parameters and 315 s of training (Figure 6).
  Each representation was trained once. The +0.43 dB over Mod is about the spread of Mod across
  three seeds (0.39 dB), so I treat it as suggestive; the log-amplitude loss is about seven times that.
- **No model handles babble.** Averaged over SNRs, babble came out *worse* than the input for TF
  (−1.3 dB) and Mod (−0.5 dB); only Mod 4x broke even (+0.1 dB). At +15 dB input SNR, babble lost
  4.1 dB (TF), 2.5 dB (Mod) and 1.6 dB (Mod 4x): the models remove target speech along with
  competing talkers.

## 3. Neither model made speech more useful downstream: ESTOI rose by at most 0.02, and every trained model raised Whisper's word error rate by 2–4 points, although ideal masks with the same resynthesis bring it to clean-speech level

Whisper base.en transcribed 800 full-length mixtures per condition (10 noises × {−5, 0, 5, 10} dB ×
20 utterances, 28,384 reference words). Each utterance was enhanced in one pass. Paired differences
with 95 % CIs that resample the 329 distinct utterances (`results/wer/summary.md`, Figure 7).

| Condition | WER (%) | − noisy input (points) | Substitutions / deletions / insertions (%) |
|---|---|---|---|
| Clean speech | 4.8 | | 2.4 / 2.0 / 0.4 |
| Noisy input | 13.7 | | 7.3 / 5.0 / 1.4 |
| TF | 16.9 | +3.2 [+2.4, +4.0] | 8.2 / 7.1 / 1.5 |
| Mod | 17.5 | +3.7 [+2.9, +4.6] | 9.1 / 7.3 / 1.1 |
| Mod 4x | 17.8 | +4.1 [+3.3, +4.9] | 9.6 / 6.7 / 1.5 |
| *Oracle: clean STFT magnitude + noisy phase* | *4.5* | *−9.2 [−11.0, −7.4]* | *2.4 / 1.8 / 0.4* |
| *Oracle: ideal modulation mask* | *5.1* | *−8.6 [−10.1, −7.2]* | *3.3 / 1.2 / 0.5* |
| ERB + power-law + octave modulation (best variant) | 15.8 | +2.1 [+1.5, +2.8] | 8.2 / 6.5 / 1.2 |
| Other five representation variants | 16.3–17.6 | +2.6 to +3.8 | |

- **Intelligibility estimates barely moved.** ESTOI rose from 0.740 (noisy) to 0.751–0.762, against
  0.876 for the ideal modulation mask and 0.957 for the clean magnitude. Mod scored 0.005 *below* TF.
- **Enhancement raised Whisper's error rate at every SNR, and lowered it in no noise type.** The
  increase was largest at −5 dB (+5.8 to +7.2 points) and smallest at +10 dB (+0.7 to +1.6). No
  model reduced WER with a CI below zero for any of the 10 noise types; the only negative point
  estimates were for bus (Mod −1.0 [−2.8, +0.2], Mod 4x −0.2). The largest increases were for train
  station (+6.1 to +9.6) and cafeteria (+4.4 to +8.0). Enhancing in 4 s chunks instead of whole
  utterances changed nothing material (TF: −0.3 [−1.0, +0.4] points).
- **Per noise type, Mod's SI-SDR advantage over TF did not predict its WER difference.** On the WER
  mixtures, Mod's four largest SI-SDR gains over TF were for train station (+1.37 dB), metro
  (+1.05), cafeteria (+0.94) and babble (+0.74). For station and cafeteria Mod had 3.5 [+1.1, +5.9]
  and 3.6 [+1.4, +5.9] points *more* word errors than TF; for metro and babble 1.7 [−4.5, +0.6] and
  1.9 [−5.1, +1.0] points fewer (Spearman ρ = +0.25 across the 10 noises, p = 0.49).
- **The resynthesis is not the cause; the estimated masks are.** Ideal masks with the same noisy-phase
  resynthesis bring WER to 4.5 % and 5.1 %, close to clean speech (4.8 %). The trained models add
  deletions (+1.7 to +2.3 points over noisy, i.e. speech removed) and substitutions (+0.9 to +2.3,
  i.e. speech distorted).
- **Better SI-SDR did not mean better recognition.** Across the 9 trained systems, mean SI-SDR on
  the WER mixtures and WER were not related (Spearman ρ = +0.28, p = 0.46; n = 9, so only a strong
  relation could have been detected). Mod 4x had the highest SI-SDR (13.0 dB vs 11.5 dB for TF) and
  the highest WER (+0.9 [+0.2, +1.5] points vs TF). The two ERB log-amplitude modulation models had
  2.8 dB *lower* SI-SDR than TF but slightly lower WER (−0.6 and −0.4 points, CIs include 0). Mod − TF was
  +0.6 [−0.1, +1.2] points, i.e. not resolved. Only ERB + power-law + octave modulation was better
  than TF on both (WER −1.1 [−1.7, −0.5] points), and it was still worse than no enhancement.
- **Caveats.** Whisper base.en is one recogniser; a larger or noise-trained recogniser, or one
  fine-tuned on enhanced speech, may react differently (not tested). All test utterances come from
  LibriSpeech train-clean-100; I am not certain whether Whisper's training data contains LibriSpeech,
  which could lower the clean and oracle WER. I have not verified literature on how speech
  enhancement affects robust recognisers; I do not have a verified source for whether this result is
  typical.

---

## Limitations: what this experiment does not show

1. **Small scale.** 9.2 h of speech from 18 training speakers, models of 0.8–1.9 M parameters, at
   most 37 min of CPU training each. Absolute scores are far below published systems and should not
   be compared with them.
2. **Parameters are not matched.** All models share the Transformer core (4 layers, width 128). Mod
   has 1.07 M more parameters than TF, all in its input/output projections (257 × 17 features per
   token). The ERB + octave-modulation model has 0.92 M parameters, 7 % more than TF's 0.86 M, and
   beat TF by 0.82 dB (one seed), so the extra parameters do not seem necessary for the advantage.
   A parameter-matched TF model was not trained.
3. **Few seeds.** Mod and TF were trained with three seeds each; Mod 4x and all six representation
   variants once. Seed spread was 0.39 dB (Mod) and 0.12 dB (TF), so single-run differences of
   ~0.4 dB, such as ERB + power-law + octave modulation over Mod, are not settled. WER was measured
   on the seed-0 TF and Mod models only.
4. **Four test speakers.** CIs resample utterances, not speakers. Mod − TF per speaker (three-seed
   means) was +0.07, +0.45, +0.83 and −0.19 dB; the last speaker had only 92 mixtures.
5. **Seen noise types only.** Training and test noise come from disjoint time segments of the same
   DEMAND recordings and the same babble generator. Unseen noise types were not tested.
6. **Noisy phase.** No model estimates phase; the modulation models also keep the noisy modulation phase.
7. **Latency.** All models are non-causal. The modulation window alone implies at least ~280 ms of
   algorithmic latency in a streaming version; this was not tested.
8. **No listening test.** SI-SDR, PESQ and ESTOI are computational estimates.
9. **No tuning.** Window sizes, compression (0.3), mask range ([0, 2]), model width and learning rate
   were fixed in advance for every model.
10. **One recogniser.** WER was measured with Whisper base.en only, without fine-tuning on enhanced
    speech. All WER test utterances are from LibriSpeech train-clean-100; I am not certain whether
    Whisper was trained on LibriSpeech.

## Next steps, ranked by how much they could change the conclusion

1. **Make the enhancement useful for recognition.** The ideal masks show the representation can bring
   WER from 13.7 % to about 5 %; the trained masks remove and distort speech instead. Cheap tests:
   add back a fraction of the noisy input, penalise speech removal more than residual noise in the
   loss, or train with a recogniser-based loss. Which of these helps is untested.
2. **Settle the small differences.** Train a parameter-matched TF model and more seeds of the best
   variant (ERB + power-law + octave modulation), whose +0.4 dB over Mod is within seed spread.
3. **Raise the modulation ceiling.** Predict a complex modulation mask or the modulation phase, which
   targets the 1.8 dB / 0.72 PESQ gap to the STFT ceiling. For log amplitude, predict the target
   directly instead of masking noisy coefficients, since noisy-phase masking fails there (finding 1).
4. **Scale and generalise.** More speech and noise, held-out noise types, and a causal model with
   the latency cost of the 256 ms modulation window measured.

## Figures

1. `results/figures/modulation_spectra.png`: modulation spectra of clean speech and the 10 noises.
2. `results/figures/metrics_vs_snr.png`: SI-SDR, PESQ and ESTOI against input SNR.
3. `results/figures/si_sdr_improvement_per_noise.png`: SI-SDR improvement per noise type.
4. `results/figures/training_curves.png`: validation SI-SDR against step and wall-clock time.
5. `results/figures/example_babble_+0dB.png`: example spectrograms; audio in `results/audio/`.
6. `results/figures/representations.png`: all representations against the TF baseline.
7. `results/figures/wer.png`: Whisper word error rate against SNR and per noise type.

## Method details

- **Data.** Clean speech: 2,650 LibriSpeech utterances (24 speakers, 9.2 h, 16 kHz), split by speaker
  18 / 2 / 4 for train / validation / test. Noise: channel 1 of nine DEMAND environments (cafeteria,
  street traffic, metro, kitchen, washing machine, office, bus, train station, town square), each
  recording split 60 / 10 / 30 % in time; plus 8-talker babble summed from LibriSpeech talkers of
  the same split, never the target talker. No synthetic stationary noise. Training mixtures are drawn
  on the fly at SNR U(−7.5, 17.5) dB. Test grid: 10 noises × {−5, 0, 5, 10, 15} dB × 30 mixtures of
  6 s = 1,500 mixtures.
- **Models.** Pre-norm Transformer encoder (PyTorch `nn.TransformerEncoderLayer`, `norm_first=True`),
  4 layers, width 128, 4 heads, feed-forward 512, GELU, sinusoidal positions, dropout 0.1.
  - TF: one token per STFT frame, 257 log-magnitude features, sigmoid mask in [0, 2] on |X|^0.3.
  - Mod: one token per modulation frame, 257 × 17 log-magnitude features, real mask in [0, 2] on
    the complex modulation spectrum, then the inverse modulation STFT.
  - Representations (`modenh/reps.py`): ERB = 59 triangular bands on an ERB-rate scale that sum to
    one per bin, so band gains interpolate back to the 257 bins; log amplitude = log band energy;
    octave modulation = lowpass plus raised-cosine bands at 0.5–32 Hz, one token per 64 ms.
    Log amplitude without a modulation axis uses an additive offset of −60 to +20 dB in log energy
    instead of a multiplicative mask.
- **Training.** Identical for every model: same data stream, batch 16 × 4 s, AdamW (lr 1e-3,
  weight decay 0.01), 200 warm-up steps, cosine decay, gradient clipping at 1.0, 2,000 steps
  (8,000 for Mod 4x). Loss: mean squared error between the reconstructed and the clean |X|^0.3.
  The checkpoint with the lowest validation loss was used.
- **Metrics.** SI-SDR; wide-band PESQ (`pesq` 0.0.4); extended STOI (`pystoi` 0.4.1). Paired
  differences with 95 % percentile bootstrap CIs (10,000 resamples of utterances, because one
  utterance can appear in several noise/SNR cells).
- **WER.** Whisper base.en (`openai-whisper` 20250625, CPU, fp32) on full utterances of at most 17.2 s.
  Decoding follows the rule of `whisper.transcribe()`: greedy first; if the output's compression
  ratio exceeds 2.4 or its mean log-probability is below −1, retry at temperatures 0.2–1.0; outputs
  with no-speech probability above 0.6 and low log-probability are dropped. References: the word
  tier of the LibriSpeech forced alignments listed below; 6 utterances whose alignment contains
  `<unk>` are excluded. Hypotheses and references are normalised with Whisper's
  `EnglishTextNormalizer`; edit counts from `jiwer` 4.0.0. Corpus WER = total edits / total
  reference words.

## Data and software sources

- Clean speech: A. Ragano, *Degraded Librispeech*, Zenodo, doi:10.5281/zenodo.8380442 (CC-BY-4.0),
  file `clean_ls.tar.gz`. It is derived from LibriSpeech (Panayotov et al., ICASSP 2015, as cited in
  that record).
- Noise: *DEMAND: a collection of multi-channel recordings of acoustic noise in diverse
  environments*, Zenodo, doi:10.5281/zenodo.1227121 (CC-BY-4.0).
- Transcripts: LibriSpeech word alignments by L. Lugosch et al., Zenodo, doi:10.5281/zenodo.2619474.
- Recogniser: OpenAI Whisper base.en, `openai-whisper` package version 20250625 (MIT licence).
- Literature: this environment could not reach the bibliographic services needed to verify papers, so
  the report cites no papers beyond the dataset records above.
