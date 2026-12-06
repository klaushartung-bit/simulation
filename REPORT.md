# A Transformer can enhance speech in the modulation domain and reconstruct the waveform, at one-fifth of the training cost of the same model on STFT frames

> **SUPERSEDED.** This draft describes a first run that included synthetic white, pink and 4 Hz AM noise. That run was discarded at the user's request (unrealistic noise). It is being rerun with 10 realistic noise types; this file will be replaced with the new results.
repository; see [README.md](README.md) for the pipeline and how to reproduce it.*

## Summary (SCQA)

**Situation.** Neural speech enhancement usually works on the short-time Fourier transform (STFT).
**Complication.** A second transform over time, the modulation domain, separates speech's slow
envelope fluctuations (most energy below ~8 Hz, Figure 1) from stationary noise. But it discards
phase, and it was unclear whether a Transformer could operate on it and still return a waveform.
**Question.** Can a Transformer enhance noisy speech in the modulation domain and reconstruct the
clean signal, and how does it compare with the same Transformer working on STFT frames?

**Answer (governing thought).** Yes. The modulation-domain Transformer reconstructed speech that scored
**+0.8 dB SI-SDR and +0.08 PESQ better** than the STFT-domain Transformer after the same number of
training steps, at **one-fifth of the training time**. Neither model improved estimated
intelligibility (ESTOI) by more than 0.04, and the modulation route has a lower quality ceiling.

The three supporting findings follow the pipeline in order: can the signal be recovered, how good
is the output, and what does it cost.

| Mean over 1,350 test mixtures (9 noises × 5 SNRs, 4 unseen speakers) | SI-SDR (dB) | PESQ-WB | ESTOI | Training time | Tokens per second of audio | Parameters |
|---|---|---|---|---|---|---|
| Noisy input | 5.0 | 1.65 | 0.66 | – | – | – |
| Transformer, STFT (TF) domain, 2,000 steps | 10.2 | 2.03 | 0.68 | 35.3 min | 125 | 0.86 M |
| Transformer, modulation domain, 2,000 steps | 11.1 | 2.11 | 0.68 | 6.7 min | 15.6 | 1.93 M |
| Transformer, modulation domain, 8,000 steps | 12.4 | 2.24 | 0.70 | 25.6 min | 15.6 | 1.93 M |
| *Ceiling: ideal modulation-domain mask* | *17.4* | *2.90* | *0.84* | – | – | – |
| *Ceiling: clean STFT magnitude + noisy phase* | *19.3* | *3.81* | *0.95* | – | – | – |

---

## 1. The STFT→modulation transform loses only phase, which caps modulation-domain masking at 17.4 dB SI-SDR, versus 19.3 dB for STFT masking

- **The transform chain is exactly invertible.** The chain is waveform → STFT (32 ms window, 8 ms hop)
  → compressed magnitude |X|^0.3 → second STFT along time in each frequency bin (256 ms window,
  64 ms hop, 17 modulation bins from 0 to 62.5 Hz). It reconstructs a test signal at **176 dB SNR**
  (float64) when given the true phase, i.e. to numerical precision (`modenh/transforms.py`).
- **Phase is the only loss, and it costs the modulation route 1.9 dB of ceiling.** With *ideal*
  masks, re-using the noisy phase gives 19.3 dB SI-SDR for STFT-domain masking. Modulation-domain
  masking, which additionally keeps the noisy *modulation* phase, gives 17.4 dB. The gap is larger on
  perceptual scores: PESQ 3.81 vs 2.90, ESTOI 0.95 vs 0.84.
- **Both trained models are far below their ceilings** (10.2 of 19.3 dB; 11.1 of 17.4 dB). In this
  experiment the limit is therefore model size and training budget, not the representation. With
  much larger models or more training, the STFT route's higher ceiling could become the deciding
  factor. This experiment does not test that.

## 2. After equal training steps, the modulation-domain Transformer beat the STFT-domain Transformer on SI-SDR (+0.83 dB) and PESQ (+0.08), but not on ESTOI

Paired differences on the same 1,350 test mixtures. Brackets are 95 % bootstrap confidence intervals
that resample utterances (372 distinct). They cover test-sample uncertainty only; see the seed
check below for training variation.

| Comparison | SI-SDR (dB) | PESQ | ESTOI | Mixtures where first is better (SI-SDR) |
|---|---|---|---|---|
| Modulation − TF, 2,000 steps each | +0.83 [+0.70, +0.96] | +0.083 [+0.074, +0.092] | −0.004 [−0.006, −0.003] | 67 % |
| Modulation (8,000 steps) − TF (2,000 steps) | +2.14 [+2.02, +2.26] | +0.208 [+0.197, +0.220] | +0.016 [+0.015, +0.018] | 90 % |

- **The gain depends on the noise type.** It is largest for fluctuating noises: cafeteria
  +2.2 dB, metro +1.6 dB, babble +1.5 dB, 4 Hz AM noise +1.2 dB, street traffic +1.1 dB. It is close
  to zero for kitchen and washing machine (CI includes 0) and **negative for white noise (−0.8 dB)**
  (Figure 3, `results/stats.md`).
- **Intelligibility barely moved for any model.** ESTOI rose from 0.66 (noisy) to 0.68 (both
  2,000-step models) and 0.70 (8,000 steps). On white, pink, AM, kitchen and washing-machine noise,
  the modulation model scored slightly *lower* ESTOI than the TF model (−0.007 to −0.021). Its
  output is cleaner by SI-SDR and PESQ, but not more intelligible by this estimate.
- **Both models sometimes make high-SNR speech worse.** At +15 dB input SNR the output is worse
  than the input for babble (TF −4.7 dB, modulation −1.7 dB) and for 4 Hz AM noise (TF −2.7 dB,
  modulation −1.2 dB). The models remove some speech along with the noise (Figure 3).
- **Seed check.** SEED_PLACEHOLDER

## 3. The modulation route is about 5× cheaper to train, and spending 73 % of the STFT model's training time on it gave +2.1 dB SI-SDR over the STFT model

- **8× fewer tokens.** One token covers 64 ms of audio in the modulation domain versus 8 ms in the
  STFT domain (15.6 vs 125 tokens per second). A 4 s clip is 63 tokens instead of 501, and
  self-attention cost grows with the square of sequence length.
- **5.3× less wall-clock time per training step.** 2,000 steps took 6.7 min versus 35.3 min on
  4 CPU cores, including data generation and validation (7.8× in a model-only benchmark: 0.145 vs
  1.13 s per step at batch 16).
- **More steps in less time beat the STFT model clearly.** The 8,000-step modulation model trained in
  25.6 min (73 % of the STFT model's 35.3 min). It scored 12.4 dB SI-SDR, 2.24 PESQ and 0.70 ESTOI,
  better than the STFT model on 90 % of test mixtures. Over its last 1,000 steps, validation SI-SDR
  had flattened at about 13.3–13.45 dB while validation loss was still falling slowly (0.01075 →
  0.01059), so it was close to, but not fully, converged (Figure 4).

---

## Limitations: what this experiment does not show

1. **Small scale.** 9.2 h of speech from 18 training speakers, models of 0.9–1.9 M parameters, and
   at most 26 min of CPU training. The absolute scores are far below published enhancement systems
   and should not be compared with them.
2. **The parameter counts are not matched.** Both models share an identical Transformer core
   (4 layers, width 128). The modulation model has 1.07 M more parameters, all in its input/output
   projections, because each token carries 257 × 17 features. Part of its advantage could come from
   these extra parameters; a parameter-matched STFT model was not trained.
3. **Few seeds.** The STFT-domain model was trained once. SEED_LIMITATION_PLACEHOLDER
4. **4 test speakers.** Confidence intervals resample mixtures and utterances, not speakers. Per
   speaker, the 2,000-step modulation-minus-TF difference was +0.70, +0.75, +1.29 and −0.12 dB.
   The last speaker had only 92 mixtures.
5. **Only seen noise types are tested.** Training and test noise come from the same DEMAND
   recordings (disjoint time segments) and the same synthetic generators. Generalisation to unseen
   noise types was not tested.
6. **Noisy phase.** Both systems re-use the noisy acoustic phase, and the modulation system also
   keeps the noisy modulation phase. No phase is estimated.
7. **Latency.** Both models are non-causal (they see the whole utterance). In addition, the
   modulation transform needs a 256 ms window, so a real-time version would have at least
   about 280 ms of algorithmic latency (31 hops × 8 ms + a 32 ms window). That is likely too long for applications such as hearing aids;
   this was not tested.
8. **Objective metrics only.** SI-SDR, PESQ and ESTOI are computational estimates; there was no
   listening test. One spectrogram example (Figure 5) suggests the modulation output smears
   residual noise in time around speech onsets, which fits its 256 ms window. That observation is
   qualitative.
9. **No tuning.** Window sizes, compression exponent (0.3), mask range ([0, 2]), model width and
   learning rate were fixed in advance for both models and not tuned.

## Next steps, ranked by how much they would change the conclusion

1. **Settle the equal-steps comparison.** Train 2–3 seeds of the STFT model plus a parameter-matched
   STFT model (width ≈ 192). Cost: about 35–60 min each on this CPU.
2. **Raise the modulation ceiling.** Predict a complex modulation-domain mask (or the modulation
   phase) instead of a real mask. That attacks the 1.9 dB / 0.9 PESQ gap in finding 1.
3. **Reduce smearing and latency.** Try a shorter modulation window (e.g. 128 ms), multi-resolution
   modulation features, or a hybrid model that reads modulation features but outputs a
   frame-rate STFT mask.
4. **Scale and generalise.** Use more speech and noise, and add a held-out-noise test set.

## Figures

1. `results/figures/modulation_spectra.png`: modulation spectra of clean speech and the 9 noises.
2. `results/figures/metrics_vs_snr.png`: SI-SDR, PESQ and ESTOI against input SNR, all conditions.
3. `results/figures/si_sdr_improvement_per_noise.png`: SI-SDR improvement per noise type.
4. `results/figures/training_curves.png`: validation SI-SDR against step and against wall-clock time.
5. `results/figures/example_STRAFFIC_+0dB.png`, `example_babble_+0dB.png`: example spectrograms.
   Matching audio is in `results/audio/`.

## Method details

- **Data.** Clean speech: 2,650 LibriSpeech utterances (24 speakers, 9.2 h), split 18 / 2 / 4
  speakers for train / validation / test. Noise: five DEMAND recordings (cafeteria, street, metro,
  kitchen, washing machine; channel 1, split 60 / 10 / 30 % in time) and four synthetic types
  (white, pink, speech-shaped noise 100 % amplitude-modulated at 4 Hz, 8-talker babble). Training
  mixtures were drawn on the fly at SNR U(−7.5, 17.5) dB. The test grid is 9 noises × {−5, 0, 5, 10,
  15} dB × 30 mixtures of 6 s. Realised SNR matched the target to within 2·10⁻⁶ dB.
- **Models.** Pre-norm Transformer encoder, 4 layers, width 128, 4 heads, feed-forward 512, GELU,
  sinusoidal positions, dropout 0.1, sigmoid mask scaled to [0, 2].
  - TF model: one token per STFT frame (257 log-magnitude features); it outputs a mask on |X|^0.3.
  - Modulation model: one token per modulation frame (257 × 17 log-magnitude features); it outputs
    a real mask on the complex modulation spectrum, followed by the inverse modulation STFT.
- **Training.** Identical for both: same data stream, batch 16 × 4 s, AdamW (lr 1e-3, weight decay
  0.01), 200 warm-up steps, cosine decay, gradient clip 1.0. Loss: MSE between the reconstructed and
  the clean compressed STFT magnitude. The checkpoint with the lowest validation loss was used (the
  last checkpoint in all runs).
- **Metrics.** SI-SDR; wide-band PESQ (`pesq` 0.0.4); extended STOI (`pystoi` 0.4.1).

## Data sources

- Clean speech: A. Ragano, *Degraded Librispeech*, Zenodo, doi:10.5281/zenodo.8380442 (CC-BY-4.0),
  file `clean_ls.tar.gz`. It is derived from LibriSpeech (Panayotov et al., ICASSP 2015, as cited in
  that record).
- Noise: *DEMAND: a collection of multi-channel recordings of acoustic noise in diverse
  environments*, Zenodo, doi:10.5281/zenodo.1227121 (CC-BY-4.0).
