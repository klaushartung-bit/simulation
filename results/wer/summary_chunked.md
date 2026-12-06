Mixtures per condition: 800, unique utterances: 329, reference words per condition: 28384

Corpus WER (%) by input SNR

| Condition | -5 dB | +0 dB | +5 dB | +10 dB | All |
|---|---|---|---|---|---|
| clean | 4.0 | 5.4 | 4.1 | 5.7 | 4.8 |
| noisy | 29.1 | 14.0 | 6.8 | 5.3 | 13.7 |
| tf | 34.4 | 18.3 | 7.8 | 6.3 | 16.6 |
| mod | 36.6 | 19.9 | 9.3 | 6.4 | 18.0 |
| mod_long | 35.3 | 19.9 | 8.6 | 6.0 | 17.4 |

Corpus WER (%) by noise type, all SNRs pooled

| Noise | clean | noisy | tf | mod | mod_long |
|---|---|---|---|---|---|
| babble | 4.3 | 49.3 | 52.9 | 54.1 | 52.8 |
| PCAFETER | 4.9 | 28.3 | 32.9 | 36.0 | 35.2 |
| STRAFFIC | 5.5 | 8.0 | 11.9 | 13.6 | 12.9 |
| TMETRO | 3.3 | 10.0 | 14.5 | 13.9 | 13.7 |
| DKITCHEN | 4.1 | 4.9 | 5.8 | 7.1 | 6.6 |
| DWASHING | 4.6 | 4.2 | 4.2 | 4.5 | 4.6 |
| OOFFICE | 4.8 | 3.6 | 4.1 | 3.8 | 4.6 |
| TBUS | 6.3 | 5.8 | 5.7 | 6.8 | 5.4 |
| PSTATION | 4.9 | 17.9 | 24.2 | 29.1 | 27.7 |
| SPSQUARE | 5.2 | 8.6 | 13.8 | 15.1 | 14.5 |

Paired WER differences (points; negative = fewer errors), 95 % utterance-cluster bootstrap CI

| Comparison | -5 dB | +0 dB | +5 dB | +10 dB | All |
|---|---|---|---|---|---|
| tf - noisy | +5.4 [+3.8, +7.0] | +4.2 [+2.9, +5.8] | +1.0 [+0.2, +1.9] | +1.0 [+0.1, +2.1] | +2.9 [+2.2, +3.6] |
| mod - noisy | +7.5 [+5.6, +9.5] | +5.9 [+4.3, +7.5] | +2.5 [+1.6, +3.7] | +1.1 [+0.4, +2.0] | +4.3 [+3.5, +5.0] |
| mod_long - noisy | +6.2 [+4.6, +7.8] | +5.9 [+4.3, +7.7] | +1.8 [+1.2, +2.5] | +0.7 [-0.2, +1.8] | +3.7 [+3.0, +4.4] |
| mod - tf | +2.1 [+0.4, +3.8] | +1.6 [+0.1, +3.1] | +1.5 [+0.5, +2.7] | +0.1 [-0.9, +1.0] | +1.4 [+0.6, +2.1] |
| mod_long - tf | +0.8 [-0.6, +2.1] | +1.7 [+0.5, +3.1] | +0.8 [-0.0, +1.6] | -0.3 [-1.1, +0.4] | +0.8 [+0.2, +1.3] |

Decoder behaviour: share of outputs that needed temperature fallback, that are still repetitive after it (compression ratio > 2.4), or that were dropped as no-speech; mean insertions per utterance

| Condition | Fallback (%) | Still repetitive (%) | No-speech (%) | Insertions / utt |
|---|---|---|---|---|
| clean | 0.0 | 0.0 | 0.0 | 0.13 |
| noisy | 3.9 | 0.0 | 0.5 | 0.50 |
| tf | 4.9 | 0.0 | 0.2 | 0.51 |
| mod | 6.0 | 0.0 | 0.1 | 0.43 |
| mod_long | 4.5 | 0.0 | 0.0 | 0.47 |
