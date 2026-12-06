### si_sdr

| Condition | -5 dB | +0 dB | +5 dB | +10 dB | +15 dB | Mean |
|---|---|---|---|---|---|---|
| Noisy input | -5.0 | -0.0 | 5.0 | 10.0 | 15.0 | 5.0 |
| Oracle: clean STFT magnitude + noisy phase | 12.5 | 15.7 | 19.3 | 22.7 | 26.4 | 19.3 |
| Oracle: ideal modulation mask | 10.7 | 13.9 | 17.4 | 20.7 | 24.4 | 17.4 |
| Transformer, TF domain | 3.7 | 7.2 | 10.6 | 13.5 | 16.1 | 10.2 |
| Transformer, modulation domain | 4.9 | 8.3 | 11.4 | 14.2 | 16.6 | 11.1 |
| Transformer, modulation domain (4x steps) | 6.0 | 9.4 | 12.7 | 15.6 | 18.2 | 12.4 |

### pesq

| Condition | -5 dB | +0 dB | +5 dB | +10 dB | +15 dB | Mean |
|---|---|---|---|---|---|---|
| Noisy input | 1.26 | 1.35 | 1.57 | 1.84 | 2.23 | 1.65 |
| Oracle: clean STFT magnitude + noisy phase | 3.18 | 3.53 | 3.89 | 4.13 | 4.30 | 3.81 |
| Oracle: ideal modulation mask | 2.17 | 2.48 | 2.89 | 3.27 | 3.67 | 2.90 |
| Transformer, TF domain | 1.45 | 1.62 | 1.95 | 2.33 | 2.80 | 2.03 |
| Transformer, modulation domain | 1.50 | 1.71 | 2.06 | 2.44 | 2.85 | 2.11 |
| Transformer, modulation domain (4x steps) | 1.57 | 1.81 | 2.19 | 2.60 | 3.02 | 2.24 |

### estoi

| Condition | -5 dB | +0 dB | +5 dB | +10 dB | +15 dB | Mean |
|---|---|---|---|---|---|---|
| Noisy input | 0.45 | 0.56 | 0.67 | 0.77 | 0.85 | 0.66 |
| Oracle: clean STFT magnitude + noisy phase | 0.92 | 0.93 | 0.95 | 0.97 | 0.97 | 0.95 |
| Oracle: ideal modulation mask | 0.73 | 0.79 | 0.84 | 0.89 | 0.92 | 0.84 |
| Transformer, TF domain | 0.47 | 0.59 | 0.70 | 0.79 | 0.86 | 0.68 |
| Transformer, modulation domain | 0.48 | 0.59 | 0.70 | 0.79 | 0.85 | 0.68 |
| Transformer, modulation domain (4x steps) | 0.50 | 0.61 | 0.72 | 0.81 | 0.86 | 0.70 |

### delta_per_noise

| Noise type | Oracle: clean STFT magnitude + noisy phase | Oracle: ideal modulation mask | Transformer, TF domain | Transformer, modulation domain | Transformer, modulation domain (4x steps) |
|---|---|---|---|---|---|
| White | +12.3 | +10.4 | +6.5 | +5.7 | +7.1 |
| Pink | +10.9 | +8.8 | +3.9 | +4.3 | +5.4 |
| Speech-shaped, 4 Hz AM | +9.4 | +7.0 | +0.5 | +1.6 | +3.3 |
| Babble (8 talkers) | +9.6 | +7.3 | -1.7 | -0.2 | +0.2 |
| Cafeteria (DEMAND) | +11.3 | +9.1 | +1.5 | +3.7 | +4.4 |
| Street traffic (DEMAND) | +14.2 | +12.5 | +6.0 | +7.0 | +8.1 |
| Metro (DEMAND) | +14.8 | +12.7 | +5.2 | +6.8 | +7.8 |
| Kitchen (DEMAND) | +20.2 | +18.5 | +10.2 | +10.5 | +12.3 |
| Washing machine (DEMAND) | +26.4 | +25.5 | +14.9 | +15.1 | +17.7 |

