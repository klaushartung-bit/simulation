### si_sdr

| Condition | -5 dB | +0 dB | +5 dB | +10 dB | +15 dB | Mean |
|---|---|---|---|---|---|---|
| Noisy input | -5.0 | 0.0 | 5.0 | 10.0 | 15.0 | 5.0 |
| Oracle: clean STFT magnitude + noisy phase | 14.8 | 18.4 | 21.9 | 25.0 | 28.2 | 21.6 |
| Oracle: ideal modulation mask | 13.0 | 16.6 | 20.0 | 23.1 | 26.3 | 19.8 |
| Transformer, TF domain | 6.1 | 10.2 | 13.6 | 16.3 | 18.8 | 13.0 |
| Transformer, modulation domain | 6.9 | 10.6 | 13.9 | 16.7 | 18.9 | 13.4 |
| Transformer, modulation domain (4x steps) | 7.7 | 11.7 | 14.9 | 17.7 | 20.1 | 14.4 |

### pesq

| Condition | -5 dB | +0 dB | +5 dB | +10 dB | +15 dB | Mean |
|---|---|---|---|---|---|---|
| Noisy input | 1.30 | 1.55 | 1.87 | 2.27 | 2.79 | 1.95 |
| Oracle: clean STFT magnitude + noisy phase | 3.40 | 3.74 | 4.03 | 4.22 | 4.38 | 3.96 |
| Oracle: ideal modulation mask | 2.47 | 2.86 | 3.27 | 3.63 | 3.96 | 3.24 |
| Transformer, TF domain | 1.58 | 1.91 | 2.30 | 2.72 | 3.22 | 2.35 |
| Transformer, modulation domain | 1.64 | 1.99 | 2.38 | 2.80 | 3.26 | 2.41 |
| Transformer, modulation domain (4x steps) | 1.70 | 2.07 | 2.48 | 2.90 | 3.34 | 2.50 |

### estoi

| Condition | -5 dB | +0 dB | +5 dB | +10 dB | +15 dB | Mean |
|---|---|---|---|---|---|---|
| Noisy input | 0.54 | 0.66 | 0.76 | 0.84 | 0.90 | 0.74 |
| Oracle: clean STFT magnitude + noisy phase | 0.93 | 0.95 | 0.96 | 0.97 | 0.98 | 0.96 |
| Oracle: ideal modulation mask | 0.78 | 0.84 | 0.88 | 0.93 | 0.95 | 0.88 |
| Transformer, TF domain | 0.57 | 0.69 | 0.77 | 0.85 | 0.90 | 0.76 |
| Transformer, modulation domain | 0.57 | 0.68 | 0.77 | 0.85 | 0.89 | 0.75 |
| Transformer, modulation domain (4x steps) | 0.58 | 0.70 | 0.78 | 0.86 | 0.90 | 0.76 |

### delta_per_noise

| Noise type | Oracle: clean STFT magnitude + noisy phase | Oracle: ideal modulation mask | Transformer, TF domain | Transformer, modulation domain | Transformer, modulation domain (4x steps) |
|---|---|---|---|---|---|
| Babble (8 talkers) | +9.5 | +7.3 | -1.3 | -0.5 | +0.1 |
| Cafeteria | +11.5 | +9.4 | +2.1 | +3.5 | +4.3 |
| Street traffic | +14.2 | +12.5 | +7.2 | +7.6 | +8.4 |
| Metro | +14.6 | +12.6 | +6.1 | +7.1 | +7.8 |
| Kitchen | +20.3 | +18.6 | +11.0 | +10.9 | +12.2 |
| Washing machine | +26.0 | +25.0 | +16.4 | +16.1 | +18.0 |
| Office | +22.5 | +20.8 | +14.5 | +13.8 | +15.0 |
| Bus | +20.3 | +18.6 | +12.0 | +12.1 | +13.2 |
| Train station | +11.8 | +9.8 | +4.3 | +5.0 | +6.0 |
| Town square | +15.7 | +13.7 | +7.9 | +8.5 | +9.3 |

