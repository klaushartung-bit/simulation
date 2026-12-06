# Log-scale representations: results

Representation = frequency axis - amplitude - modulation axis. lin-pow-none is the TF baseline and lin-pow-lin the modulation model of the main experiment; the other six were trained with identical settings (2000 steps, seed 0). Test set: the same 1500 mixtures (10 noises x 5 SNRs x 30, 6 s) as results/metrics.csv.

## Trained models (means over 1500 mixtures)

| Representation | SI-SDR (dB) | PESQ | ESTOI | Oracle SI-SDR (dB), unbounded | Params (M) | Tokens / s | Train time (s) |
|---|---|---|---|---|---|---|---|
| noisy | 5.00 | 1.954 | 0.740 | | | | |
| lin-pow-none | 13.01 | 2.345 | 0.756 | 21.6 | 0.86 | 125 | 2237 |
| lin-pow-lin | 13.40 | 2.414 | 0.751 | 19.8 | 1.93 | 15.6 | 369 |
| erb-pow-lin | 13.45 | 2.367 | 0.753 | 19.5 | 1.05 | 15.6 | 216 |
| erb-pow-log | 13.83 | 2.481 | 0.759 | 17.8 | 0.92 | 15.6 | 315 |
| erb-log-none | 12.22 | 2.339 | 0.753 | 20.8 | 0.81 | 125 | 2160 |
| lin-log-lin | 10.58 | 2.270 | 0.739 | -17.6 | 1.93 | 15.6 | 395 |
| erb-log-lin | 10.55 | 2.272 | 0.744 | -12.7 | 1.05 | 15.6 | 274 |
| erb-log-log | 10.54 | 2.276 | 0.747 | -9.1 | 0.92 | 15.6 | 322 |

Oracle column: results/oracles.csv (500 mixtures, 10 per cell, different draw from the 1500). Paired differences with confidence intervals: results/stats.md. Train times were measured on a shared 4-thread CPU; some runs overlapped with other jobs, so treat differences below ~20 % as noise.

## Oracles for all 12 representations (500 mixtures, no training)

Ideal magnitude in the representation + the noisy phase in that representation (unbounded mask).

| Representation | SI-SDR (dB) | PESQ | ESTOI |
|---|---|---|---|
| noisy | 5.0 | 1.94 | 0.740 |
| lin-pow-none | 21.6 | 3.95 | 0.958 |
| lin-pow-lin | 19.8 | 3.23 | 0.878 |
| lin-pow-log | 18.0 | 2.83 | 0.818 |
| lin-log-none | 21.6 | 3.95 | 0.958 |
| lin-log-lin | -17.6 | 1.68 | 0.764 |
| lin-log-log | -13.4 | 1.65 | 0.734 |
| erb-pow-none | 20.8 | 3.84 | 0.956 |
| erb-pow-lin | 19.5 | 3.18 | 0.873 |
| erb-pow-log | 17.8 | 2.83 | 0.812 |
| erb-log-none | 20.8 | 3.84 | 0.956 |
| erb-log-lin | -12.7 | 1.70 | 0.763 |
| erb-log-log | -9.1 | 1.68 | 0.744 |

The log-amplitude rows with a modulation axis are not ceilings: the noisy modulation phase of log energy differs strongly from the clean one, the reconstructed log energy overshoots by up to ~50 nats, and exp() turns this into spikes that hold most of the output energy. With the mask clipped to the range the networks can output ([0, 2]) the oracle is still near 0 dB, below the noisy input, while the trained networks reach ~10.5 dB with the same mask family. See oracle_bounded.txt (oracle_bounded.py).
