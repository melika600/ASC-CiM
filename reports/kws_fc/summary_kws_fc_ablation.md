# Sweep `kws_fc_ablation`

Model kws_fc, 1 seed(s) [0], 10 fine-tune epoch(s). Accuracy in %, mean ± std across seeds of the per-seed chip mean; chip std = chip-to-chip std after fine-tuning (pp). 'Before' = no fine-tuning, with calibrated clips (no-retraining robustness). Clip ratio = largest end / start clip over layers. Weight scale = w_absmax / max|W| per layer (L1/L2/...).

| Scheme | Point | Float | Before | After | Drop before (pp) | Drop after (pp) | Chip std (pp) | Val after | Clamped cells | At clip | Clip ratio | Weight scale | SUSPECT before | SUSPECT after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | b_out2_ema_percentile_max | 81.37 | 17.40 | 15.77 | 63.97 | 65.60 | – | 17.39 | 0.0000 | 0.0029 | 40.85 | 1.000/1.000/1.000 | no | SUSPECT: seed 0: L1: clip grew 9.4x during fine-tuning (limit 3x); seed 0: L2: clip grew 17.3x during fine-tuning (limit 3x); seed 0: L3: clip grew 40.9x during fine-tuning (limit 3x) |
| A | b_out2_ema_mse_max | 81.37 | 52.39 | 60.12 | 28.98 | 21.25 | – | 62.27 | 0.0000 | 0.2765 | 0.9595 | 1.000/1.000/1.000 | no | no |
| A | b_out2_ema_mse_mse | 81.37 | 52.68 | 59.96 | 28.69 | 21.41 | – | 63.44 | 0.0000 | 0.2705 | 0.967 | 0.463/0.626/0.751 | no | no |
| A | b_w1_ema_percentile_max | 81.37 | 8.55 | 54.66 | 72.82 | 26.71 | – | 58.13 | 0.0000 | 0.0042 | 1.718 | 1.000/1.000/1.000 | no | no |
| A | b_w1_ema_mse_max | 81.37 | 8.43 | 56.79 | 72.94 | 24.58 | – | 58.67 | 0.0000 | 0.0014 | 1.643 | 1.000/1.000/1.000 | no | no |
| A | b_w1_ema_mse_mse | 81.37 | 53.82 | 76.65 | 27.55 | 4.72 | – | 80.00 | 0.0000 | 0.0011 | 1.489 | 0.175/0.319/0.434 | no | no |
| A | sigma0.2_ema_percentile_max | 81.37 | 23.41 | 47.14 | 57.96 | 34.23 | 0.8716 | 48.93 | 0.2545 | 0.0048 | 1.281 | 1.000/1.000/1.000 | no | no |
| A | sigma0.2_ema_mse_max | 81.37 | 23.64 | 46.98 | 57.73 | 34.39 | 0.9405 | 48.90 | 0.2546 | 0.0022 | 1.313 | 1.000/1.000/1.000 | no | no |
| A | sigma0.2_ema_mse_mse | 81.37 | 55.44 | 67.09 | 25.93 | 14.28 | 1.174 | 69.97 | 0.2183 | 0.0015 | 1.222 | 0.472/0.626/0.770 | no | no |
| B | b_out2_ema_percentile_max | 81.37 | 15.34 | 8.94 | 66.03 | 72.43 | – | 9.22 | 0.0000 | 0.0027 | 91.22 | 1.000/1.000/1.000 | no | SUSPECT: seed 0: L1: clip grew 10.9x during fine-tuning (limit 3x); seed 0: L2: clip grew 25.8x during fine-tuning (limit 3x); seed 0: L3: clip grew 91.2x during fine-tuning (limit 3x) |
| B | b_out2_ema_mse_max | 81.37 | 38.71 | 57.77 | 42.66 | 23.60 | – | 59.48 | 0.0000 | 0.2804 | 0.9975 | 1.000/1.000/1.000 | no | no |
| B | b_out2_ema_mse_mse | 81.37 | 51.39 | 58.57 | 29.98 | 22.80 | – | 62.41 | 0.0000 | 0.2885 | 0.9953 | 0.347/0.491/0.626 | no | no |
| B | b_w1_ema_percentile_max | 81.37 | 27.71 | 64.99 | 53.66 | 16.38 | – | 66.93 | 0.0000 | 0.0048 | 1.035 | 1.000/1.000/1.000 | no | no |
| B | b_w1_ema_mse_max | 81.37 | 27.83 | 63.93 | 53.54 | 17.44 | – | 66.46 | 0.0000 | 0.0024 | 1.035 | 1.000/1.000/1.000 | no | no |
| B | b_w1_ema_mse_mse | 81.37 | 24.74 | 71.82 | 56.63 | 9.55 | – | 74.98 | 0.0000 | 0.0014 | 1.675 | 0.108/0.213/0.328 | no | no |
| B | sigma0.2_ema_percentile_max | 81.37 | 13.25 | 23.75 | 68.12 | 57.62 | 4.242 | 23.85 | 0.0204 | 0.0082 | 1.004 | 1.000/1.000/1.000 | no | no |
| B | sigma0.2_ema_mse_max | 81.37 | 13.23 | 23.71 | 68.14 | 57.66 | 4.228 | 23.86 | 0.0204 | 0.0027 | 0.9911 | 1.000/1.000/1.000 | no | no |
| B | sigma0.2_ema_mse_mse | 81.37 | 38.20 | 55.23 | 43.17 | 26.14 | 4.135 | 57.18 | 0.0554 | 0.0017 | 1.026 | 0.328/0.501/0.616 | no | no |
