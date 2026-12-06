# Findings: sweep `kws_fc_full`

Test accuracy in %, 3 seed(s), 10 fine-tune epoch(s). Mean ± std across seeds of the per-seed chip mean. "Before" = no fine-tuning. One effect varies; the others are at the default point.

- Float: 81.05
- Default point (b_out 8, b_in 5, b_w 3, σ 0 %), Scheme A: before 79.65 ± 0.22, after 80.76 ± 0.08 (0.29 pp below float)
- Default point (b_out 8, b_in 5, b_w 3, σ 0 %), Scheme B: before 76.87 ± 0.49, after 80.04 ± 0.36 (1.01 pp below float)

"Within 1 pp": after-fine-tune mean >= the scheme's default-point mean − 1 pp, for that setting and every easier swept setting.

## b_out

| b_out | A before | A after | A chip std (pp) | A − default (pp) | B before | B after | B chip std (pp) | B − default (pp) | A − B after (pp) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 53.37 ± 0.87 | 59.62 ± 0.49 | – | -21.14 | 51.74 ± 0.90 | 58.86 ± 0.27 | – | -21.18 | +0.76 |
| 3 | 70.74 ± 0.33 | 72.61 ± 0.28 | – | -8.15 | 69.13 ± 0.72 | 72.17 ± 0.86 | – | -7.87 | +0.44 |
| 4 | 76.86 ± 0.19 | 77.92 ± 0.02 | – | -2.84 | 74.68 ± 0.68 | 77.33 ± 0.25 | – | -2.71 | +0.59 |
| 5 | 78.75 ± 0.04 | 79.52 ± 0.23 | – | -1.23 | 76.36 ± 1.01 | 79.07 ± 0.69 | – | -0.97 | +0.45 |
| 6 | 79.82 ± 0.49 | 80.67 ± 0.07 | – | -0.08 | 76.86 ± 0.26 | 79.71 ± 0.40 | – | -0.33 | +0.96 |
| 8 | 79.65 ± 0.22 | 80.76 ± 0.08 | – | +0.00 | 76.87 ± 0.49 | 80.04 ± 0.36 | – | +0.00 | +0.72 |

- Smallest b_out within 1 pp of the default point: Scheme A: 6 (gap to default 0.08 pp, 2× seed std 0.15 pp: gap not larger than 2× seed std); Scheme B: 5 (gap to default 0.97 pp, 2× seed std 1.37 pp: gap not larger than 2× seed std)
- Precision chain: b_out ≥ 6 (A) / 5 (B) within 1 pp → required readout ENOB for KWS-FC
- A − B after fine-tune: from +0.44 pp (at 3) to +0.96 pp (at 6)

## b_in

| b_in | A before | A after | A chip std (pp) | A − default (pp) | B before | B after | B chip std (pp) | B − default (pp) | A − B after (pp) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 26.81 ± 0.74 | 48.53 ± 0.64 | – | -32.23 | 25.37 ± 1.19 | 47.90 ± 0.59 | – | -32.14 | +0.63 |
| 3 | 76.86 ± 0.26 | 78.74 ± 0.31 | – | -2.02 | 74.70 ± 0.22 | 78.17 ± 0.13 | – | -1.87 | +0.57 |
| 4 | 79.29 ± 0.26 | 80.33 ± 0.11 | – | -0.43 | 76.78 ± 0.23 | 79.74 ± 0.17 | – | -0.30 | +0.59 |
| 5 | 79.65 ± 0.22 | 80.76 ± 0.08 | – | +0.00 | 76.87 ± 0.49 | 80.04 ± 0.36 | – | +0.00 | +0.72 |

- Smallest b_in within 1 pp of the default point: Scheme A: 4 (gap to default 0.43 pp, 2× seed std 0.23 pp: gap larger than 2× seed std); Scheme B: 4 (gap to default 0.30 pp, 2× seed std 0.33 pp: gap not larger than 2× seed std)
- A − B after fine-tune: from +0.57 pp (at 3) to +0.72 pp (at 5)

## b_w

| b_w | A before | A after | A chip std (pp) | A − default (pp) | B before | B after | B chip std (pp) | B − default (pp) | A − B after (pp) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 52.68 ± 1.07 | 76.68 ± 0.58 | – | -4.08 | 23.88 ± 1.38 | 71.82 ± 0.35 | – | -8.22 | +4.86 |
| 2 | 76.87 ± 0.49 | 79.97 ± 0.42 | – | -0.79 | 52.68 ± 1.07 | 76.18 ± 0.53 | – | -3.87 | +3.79 |
| 3 | 79.65 ± 0.22 | 80.76 ± 0.08 | – | +0.00 | 76.87 ± 0.49 | 80.04 ± 0.36 | – | +0.00 | +0.72 |

- Smallest b_w within 1 pp of the default point: Scheme A: 2 (gap to default 0.79 pp, 2× seed std 0.84 pp: gap not larger than 2× seed std); Scheme B: 3 (the default point itself)
- A − B after fine-tune: from +0.72 pp (at 3) to +4.86 pp (at 1)

## sigma

| sigma | A before | A after | A chip std (pp) | A − default (pp) | B before | B after | B chip std (pp) | B − default (pp) | A − B after (pp) |
|---|---|---|---|---|---|---|---|---|---|
| 0 % | 79.65 ± 0.22 | 80.76 ± 0.08 | – | +0.00 | 76.87 ± 0.49 | 80.04 ± 0.36 | – | +0.00 | +0.72 |
| 2 % | 79.53 ± 0.21 | 80.66 ± 0.17 | 0.14 | -0.09 | 76.62 ± 0.42 | 79.55 ± 0.38 | 0.18 | -0.49 | +1.12 |
| 5 % | 78.52 ± 0.15 | 79.59 ± 0.28 | 0.31 | -1.17 | 74.47 ± 0.31 | 78.30 ± 0.27 | 0.40 | -1.74 | +1.29 |
| 10 % | 74.19 ± 0.46 | 76.70 ± 0.46 | 0.59 | -4.05 | 65.67 ± 0.48 | 73.25 ± 0.07 | 1.04 | -6.79 | +3.45 |
| 20 % | 54.10 ± 1.16 | 67.06 ± 0.12 | 1.34 | -13.69 | 38.08 ± 0.27 | 54.88 ± 0.35 | 3.06 | -25.16 | +12.18 |

- Largest sigma within 1 pp of the default point: Scheme A: 2 % (gap to default 0.09 pp, 2× seed std 0.34 pp: gap not larger than 2× seed std); Scheme B: 2 % (gap to default 0.49 pp, 2× seed std 0.75 pp: gap not larger than 2× seed std)
- A − B after fine-tune: from +0.72 pp (at 0 %) to +12.18 pp (at 20 %)

## Ablation: clip rule and weight scale

Variants are (clip mode, weight range). 1 seed(s), float 81.37. Test accuracy in %, before / after fine-tune. The other effects are at the default point.

| Point | Scheme | (ema_percentile, max) before | (ema_percentile, max) after | (ema_mse, max) before | (ema_mse, max) after | (ema_mse, mse) before | (ema_mse, mse) after |
|---|---|---|---|---|---|---|---|
| b_out 2 | A | 17.40 | 15.77 (SUSPECT) | 52.39 | 60.12 | 52.68 | 59.96 |
| b_w 1 | A | 8.55 | 54.66 | 8.43 | 56.79 | 53.82 | 76.65 |
| sigma 20 % | A | 23.41 | 47.14 | 23.64 | 46.98 | 55.44 | 67.09 |
| b_out 2 | B | 15.34 | 8.94 (SUSPECT) | 38.71 | 57.77 | 51.39 | 58.57 |
| b_w 1 | B | 27.71 | 64.99 | 27.83 | 63.93 | 24.74 | 71.82 |
| sigma 20 % | B | 13.25 | 23.75 | 13.23 | 23.71 | 38.20 | 55.23 |

## SUSPECT rows

- Ablation, Scheme A, b_out2_ema_percentile_max, after fine-tune: seed 0: L1: clip grew 9.4x during fine-tuning (limit 3x); seed 0: L2: clip grew 17.3x during fine-tuning (limit 3x); seed 0: L3: clip grew 40.9x during fine-tuning (limit 3x)
- Ablation, Scheme B, b_out2_ema_percentile_max, after fine-tune: seed 0: L1: clip grew 10.9x during fine-tuning (limit 3x); seed 0: L2: clip grew 25.8x during fine-tuning (limit 3x); seed 0: L3: clip grew 91.2x during fine-tuning (limit 3x)

## Sources

- `runs/20261123-041116_kws_fc_full_summary_f6d7`: 90 runs, git commit(s) 58e7f0d, one commit and clean tree: yes
- `runs/20261123-042101_kws_fc_ablation_summary_5f2d`: 18 runs, git commit(s) 58e7f0d, one commit and clean tree: yes
