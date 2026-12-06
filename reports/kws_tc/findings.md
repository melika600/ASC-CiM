# Findings: sweep `kws_tc_full`

Test accuracy in %, 3 seed(s), 10 fine-tune epoch(s). Mean ± std across seeds of the per-seed chip mean. "Before" = no fine-tuning. One effect varies; the others are at the default point.

- Float: 91.94
- Default point (b_out 8, b_in 5, b_w 3, σ 0 %), Scheme A: before 88.41 ± 1.09, after 91.17 ± 0.18 (0.76 pp below float)
- Default point (b_out 8, b_in 5, b_w 3, σ 0 %), Scheme B: before 78.61 ± 3.57, after 89.80 ± 0.59 (2.14 pp below float)
- Cell noise: the 20 windows of an inference share one noise instance per chip (the programmed conductances are the same for every window), in training and in evaluation.

"Within 1 pp": after-fine-tune mean >= the scheme's default-point mean − 1 pp, for that setting and every easier swept setting.

## b_out

| b_out | A before | A after | A chip std (pp) | A − default (pp) | B before | B after | B chip std (pp) | B − default (pp) | A − B after (pp) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 52.00 ± 2.98 | 76.62 ± 1.99 | – | -14.55 | 38.60 ± 4.20 | 73.91 ± 1.38 | – | -15.89 | +2.71 |
| 3 | 82.43 ± 1.09 | 88.51 ± 0.63 | – | -2.67 | 68.34 ± 3.11 | 87.33 ± 0.78 | – | -2.47 | +1.18 |
| 4 | 86.86 ± 1.16 | 90.43 ± 0.25 | – | -0.74 | 76.26 ± 3.27 | 88.88 ± 0.64 | – | -0.91 | +1.55 |
| 5 | 88.09 ± 0.95 | 90.91 ± 0.31 | – | -0.27 | 77.98 ± 3.21 | 89.89 ± 0.92 | – | +0.10 | +1.02 |
| 6 | 88.42 ± 1.11 | 91.17 ± 0.55 | – | -0.01 | 78.47 ± 3.58 | 89.72 ± 0.20 | – | -0.07 | +1.45 |
| 8 | 88.41 ± 1.09 | 91.17 ± 0.18 | – | +0.00 | 78.61 ± 3.57 | 89.80 ± 0.59 | – | +0.00 | +1.38 |

- Smallest b_out within 1 pp of the default point: Scheme A: 4 (gap to default 0.74 pp, 2× seed std 0.50 pp: gap larger than 2× seed std); Scheme B: 4 (gap to default 0.91 pp, 2× seed std 1.28 pp: gap not larger than 2× seed std)
- Precision chain: b_out ≥ 4 (A) / 4 (B) within 1 pp → required readout ENOB for KWS-TC
- A − B after fine-tune: from +1.02 pp (at 5) to +2.71 pp (at 2)

## b_in

| b_in | A before | A after | A chip std (pp) | A − default (pp) | B before | B after | B chip std (pp) | B − default (pp) | A − B after (pp) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 24.87 ± 1.76 | 48.10 ± 0.67 | – | -43.07 | 22.30 ± 3.67 | 47.75 ± 0.70 | – | -42.04 | +0.35 |
| 3 | 78.60 ± 0.23 | 88.28 ± 0.16 | – | -2.89 | 69.19 ± 3.32 | 87.14 ± 0.55 | – | -2.65 | +1.14 |
| 4 | 88.13 ± 1.11 | 90.70 ± 0.08 | – | -0.48 | 77.74 ± 3.56 | 90.12 ± 0.67 | – | +0.33 | +0.57 |
| 5 | 88.41 ± 1.09 | 91.17 ± 0.18 | – | +0.00 | 78.61 ± 3.57 | 89.80 ± 0.59 | – | +0.00 | +1.38 |

- Smallest b_in within 1 pp of the default point: Scheme A: 4 (gap to default 0.48 pp, 2× seed std 0.16 pp: gap larger than 2× seed std); Scheme B: 4 (gap to default -0.33 pp, 2× seed std 1.35 pp: gap not larger than 2× seed std)
- A − B after fine-tune: from +0.35 pp (at 2) to +1.38 pp (at 5)

## b_w

| b_w | A before | A after | A chip std (pp) | A − default (pp) | B before | B after | B chip std (pp) | B − default (pp) | A − B after (pp) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 47.27 ± 7.63 | 86.19 ± 0.44 | – | -4.98 | 14.89 ± 3.22 | 78.89 ± 0.57 | – | -10.91 | +7.30 |
| 2 | 78.59 ± 3.58 | 90.36 ± 0.27 | – | -0.81 | 47.20 ± 7.73 | 86.18 ± 0.89 | – | -3.61 | +4.18 |
| 3 | 88.41 ± 1.09 | 91.17 ± 0.18 | – | +0.00 | 78.61 ± 3.57 | 89.80 ± 0.59 | – | +0.00 | +1.38 |

- Smallest b_w within 1 pp of the default point: Scheme A: 2 (gap to default 0.81 pp, 2× seed std 0.53 pp: gap larger than 2× seed std); Scheme B: 3 (the default point itself)
- A − B after fine-tune: from +1.38 pp (at 3) to +7.30 pp (at 1)

## sigma

| sigma | A before | A after | A chip std (pp) | A − default (pp) | B before | B after | B chip std (pp) | B − default (pp) | A − B after (pp) |
|---|---|---|---|---|---|---|---|---|---|
| 0 % | 88.41 ± 1.09 | 91.17 ± 0.18 | – | +0.00 | 78.61 ± 3.57 | 89.80 ± 0.59 | – | +0.00 | +1.38 |
| 2 % | 87.13 ± 1.01 | 90.57 ± 0.20 | 0.25 | -0.60 | 76.19 ± 3.26 | 89.17 ± 0.60 | 0.37 | -0.63 | +1.40 |
| 5 % | 79.82 ± 2.87 | 88.08 ± 0.41 | 0.71 | -3.09 | 62.82 ± 3.00 | 83.93 ± 0.33 | 1.29 | -5.86 | +4.15 |
| 10 % | 56.63 ± 5.54 | 79.46 ± 1.68 | 2.02 | -11.72 | 32.46 ± 1.31 | 62.47 ± 3.66 | 4.66 | -27.33 | +16.99 |
| 20 % | 21.19 ± 3.46 | 43.87 ± 4.00 | 6.31 | -47.30 | 11.70 ± 0.26 | 20.26 ± 0.49 | 4.80 | -69.54 | +23.61 |

- Largest sigma within 1 pp of the default point: Scheme A: 2 % (gap to default 0.60 pp, 2× seed std 0.39 pp: gap larger than 2× seed std); Scheme B: 2 % (gap to default 0.63 pp, 2× seed std 1.19 pp: gap not larger than 2× seed std)
- A − B after fine-tune: from +1.38 pp (at 0 %) to +23.61 pp (at 20 %)

## KWS-TC vs KWS-FC

Within 1 pp of each model's own default point, after fine-tune (same rule as above). Tiles at the project tile size; passes per inference from `configs/workloads.yaml`.

| Model | Scheme | Float | Default point, after | Drop below float (pp) | Smallest b_out within 1 pp | Smallest b_in within 1 pp | Smallest b_w within 1 pp | Largest sigma within 1 pp | Tiles | Passes per inference |
|---|---|---|---|---|---|---|---|---|---|---|
| KWS-TC | A | 91.94 | 91.17 ± 0.18 | 0.76 | 4 | 4 | 2 | 2 % | 5 | 20 |
| KWS-TC | B | 91.94 | 89.80 ± 0.59 | 2.14 | 4 | 4 | 3 | 2 % | 4 | 20 |
| KWS-FC | A | 81.05 | 80.76 ± 0.08 | 0.29 | 6 | 4 | 2 | 2 % | 12 | 1 |
| KWS-FC | B | 81.05 | 80.04 ± 0.36 | 1.01 | 5 | 4 | 3 | 2 % | 6 | 1 |

## SUSPECT rows

- none

## Sources

- `runs/20261201-205253_kws_tc_full_summary_591e`: 90 runs, git commit(s) 794289e, one commit and clean tree: yes
- `runs/20261123-041116_kws_fc_full_summary_f6d7`: 90 runs, git commit(s) 58e7f0d, one commit and clean tree: yes
