# Findings: AE-256S

Metric: AUC, mean over machine IDs 01–04 (ToyCar dev test set). "Below float" is measured against the variant's own float model. Figure: `ae_sigma.png`.

## Float models

- AE-256S with BatchNorm (folded), 3 seeds: AUC 0.8201 ± 0.0050, pAUC 0.6606 ± 0.0032. AE-640 float: 0.8405 ± 0.0021.
- AE-256S without BatchNorm, seed 0: AUC 0.8391, pAUC 0.6913 (`20261203-051824_ae_256s_float_nobn_s0_03fc`).

## Variants at the default point (seed 0)

Default point: b_out 8, b_in 5, b_w 3, σ 0. AUC (mean over machine IDs) and the drop below the variant's own float model. "Stored flags": the SUSPECT flags in the run's metrics. "Rule (e)": the flat-loss rule applied here to the stored training-loss history (the rule was added after these runs).

| Variant | Scheme | Float | AUC | Below float | Stored flags | Rule (e) |
|---|---|---|---|---|---|---|
| BN-folded, no fine-tune | A | 0.8170 | 0.6202 | 0.1968 | – | – |
| BN-folded, no fine-tune | B | 0.8170 | 0.6599 | 0.1571 | – | – |
| BN-folded, CLE, no fine-tune | A | 0.8170 | 0.6114 | 0.2055 | – | – |
| BN-folded, CLE, no fine-tune | B | 0.8170 | 0.5220 | 0.2949 | – | – |
| BN-free, no fine-tune | A | 0.8391 | 0.6944 | 0.1447 | – | – |
| BN-free, no fine-tune | B | 0.8391 | 0.6091 | 0.2300 | – | – |
| BN-free, CLE, no fine-tune | A | 0.8391 | 0.7093 | 0.1298 | – | – |
| BN-free, CLE, no fine-tune | B | 0.8391 | 0.6392 | 0.1999 | – | – |
| BN-folded, 10 fine-tune epochs on 10 % of the vectors (1e-4 cosine) | A | 0.8170 | 0.7197 | 0.0972 | – | – |
| BN-folded, 10 fine-tune epochs on 10 % of the vectors (1e-4 cosine) | B | 0.8170 | 0.7099 | 0.1071 | – | – |
| BN-folded, 10 full fine-tune epochs (1e-4 cosine) | A | 0.8170 | 0.7723 | 0.0446 | L2: clip grew 5.9x during fine-tuning (limit 3x) | – |
| BN-folded, 10 full fine-tune epochs (1e-4 cosine) | B | 0.8170 | 0.7813 | 0.0356 | – | – |
| BN-free, QAT 100 epochs (1e-3 constant) | A | 0.8391 | 0.6882 | 0.1509 | L3: clip grew 5.9x during fine-tuning (limit 3x) | – |
| BN-free, QAT 100 epochs (1e-3 constant) | B | 0.8391 | 0.6553 | 0.1838 | – | collapsed: training loss flat at the input variance (|loss - 1| < 0.01) for 100 consecutive epochs |
| BN-free, 10 full fine-tune epochs (1e-4 cosine) | A | 0.8391 | 0.7352 | 0.1039 | L3: clip grew 5.0x during fine-tuning (limit 3x); L4: clip grew 3.2x during fine-tuning (limit 3x) | – |
| BN-free, 10 full fine-tune epochs (1e-4 cosine) | B | 0.8391 | 0.6520 | 0.1871 | – | collapsed: training loss flat at the input variance (|loss - 1| < 0.01) for 9 consecutive epochs |
| BN-free, CLE, 10 full fine-tune epochs (1e-4 cosine) | A | 0.8391 | 0.7494 | 0.0897 | L4: clip grew 3.2x during fine-tuning (limit 3x); L5: clip grew 5.3x during fine-tuning (limit 3x) | – |
| BN-free, CLE, 10 full fine-tune epochs (1e-4 cosine) | B | 0.8391 | 0.7611 | 0.0780 | L3: clip grew 3.4x during fine-tuning (limit 3x); L4: clip grew 13.5x during fine-tuning (limit 3x); L5: clip grew 16.5x during fine-tuning (limit 3x) | – |

## Reduced set

BN-folded float checkpoints, 10 full fine-tune epochs (Adam, cosine 1e-4 → 1e-6, batch 512), 2 seeds. Mean ± std across seeds of the per-seed chip mean; noisy points are evaluated on 5 fixed chips. "Chip std": std over the chips, mean over seeds.

| Scheme | Point | Float | Before fine-tune | After fine-tune | Below float | pAUC after | Val loss after | Chip std | SUSPECT |
|---|---|---|---|---|---|---|---|---|---|
| A | default | 0.8214 | 0.6085 ± 0.0165 | 0.7764 ± 0.0058 | 0.0450 | 0.6077 ± 0.0227 | 0.511 | – | SUSPECT: seed 0: L2: clip grew 5.9x during fine-tuning (limit 3x); seed 1: L2: clip grew 3.9x during fine-tuning (limit 3x) |
| A | sigma0.02 | 0.8214 | 0.6494 ± 0.0096 | 0.7377 ± 0.0423 | 0.0837 | 0.6027 ± 0.0143 | 0.686 | 0.0266 | – |
| A | sigma0.05 | 0.8214 | 0.6437 ± 0.0471 | 0.6711 ± 0.0067 | 0.1503 | 0.5556 ± 0.0061 | 0.883 | 0.0128 | SUSPECT: seed 1: L3: clip grew 4.7x during fine-tuning (limit 3x) |
| A | sigma0.1 | 0.8214 | 0.6108 ± 0.0477 | 0.6560 ± 0.0001 | 0.1654 | 0.5452 ± 0.0001 | 0.939 | 0.0013 | – |
| A | b_w2 | 0.8214 | 0.6132 ± 0.0659 | 0.7598 ± 0.0039 | 0.0616 | 0.6289 ± 0.0136 | 0.639 | – | SUSPECT: seed 1: L2: clip grew 4.3x during fine-tuning (limit 3x) |
| B | default | 0.8214 | 0.6133 ± 0.0659 | 0.7806 ± 0.0011 | 0.0408 | 0.6353 ± 0.0135 | 0.631 | – | SUSPECT: seed 1: L2: clip grew 5.0x during fine-tuning (limit 3x) |
| B | sigma0.02 | 0.8214 | 0.6160 ± 0.0580 | 0.6925 ± 0.0011 | 0.1289 | 0.5679 ± 0.0084 | 0.792 | 0.0267 | – |
| B | sigma0.05 | 0.8214 | 0.5911 ± 0.0028 | 0.6574 ± 0.0023 | 0.1640 | 0.5463 ± 0.0018 | 0.931 | 0.0022 | – |
| B | sigma0.1 | 0.8214 | 0.5842 ± 0.0214 | 0.6212 ± 0.0311 | 0.2002 | 0.5440 ± 0.0126 | 1.510 | 0.0962 | – |
| B | b_w2 | 0.8214 | 0.6650 ± 0.0101 | 0.6826 ± 0.0501 | 0.1388 | 0.5685 ± 0.0220 | 0.798 | – | SUSPECT: seed 0: L2: clip grew 4.3x during fine-tuning (limit 3x); seed 0: L3: clip grew 5.8x during fine-tuning (limit 3x); seed 0: L4: clip grew 5.8x during fine-tuning (limit 3x); seed 1: L2: clip grew 3.9x during fine-tuning (limit 3x) |

SUSPECT flags of the evaluation before fine-tuning: none.

## AUC per machine ID (reduced set, after fine-tune)

Mean over seeds and chips. Float: mean over the same seeds.

| Scheme | Point | ID 01 | ID 02 | ID 03 | ID 04 | Mean |
|---|---|---|---|---|---|---|
| – | float | 0.8312 | 0.8683 | 0.6783 | 0.9079 | 0.8214 |
| A | default | 0.7851 | 0.8142 | 0.6505 | 0.8559 | 0.7764 |
| A | sigma0.02 | 0.7795 | 0.7842 | 0.6111 | 0.7759 | 0.7377 |
| A | sigma0.05 | 0.6709 | 0.7145 | 0.5601 | 0.7389 | 0.6711 |
| A | sigma0.1 | 0.6666 | 0.7122 | 0.5462 | 0.6990 | 0.6560 |
| A | b_w2 | 0.7560 | 0.8160 | 0.6222 | 0.8451 | 0.7598 |
| B | default | 0.7602 | 0.8244 | 0.6535 | 0.8842 | 0.7806 |
| B | sigma0.02 | 0.6706 | 0.7374 | 0.5862 | 0.7757 | 0.6925 |
| B | sigma0.05 | 0.6666 | 0.7118 | 0.5460 | 0.7050 | 0.6574 |
| B | sigma0.1 | 0.5992 | 0.6520 | 0.5671 | 0.6663 | 0.6212 |
| B | b_w2 | 0.6847 | 0.7150 | 0.5690 | 0.7618 | 0.6826 |

## Note: the constant-output level

A model whose output collapsed to a constant scores a clip by its input energy alone. The
collapsed Scheme B QAT run gives that level: AUC 0.6553 (per ID 0.666 / 0.711 / 0.545 / 0.700),
validation loss 0.937. In the reduced set, Scheme A at σ 10 % (both seeds: AUC 0.656 on every
chip, validation loss 0.94, training loss 1.005–1.008 in the last epochs) and Scheme B at σ 5 %
(seed 0: 0.656 on every chip; seed 1: 0.655–0.666) sit at this level: the fine-tuned network
has stopped reconstructing. Rule (e) did not flag them (the training loss, measured with
training noise, was within 0.01 of 1.0 for fewer than 5 consecutive epochs). Scheme B at σ 10 %
is below or at this level with a large chip-to-chip spread (per-chip AUC 0.44–0.76). The AUC at
these points is therefore not a measure of noise tolerance.

## Input normalization

The chip models use per-mel-bin normalization (128 means and stds from the training vectors).
Float cost on AE-640: per-mel-bin vs none 0.012 AUC (0.8429 vs 0.8546, seed 0; 3 seeds
0.8405 ± 0.0021), global vs none 0.006 (seed 0: 0.8485). Per-mel-bin is chosen for the bounded
per-bin input range: with one global scale, low-variance mel bins get few input levels at low
b_in.

## Why the weight grid fails (diagnostic evaluations)

The numbers in this section are diagnostic evaluations of seed 0 without fine-tuning (one
effect on at a time, clips calibrated through the hardware model); they are not stored runs.

One effect at a time, BN-folded AE-256S (float 0.8170), AUC Scheme A / Scheme B:

| Effects on | Without CLE | With CLE |
|---|---|---|
| b_out 8 alone | 0.8043 / 0.8043 | – |
| b_in 5 alone | 0.8139 / 0.8139 | – |
| b_out 8 + b_in 5 | 0.8073 / 0.8073 | – |
| b_w 3 alone | 0.6114 / 0.6613 | 0.6129 / 0.5170 |
| σ 10 % alone (5 chips) | 0.5648 / 0.5404 | 0.6650 / 0.5775 |

BN-free AE-256S (float 0.8391): b_w 3 alone 0.5871 / 0.6247 without CLE, 0.6494 / 0.6584 with
CLE; σ 10 % alone 0.5318 / 0.4488 and 0.5220 / 0.4673.

The conversions cost about 0.01 AUC; the 3-bit weight grid alone costs 0.16–0.25. Per-layer
weight statistics (max |W| / std, and the largest / smallest per-neuron range), before → after
cross-layer equalization (CLE, 20 sweeps):

| Layer | BN-folded max/std | BN-folded row spread | BN-free max/std | BN-free row spread |
|---|---|---|---|---|
| D1 | 26.7 → 11.4 | 162 → 16.9 | 10.3 → 9.8 | 34.6 → 18.6 |
| E2 | 47.6 → 24.8 | 100 → 19.3 | 25.3 → 22.1 | 154 → 23.1 |
| Bottleneck | 9.0 → 7.3 | 3.4 → 2.0 | 7.4 → 6.0 | 5.4 → 1.9 |
| Dd1 | 7.4 → 5.6 | 16.3 → 8.1 | 5.7 → 4.8 | 14.2 → 11.8 |
| Dd2 | 30.4 → 12.0 | 27.6 → 6.6 | 49.4 → 13.9 | 132 → 19.9 |
| Out | 7.6 → 7.9 | 4.0 → 3.5 | 15.5 → 8.1 | 8.1 → 4.1 |

For comparison, KWS-TC (BN-folded) has max/std 2.0–6.8. CLE on KWS-TC (seed 0, no fine-tune,
float 0.9215), accuracy without → with CLE: b_w 3 alone A 0.8906 → 0.9025, B 0.7851 → 0.8106;
σ 10 % alone A 0.2166 → 0.2934, B 0.1086 → 0.1289; default point A 0.8853 → 0.9012,
B 0.7814 → 0.8020. `hw_effects.weight_equalization` stays `none` by default.

## Sources

- `runs/20261204-205843_ae_256s_reduced_summary_ab7c`: 20 runs, git commit(s) c4a5753, one commit and clean tree: yes
- `runs/20261203-051734_ae_256s_ft_full_epochs_summary_0893`: 4 runs, git commit(s) 51362a2, one commit and clean tree: yes
- `runs/20261204-205937_ae_256s_cle_noft_summary_758d`: 2 runs, git commit(s) 2a0a860, one commit and clean tree: yes
- `runs/20261204-195000_ae_256s_ft_nobn_summary_890c`: 2 runs, git commit(s) 23de255, one commit and clean tree: yes
- `runs/20261204-195527_ae_256s_ft_nobn_cle_summary_a3bf`: 2 runs, git commit(s) 23de255, one commit and clean tree: yes
- `runs/20261203-034343_ae_256s_ft_subsample_summary_dcfe`: 4 runs, git commit(s) 51362a2, one commit and clean tree: yes
- `runs/20261203-081812_ae_256s_qat_summary_2d13`: 2 runs, git commit(s) dac01c3, one commit and clean tree: yes
