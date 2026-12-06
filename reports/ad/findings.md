# AD data pipeline and AE-640 float baseline

ToyADMOS ToyCar (DCASE 2020 Task 2), MLPerf Tiny recipe: train on the normal clips of machine IDs 01–07 (7000 clips; the last 700 of ID 07 validate), test on the development test set (IDs 01–04). AE-640 (640 → 128 ×4 → 8 → 128 ×4 → 640), BatchNorm folded, 100 epochs, last-epoch weights. Numbers are for the folded model.

## Float baseline, 3 seeds (per-mel-bin input normalization)

| Machine ID | AUC (mean ± std) | pAUC (mean ± std) | AUC seed 0 | AUC seed 1 | AUC seed 2 |
|---|---|---|---|---|---|
| 01 | 0.8594 ± 0.0033 | 0.7090 ± 0.0042 | 0.8597 | 0.8559 | 0.8625 |
| 02 | 0.8959 ± 0.0021 | 0.7937 ± 0.0024 | 0.8980 | 0.8959 | 0.8939 |
| 03 | 0.6897 ± 0.0021 | 0.5737 ± 0.0034 | 0.6874 | 0.6901 | 0.6915 |
| 04 | 0.9170 ± 0.0083 | 0.7723 ± 0.0230 | 0.9265 | 0.9135 | 0.9111 |
| **mean over IDs** | **0.8405 ± 0.0021** | **0.7122 ± 0.0073** | 0.8429 | 0.8389 | 0.8397 |

std is across the 3 seeds. pAUC is the partial AUC over FPR in [0, 0.1], standardized as in scikit-learn.

## Against the references

- Target in `configs/references.yaml`: 0.85 AUC, tolerance 0.01. Mean AUC 0.8405 is 0.0095 below the target: within the tolerance (check passes).
- MLPerf Tiny float reference 0.88 (`configs/references.yaml`; see the aggregation section below): 0.0395 below it.
- Machine ID 03 is the weak one (0.690); the others are at 0.859 or above.
- No SUSPECT flag on any seed; folded vs BatchNorm model: relative score difference at most 2.5e-06.

## How the MLPerf reference aggregates the AUC (code at `mlcommons/tiny` 4addd0f)

Two aggregations exist in the reference repository:

- **Training code** (`benchmark/training/anomaly_detection/01_test.py`): AUC per machine ID over all dev test clips of IDs 01–04 (2459 clips), then the mean over the 4 IDs. This is our metric. The repository's own stored results with it are 0.8644 for the Keras model (`trained_models/ToyCar/baseline_tf23/result/result.csv`) and 0.8760 for the fp32 TFLite model (`tflite_result.csv`).
- **Benchmark evaluation set** (`benchmark/evaluation/datasets/ad01/y_labels.csv`, "the full evaluation set, used for measuring the reference implementation"): 248 clips of IDs 01–04 (35 normal and 27 anomaly per ID, every 10th clip), pooled into one normal-vs-anomaly ROC over all IDs; the runner's AUC function (`eval_functions_eembc.calculate_ae_auc`) integrates over 101 thresholds. Each clip is scored over its 196 windows, as ours.

Our seed-0 models with both aggregations, recomputed from `summary_anomaly_scores.csv` without retraining (MLPerf fp32 reference: 0.88, `configs/references.yaml`):

| Model (seed 0) | Per-ID mean, 2459 clips (training code, ours) | Pooled, 248-clip benchmark set, runner AUC | Pooled, 248-clip set, exact ROC AUC | Pooled, 2459 clips |
|---|---|---|---|---|
| per-mel-bin normalization | 0.8429 | 0.8526 | 0.8532 | 0.8504 |
| no normalization (reference input) | 0.8546 | 0.8809 | 0.8797 | 0.8648 |

- With the benchmark aggregation the un-normalized model gives 0.881, which is the 0.88 reference; the per-ID mean of the same model is 0.855. So most of the 0.04 gap in the section above is the aggregation, not the model.
- With the training-code aggregation our un-normalized model (0.8546) is 0.010 below the repository's Keras result (0.8644) and 0.021 below its fp32 TFLite result (0.8760), from one seed each.
- Seeds 1 and 2 (per-mel-bin) on the benchmark set, runner AUC: 0.8483 and 0.8474.
- The 0.85 target check of `configs/references.yaml` stays on the per-ID mean.

## Normalization: per mel bin vs none (seed 0)

| Input | AUC ID 01 | AUC ID 02 | AUC ID 03 | AUC ID 04 | Mean AUC | Mean pAUC |
|---|---|---|---|---|---|---|
| per mel bin (ours) | 0.8597 | 0.8980 | 0.6874 | 0.9265 | 0.8429 | 0.7206 |
| none (reference: log-mel in dB) | 0.8893 | 0.9024 | 0.6848 | 0.9420 | 0.8546 | 0.7401 |

The un-normalized run is +0.0117 AUC (+0.0195 pAUC) against the normalized seed 0: 5.5× the seed std of the normalized baseline, from one seed. With normalization every mel bin has unit variance, so the loss and the anomaly score weight all bins equally; without it the bins with the larger dB variance dominate.

## Final-layer output clipping (seed 0, no fine-tuning, b_w and cell noise off)

Float model: AUC 0.8429, pAUC 0.7206. Final-layer pre-activation on validation: 99.9th percentile 3.121, max 6.159.

| Conversions | Final quantizer | Scheme | AUC | Δ AUC | pAUC | Δ pAUC | Mean score / float | Final clip |
|---|---|---|---|---|---|---|---|---|
| b_out 8 | off | A | 0.8422 | -0.0007 | 0.7158 | -0.0047 | 1.0122 | — |
| b_out 8 | off | B | 0.8422 | -0.0007 | 0.7158 | -0.0047 | 1.0122 | — |
| b_out 8 | on (ema_mse) | A | 0.8406 | -0.0023 | 0.7087 | -0.0119 | 1.0130 | 4.456 |
| b_out 8 | on (ema_mse) | B | 0.8406 | -0.0023 | 0.7087 | -0.0119 | 1.0130 | 4.456 |
| b_out 8 | on (ema_percentile) | A | 0.8147 | -0.0282 | 0.6505 | -0.0700 | 1.0221 | 3.086 |
| b_out 8 | on (ema_percentile) | B | 0.8147 | -0.0282 | 0.6505 | -0.0700 | 1.0221 | 3.086 |
| b_out 8, b_in 5 | off | A | 0.8391 | -0.0037 | 0.7018 | -0.0188 | 1.0135 | — |
| b_out 8, b_in 5 | off | B | 0.8391 | -0.0037 | 0.7018 | -0.0188 | 1.0135 | — |
| b_out 8, b_in 5 | on (ema_mse) | A | 0.8383 | -0.0046 | 0.6983 | -0.0222 | 1.0141 | 3.939 |
| b_out 8, b_in 5 | on (ema_mse) | B | 0.8383 | -0.0046 | 0.6983 | -0.0222 | 1.0141 | 3.939 |
| b_out 8, b_in 5 | on (ema_percentile) | A | 0.8125 | -0.0304 | 0.6464 | -0.0742 | 1.0232 | 2.955 |
| b_out 8, b_in 5 | on (ema_percentile) | B | 0.8125 | -0.0304 | 0.6464 | -0.0742 | 1.0232 | 2.955 |

Scheme A and B are identical here, as they must be with b_w and noise off. `ema_mse` is the `hardware.yaml` default clip; `ema_percentile` is the 99.9th-percentile clip.

## Scoring

- Ours, as the reference `01_test.py`: anomaly score of a clip = mean squared reconstruction error over its 196 vectors; AUC and pAUC per machine ID, then the mean over IDs.
- The reference feature code keeps frames 50–249 only, so training and scoring both use the central 6.4 s of each clip, the window the MLPerf Tiny paper describes for the benchmark score.
- Per-clip scores of every seed are in `summary_anomaly_scores.csv` of each run, per-ID numbers in `summary_per_id.csv`, for comparison with other implementations.

## Sources

- `runs/20261203-015415_prepare_ad_9126`: commit 8615d6b, clean tree: yes
- `runs/20261202-230515_ae_640_float_s0_8320`: commit a9f2db2, clean tree: yes
- `runs/20261202-233500_ae_640_float_s1_27b0`: commit a9f2db2, clean tree: yes
- `runs/20261203-000519_ae_640_float_s2_dcf4`: commit a9f2db2, clean tree: yes
- `runs/20261203-003443_ae_640_float_summary_e7e0`: commit a9f2db2, clean tree: yes
- `runs/20261203-003452_ae_640_float_raw_s0_dc84`: commit a9f2db2, clean tree: yes
- `runs/20261203-010357_ad_clip_check_c029`: commit a9f2db2, clean tree: yes
