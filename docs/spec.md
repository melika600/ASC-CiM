# ASC-CiM framework: technical specification

This document defines the hardware conventions, hardware-effect models, workloads
and run rules implemented by the framework. Project context, model tables and the
parameter list: [overview.md](overview.md). Code docstrings refer to the sections
below as "docs/spec.md §n".

## 1. Scope

A Python framework that evaluates neural-network workloads on **ASC-CiM**: an RRAM
compute-in-memory fabric where per-tile ADCs/DACs are replaced by asynchronous
sigma-delta (AΣΔM) streams. Precision is set at runtime by the accumulation time
T_acc, not by a fixed ADC resolution.

| Level | Scope | Package |
|---|---|---|
| L1 Functional model: hardware-aware training/eval | core | `src/ascim/hw`, `src/ascim/models`, `src/ascim/train` |
| L2 Mapping front end: ONNX → tiles, routing | core | `src/ascim/mapping` |
| L3 Circuit characterization | input only — `configs/circuit_65nm.yaml`: published / measured / assumed values, with provenance; assumed values never feed pass/fail checks (`configs/circuit_65nm.csv` = Cadence export template) | `src/ascim/cost` |
| L4 System cost model: energy/latency/area | analytical | `src/ascim/cost` |

## 2. Fixed hardware definitions

All constants live in `configs/hardware.yaml` and change only by a project
decision. Code reads them from there; no tile size is hard-coded in logic.

- **Tile:** 128 rows (inputs, word lines) × 128 columns (outputs), logical.
  Redundancy spares: 1 per 16 rows and columns (`tile.redundancy_rows/cols` = 8),
  not available for weights. The physical size is derived, never stored:
  physical_rows = rows + redundancy_rows = 136;
  physical_cols = cols + redundancy_cols + ref_cols = 136 (Scheme A), 137 (B).
  The Scheme B reference column is an extra physical column, not a redundancy
  spare. It is an active column: cost models count `active_cols`
  (= cols_used + ref_cols).
  Tile-size study: `tile.sizes` (64, 128, 256; rows = cols = size,
  redundancy = size/16) via `HardwareConfig.with_tile_size` / `map.py --tile`.
  The project tile stays 128 and `configs/models.yaml` is the oracle for 128
  only. Sweep accuracies do not depend on the tile size (lossless KCL sum,
  one quantization per layer); only the Scheme B reference noise is per tile.
- **Column current:** inputs `device.g_lrs_uS`, `device.g_hrs_uS`,
  `circuit.v_read`, `circuit.modulator_i_max`, `circuit.current_scale`,
  `circuit.stream_encoding` in `hardware.yaml`. A `TODO` value means "not
  evaluated"; no value is invented for it. The combined current after M8/KCL is
  binding.
- **Scheme A (differential):** W = W⁺ − W⁻, W⁺ = max(W,0), W⁻ = max(−W,0).
  Rows = 2·N_in, cols = N_out.
  Tiles = ceil(2·N_in/128) × ceil(N_out/128).
  Layout (`schemes.A.layout` in `hardware.yaml`): `interleaved` is the only one
  implemented. Rows 2i and 2i+1 hold W⁺ and W⁻ of input i; the W⁻ row is driven
  by the inverted input stream and the subtraction happens by KCL on the same
  column, so both rows of a pair are always in the same tile. `paired_arrays`
  is reserved. Tile counts are identical for both layouts.
- **Scheme B (offset + reference):** stored W' = W/(2·w_absmax) + 0.5 ∈ [0,1],
  zero weight at 0.5. One reference column per tile storing c = 0.5; its output
  is subtracted from every column of that tile:
  y = 2·w_absmax · (x·W' − x·c).
  Rows = N_in, cols = N_out. Tiles = ceil(N_in/128) × ceil(N_out/128).
- **Tile partition (shared by L1 and L2):** N_in (2·N_in rows in Scheme A) is
  split into row blocks of 128 and N_out into column blocks of 128. Each
  (row block, column block) pair is one tile. There is one partition helper, in
  `src/ascim/mapping`; the L1 crossbar layers call it, so L1 and L2 cannot
  disagree. In Scheme B every tile has its own reference column: its output
  Σ x_i·(c + n_ref,i) over that tile's rows is subtracted from every column of
  that tile.
- **`configs/hardware.yaml` is authoritative** for the tile size. The config
  loader fails if `tile_rows`/`tile_cols` in `configs/models.yaml` differ.
- **Layer names:** the names in `configs/models.yaml` are used (AE: D1, E2–E4,
  Bottleneck, Dd1–Dd4, Out). The older names D1..D8 map to them in order
  (D2–D4 = E2–E4, D5–D8 = Dd1–Dd4).
- **Fit check:** the mapper reports "does not fit" (tiles used vs budget) without
  raising. It raises only for unsupported ops.
- **DS-CNN:** tile counts only (from the YAML layer specs) and float accuracy.
  No L1 hardware layers and no ONNX conv import.
- **Bias / BatchNorm:** BN is folded into weights and bias before mapping. Bias is
  a per-column offset at the neuron and uses **no crossbar row**.
- **Row split** (r > 1): partial sums combined by KCL / combiner M8.
  **Column split** (c > 1): inputs fan out.
- **Fabric:** the tile budget is a config value (default 32; 24 and 16 are also
  reported). One model per fabric configuration; no tile reuse inside a model.
- Supported ops on tiles: Gemm/MatMul (and conv via im2col for the DS-CNN
  reference only). ReLU → Stream ReLU. Anything recurrent/dynamic is rejected
  with a clear error.

## 3. Hardware-effect models (L1)

The effects are **configurable, composable PyTorch modules** in `src/ascim/hw/`, so
new noise models can be added without touching the training code.

- **Every effect has an "off" setting** (`None` = float). With all effects off the
  hardware model equals the float model exactly.
- **One conversion per layer.** The neuron output of layer l is the input stream of
  layer l+1, so there is no separate input quantizer on hidden layers:
  b_out applies to the output of every layer (neuron M5); b_in applies only to
  the first layer's input (input encoder M1).
- **Output precision** (b_out = 2,3,4,5,6,8): uniform quantization of each layer's
  pre-activation, signed, range [−clip, clip], symmetric with 2^b − 1 levels
  (zero exact). The pre-activation is quantized, then ReLU is applied. This
  applies to the final layer too (logits / reconstruction); a flag disables it
  there for ablation. **Clip is per layer.** `hw_effects.clip.mode` in
  `hardware.yaml`: `ema_mse` (default) — per batch, the clip minimizing
  E[(x − Q_b(x))²] for the layer's b_out (grid search, `mse_search`), then EMA
  (momentum 0.99), frozen at eval; `ema_percentile` (ablation) — the same with
  the `clip.percentile` of |pre-activation| (100 = max).
  **Clip start values** come from a calibration pass through the hardware
  model itself (all effects on, training noise on, `clip.calibration_batches`
  train batches, no gradient), not from the float statistics; the "before
  fine-tune" metric uses these calibrated clips.
  Gradients use the straight-through estimator.
  A hidden layer's effective levels after the Stream ReLU are 2^(b_out − 1):
  the ReLU removes the negative half (b_out = 2 is binary activations).
  Order per layer: KCL sum over all row blocks → + bias (once per column) →
  quantizer → Stream ReLU (hidden layers only). A row-split layer is summed
  losslessly and quantized once on the combined column.
  The 0.5 pp "8-bit ≈ float" tolerance applies to the conversions only
  (b_out, b_in). b_w and σ results without fine-tuning are "no-retraining
  robustness" numbers, not a pass/fail check.
- **Input precision** (b_in = 2..5): first layer only. Features are normalized per
  feature (zero mean, unit variance, training-set statistics, saved with the
  run). The input is signed (bipolar stream): [−clip, +clip].
  The input clip is fixed (no EMA): the 99.9th percentile of |normalized
  train_clean features|, computed and saved in the cache's
  `feature_stats.json`, never hard-coded. `input_clip.mode`: `global`
  (default) or `per_coefficient`; a per-input clip folds exactly into the
  first-layer weight rows (the cells store W·diag(clip)).
- **Cell full scale** `w_max_cell` (the device conductance range), per layer:
  Scheme A: w_max_cell = w_absmax of the layer (W⁺, W⁻ ∈ [0, w_absmax]).
  Scheme B: w_max_cell = 1.0 in W' units ([0,1] spans [−w_absmax, +w_absmax]).
  `w_absmax` is per layer (all tiles of a layer share one conductance mapping);
  it is recomputed every training step from the current weights (detached) and
  frozen for evaluation/export. `weight_range.mode` sets `w_absmax`: `mse`
  (default) — per layer, the scale minimizing ‖W − Q(W)‖² on the latent
  weights for the scheme's level grid (equal to max |W| when b_w is off);
  `max` (ablation) — max |W|; `percentile`. Weights beyond the scale
  saturate. The ratio scale / max |W| is reported per layer.
- **Cell model:** G = G_min + level·ΔG, levels 0 … 2^b_w − 1,
  G_max = G_min + (2^b_w − 1)·ΔG, with G_max/G_min = `device.g_on_off_ratio`
  in `hardware.yaml` (`inf` = ideal cell, G_min = 0). The "stored cell value"
  below is the part above G_min. G_min cancels in Scheme A (G⁺ − G⁻) and in
  Scheme B (the reference column sits at (G_min + G_max)/2), so at σ = 0 the
  result does not depend on the ratio (tested).
- **Weight levels** (b_w = 1,2,3 bits per cell), on each *stored cell value*:
  Scheme A: 2^b_w uniform levels on [0, w_absmax] (0 included).
  Scheme B: 2^b_w − 1 uniform levels on [0,1], so 0.5 (zero weight) is exact;
  for b_w = 1, {0, 1} (binary ±w_absmax).
  The Scheme B reference column is not quantized to the weight grid: it is one
  programmed target at exactly c = 0.5, plus noise.
  The level count per scheme is reported with the results, since they differ:
  signed weight levels are 2·2^b_w − 1 in Scheme A and 2^b_w − 1 in Scheme B.
  Option `b_w_levels_B: full` (2^b_w levels, reference between two levels, no
  zero weight) exists for the KWS-FC ablation; the default is `odd`.
- **Weight noise** (σ = 0, 2, 5, 10, 20 %): additive Gaussian on each stored cell
  value, n ~ N(0, (σ·w_max_cell)²). σ is a device property relative to the cell's
  conductance range (G_max − G_min), so the same σ is larger in weight units under
  Scheme B (intended; part of the A vs B comparison). In Scheme B each reference
  cell gets an independent sample with the same σ. Training: resampled every
  forward pass. Evaluation: N_chip fixed noise instances (default 5, config);
  their seeds are the same for every sweep point and both schemes (common
  random numbers). A noisy cell is clamped at physical zero conductance
  (G ≥ 0, not at G_min; no upper clamp) — a modeling assumption
  (`noise.clamp`); the clamped fraction is logged per layer.
- **Training flow:** per seed, one float model is trained (with BN where the model
  has it) and BN is folded into weights/bias; each sweep point starts from that
  folded checkpoint and is fine-tuned hardware-aware for `finetune_epochs` (sweep
  config; default 10, scout 2), then evaluated. No BN during hardware-aware
  training. The metric before fine-tuning (no-retraining robustness) is logged
  as a secondary metric. Fine-tune: Adam, cosine decay 1e-4 → 1e-6 over all
  steps, last-epoch weights, latent float weights with straight-through
  gradients; validation is reported, not used for selection. Sweeps reuse the
  float folded checkpoints (path + SHA-256); there is no float training inside a
  sweep.
- Device-dependent noise (σ that depends on the conductance state) is a planned
  plug-in and is not implemented.
- Defaults for one-at-a-time sweeps: b_out = 8, σ = 0, b_w = 3, b_in = 5.
- **"Within 1 % of float"** is measured against the true float model (same
  architecture, all effects off): 1 percentage point of accuracy for KWS,
  0.01 AUC for AD.

## 4. Workloads

| Name | Data | Front end | Metric |
|---|---|---|---|
| KWS | Google Speech Commands v0.02, **official train/val/test split** (speaker-disjoint), 12 classes (10 words + silence + unknown) as in MLPerf Tiny | 16 kHz, 30 ms window, 20 ms hop, 40 mel, 10 MFCC → 49×10 | Top-1 accuracy |
| AD | ToyADMOS ToyCar (DCASE 2020 Task 2 dev set), MLPerf Tiny split | log-mel 128, n_fft 1024, hop 512, 5 frames → 640 | AUC (per machine ID, averaged) |

Feature extraction follows the MLPerf Tiny reference code
(`benchmark/training/keyword_spotting`, `benchmark/training/anomaly_detection`).
Data lives outside the repository, under `$ASCIM_DATA`; features are cached in
`$ASCIM_DATA/cache/`, in a directory named by a hash of the front-end parameters
and the file list, and that hash is recorded in the run provenance.
Models and their expected tile counts: `configs/models.yaml` (these numbers are
test oracles). DS-CNN depthwise: Scheme A uses 18 rows per channel
(7 channels per tile), Scheme B uses 9 (14 channels per tile).
MLPerf Tiny quality targets are in `configs/references.yaml` (KWS 0.90 top-1,
AD 0.85 AUC). They are targets, not measured reference scores. The float
baselines are checked against them: reach the target, or come within
1 pp / 0.01 of it.

## 5. Run rules

1. **Scout before grid.** Every sweep is preceded by a scout (1 seed, few epochs,
   2–3 points); the full grid runs only after the scout looks sane.
2. **Provenance.** Each run writes
   `runs/<YYYYmmdd-HHMMSS>_<name>_<4-char random suffix>/` containing
   `config.yaml` (fully resolved), `seed`, `git_commit`, `git_dirty`,
   `env.json`, `metrics.json`, and a log (`run.log`). Results are written only
   under `runs/`.
3. **Runs are never deleted.** Invalid runs are renamed with suffix `_INVALID` and
   a one-line `INVALID.txt` saying why.
4. **Collapse check.** Every run logs per-layer output std and the fraction of
   values at the clip limits. A run is flagged `SUSPECT` in the summary if (a) the
   metric drops by more than max(1 pp, 2× seed std) when b_out or b_in
   increases, (b) any layer's output std < 1e-3 × clip, (c) more than 50 % of
   values are at the clip limits, or (d) a layer's clip grows by more than 3×
   during fine-tuning (runaway clip). Thresholds: `configs/run_rules.yaml`.
   The rules apply to the evaluation before and after fine-tuning (separate
   columns). Such a result is likely model collapse or a clip bug, not a
   precision effect. SUSPECT runs are neither stopped nor marked `_INVALID`
   automatically; they are reviewed manually.
5. **Three seeds** for any reported number; reported as mean ± std, where std is
   across seeds of the per-seed chip-mean (n = 3). The chip-to-chip std (over
   the N_chip instances) is reported separately. All raw values (seeds × N_chip)
   are stored.
6. **Determinism.** All seeds (python, numpy, torch, cuDNN deterministic flags) are
   set with `ascim.utils.seeding.set_seed`. The `ascim` environment sets
   `CUBLAS_WORKSPACE_CONFIG=:4096:8` (see README); `env.json` records the value
   seen at process start.
7. **No invented hardware numbers.** Circuit/device values come only from files in
   `configs/`: published / measured / assumed, with provenance, in
   `configs/circuit_65nm.yaml`; assumed values never feed pass/fail checks.
   Missing values stay `TODO`.
