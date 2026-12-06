# ASC-CiM modeling and mapping framework

Hardware-aware evaluation and crossbar mapping for converter-free, stream-based RRAM
compute-in-memory (ASC-CiM). In ASC-CiM the per-tile DACs and ADCs are replaced by
asynchronous sigma-delta (AΣΔM) streams, and precision is set at runtime by the
accumulation time T_acc. Workloads: MLPerf Tiny keyword spotting (KWS, Speech
Commands v0.02) and anomaly detection (AD, ToyADMOS ToyCar).

The framework has four levels: **L1** hardware-aware training and evaluation (PyTorch),
**L2** mapping of a trained model onto 128 × 128 tiles with a routing report,
**L3** circuit data with provenance (input only), and **L4** an analytic
energy / latency / area model. See [docs/overview.md](docs/overview.md) for the
models, tile counts, the precision chain and the parameter list.

- Project overview: [docs/overview.md](docs/overview.md)
- Technical specification (hardware conventions, effect models, workloads, run rules):
  [docs/spec.md](docs/spec.md)

## Install

Python 3.11 in a conda environment named `ascim`:

```
conda create -n ascim python=3.11
conda activate ascim
python -m pip install -r requirements.txt && python -m pip install -e .
python -m pytest -q
```

Datasets and feature caches live outside the repository, under `$ASCIM_DATA`.
Deterministic cuBLAS needs `CUBLAS_WORKSPACE_CONFIG=:4096:8` before the first CUDA
call. Set both once on the environment (then re-activate it):

```
conda env config vars set ASCIM_DATA=$HOME/datasets/ascim -n ascim
conda env config vars set CUBLAS_WORKSPACE_CONFIG=:4096:8 -n ascim
```

`set_seed` also sets the cuBLAS variable as a fallback and warns if CUDA was already
initialized without it. Tests that need the datasets skip when `$ASCIM_DATA` is not
populated.

## Data

```
python scripts/download_kws.py && python scripts/prepare_kws.py   # Speech Commands v0.02, official split
python scripts/download_ad.py  && python scripts/prepare_ad.py    # ToyADMOS ToyCar, DCASE 2020 Task 2 dev set
```

Features are cached in `$ASCIM_DATA/cache/<hash of front-end parameters and file list>`;
the hash is recorded in every run. Feature extraction follows the MLPerf Tiny reference
recipes (re-implemented; no MLPerf code is included). The datasets are not distributed
with this repository; see their own licences. One test fixture contains 20 Speech
Commands clips (see [NOTICE](NOTICE)).

## Runs and provenance

Every script writes a run directory `runs/<YYYYmmdd-HHMMSS>_<name>_<suffix>/` with the
resolved `config.yaml`, `seed`, `git_commit`, `git_dirty`, `env.json`, `metrics.json`
and a log; invalid runs are renamed `_INVALID`, never deleted.

**This snapshot does not include `runs/`.** The run directories behind the reported
numbers (provenance files, checkpoints) stay in the private development repository;
run names quoted in the reports refer to the private development repository.
Scripts that read earlier runs (sweep configs naming float checkpoints, `report.py`,
`cost.py`, `kws_figures.py`, `ae_report.py`) need those runs to be regenerated first; the
commands below do that, in order. Sweeps are long GPU jobs: always run the scout
config first.

## Reproducing the report tables

| Table | Content | How | Output |
|---|---|---|---|
| I | Tile counts per model and scheme | `python scripts/map.py --model kws_fc` (also `kws_tc`, `ae_256s`, …; `--onnx model.onnx --name <n>` for an exported model). Oracle: `configs/models.yaml`; checked by `python -m pytest -q tests/test_tile_counts.py`. Figures: `python scripts/plot_mapping.py --routing runs/<map run>/routing.json` | `runs/<map run>/routing.{json,md}`, [reports/figures/](reports/figures/) (`map_*`) |
| II | KWS accuracy summary (KWS-FC, KWS-TC; Schemes A/B; b_out, σ, b_w, b_in sweeps) | Float baselines: `python scripts/train.py --config configs/train/kws_fc_float.yaml --seeds 0 1 2` (same for KWS-TC). Sweeps: `python scripts/sweep.py --config configs/sweeps/kws_fc_scout.yaml`, then `kws_fc_full.yaml` / `kws_tc_full.yaml` (set `float_runs` to your float runs). Tables: `python scripts/report.py --sweep runs/<…_summary_…>` | [reports/kws_fc/](reports/kws_fc/), [reports/kws_tc/](reports/kws_tc/) |
| III | Calibration ablation (KWS-FC) | `python scripts/sweep.py --config configs/sweeps/kws_fc_ablation.yaml`, then `python scripts/report.py --sweep runs/<full summary> --ablation runs/<ablation summary>` | [reports/kws_fc/findings.md](reports/kws_fc/findings.md) |
| IV | Tile-size study (64 / 128 / 256), utilization, fabric fit, column current | `python scripts/tile_study.py` | [reports/tiles/tile_study.md](reports/tiles/tile_study.md) |
| V | Autoencoder variants (AE-640 float, AE-256S hardware-aware) | `python scripts/train_ad.py --config configs/train/ae_640_float.yaml --seeds 0 1 2` (AE-256S float: `configs/train/ae_256s_float.yaml`); AE-256S sweeps: `configs/sweeps/ae_256s_scout.yaml`, then `ae_256s_reduced.yaml` and the `ae_256s_*` variants; `python scripts/ae_report.py` | [reports/ad/](reports/ad/), [reports/ae_256s/](reports/ae_256s/) |
| VI | Cost model: b_req, T_acc, latency, energy by term, area, sensitivity, current-divider check | `python scripts/cost.py` (reads the three sweep summaries named in `SUMMARIES` in the script) | [reports/cost/](reports/cost/) (`cost_table.md`, `cost.json`, figures, README) |

## Where the figures are

- [reports/figures/](reports/figures/): tile maps, routing dataflow and tile summary
  (`map_*`), KWS precision plots (`kws_bout`, `kws_sigma`)
- [reports/kws_fc/](reports/kws_fc/): accuracy vs b_out, b_in, b_w and σ
- [reports/ad/](reports/ad/), [reports/ae_256s/](reports/ae_256s/):
  AD loss curves and AUC vs σ
- [reports/cost/](reports/cost/): latency vs fc, energy breakdown, Pareto plot

## Scope and limits

- Circuit numbers come only from `configs/circuit_65nm.yaml`, each marked published,
  measured or assumed; assumed values are swept and never feed a pass/fail check.
- Not included: an ADC/DAC baseline for the cost model, circuit characterization
  beyond the published 65 nm data, and state-dependent device noise.
- No licence has been chosen yet; all rights reserved by the author until then.
