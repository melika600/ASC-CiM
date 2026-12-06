# ASC-CiM: project overview

ASC-CiM is an RRAM compute-in-memory architecture that replaces the per-tile data
converters (input DACs and column ADCs) with **asynchronous sigma-delta (AΣΔM)
streams**. Inputs enter the crossbar as streams, column currents are summed by
Kirchhoff's current law (KCL), and each neuron is an AΣΔM whose output stream drives
the next layer directly. Precision is set at runtime by the accumulation time T_acc,
not by a fixed ADC resolution. There are no inter-layer registers; outputs are
digitized only at the host.

This repository is the modeling and mapping framework used to evaluate neural-network
workloads (MLPerf Tiny keyword spotting and anomaly detection) on this fabric.

Sections: §1 models and tile counts · §2 framework levels · §3 precision chain ·
§4 circuit and device parameters.

The exact hardware conventions, effect models, workloads and run rules are in
[spec.md](spec.md).

## 1. Models and tile counts

### Mapping conventions

- **Tile:** 128 rows (inputs, word lines) × 128 columns (outputs), logical. Physically
  136 × 136 (Scheme A) or 136 × 137 (Scheme B): one spare row and column per 16 for
  redundancy, plus the Scheme B reference column. Spares never hold weights.
- **Scheme A (differential):** W = W⁺ − W⁻. A layer with N_in inputs and N_out outputs
  uses 2·N_in rows × N_out columns; tiles = ceil(2·N_in/128) × ceil(N_out/128).
- **Scheme B (offset + reference):** stored W' = W/(2·w_absmax) + 0.5 ∈ [0, 1]; one
  reference column per tile (c = 0.5) is subtracted from every column of that tile.
  N_in rows × N_out columns; tiles = ceil(N_in/128) × ceil(N_out/128).
- **Row split (r > 1):** partial sums are combined by KCL / the partial-sum combiner
  (M8). **Column split (c > 1):** input streams fan out to several tiles.
- **Bias and BatchNorm:** BatchNorm is folded into weights and bias; a bias is a
  per-column offset at the neuron and uses no crossbar row.
- **Notation:** r × c = (row tiles) × (column tiles).

Tile modules referred to in the code: M1 input stream encoder, M3 1T1R array, M4
source-line KCL summation, M5 AΣΔM neuron, M7 Stream ReLU, M8 partial-sum combiner.

### Models

The tile counts below are the test oracle (`configs/models.yaml`, Table I of the
report); the mapper (`scripts/map.py`) must reproduce them.

| Model | Structure | Weights | Scheme A tiles | Scheme B tiles | Role |
|---|---|---|---|---|---|
| KWS DS-CNN | MLPerf Tiny reference: conv 10×4 → 4 × (depthwise 3×3 → pointwise 1×1), 64 ch → pool → FC | 22.0k | 46 | 26 | reference only (needs inter-layer buffering) |
| **KWS-FC** | 490 → 128 → 128 → 12 | 80.6k | 12 | 6 | chip candidate |
| **KWS-TC** | per window 100 → 64 → 64 → 64 → 12, 20 windows, output averaged | 15.4k | 5 | 4 | chip candidate |
| AE-640 | MLPerf Tiny reference: 640 → 128 ×4 → 8 → 128 ×4 → 640 | 264.2k | 35 | 18 | reference only |
| **AE-512** | 512 → 128 ×4 → 8 → 128 ×4 → 512 | 231.4k | 31 | 16 | chip candidate |
| **AE-256** | 256 → 128 ×4 → 8 → 128 ×4 → 256 | 165.9k | 23 | 12 | chip candidate |
| **AE-256S** | 256 → 128 → 128 → 8 → 128 → 128 → 256 | 100.4k | 15 | 8 | chip candidate |

Notes:

- **DS-CNN** depthwise layers: Scheme A packs 7 channels per tile (18 rows each),
  Scheme B 14 (9 rows each). Each convolution reuses its weights at 125 positions,
  which needs activation history between layers, so DS-CNN is an accuracy and
  tile-count reference only (no hardware layers in L1).
- **KWS-FC** per layer, A / B tiles: FC1 490×128 → 8 (8×1) / 4 (4×1); FC2 128×128 → 2 / 1;
  FC3 128×12 → 2 / 1.
- **KWS-TC:** the host forms overlapping windows of 10 frames × 10 MFCC (stride 2
  frames, 20 windows per 1 s clip). The last layer is linear, so averaging its outputs
  over the windows equals average pooling followed by the FC layer; the average is a
  stream integration in time. Passes per inference: 20 (`configs/workloads.yaml`).
- **Autoencoders:** ReLU on all hidden layers including the bottleneck, linear output;
  the anomaly score (MSE) is computed on the host. Layer names follow
  `configs/models.yaml` (D1, E2–E4, Bottleneck, Dd1–Dd4, Out); older names D1..D8 map
  to them in order (D2–D4 = E2–E4, D5–D8 = Dd1–Dd4).
- **Fabric:** default budget 32 tiles (also reported: 24 and 16), one model per fabric
  configuration, no tile reuse inside a model. KWS + AE pairs in 32 tiles: Scheme A
  KWS-FC + AE-256S = 27, KWS-TC + AE-256 = 28; Scheme B KWS-FC + AE-512 = 22,
  KWS-TC + AE-512 = 20.
- **Utilization:** bottleneck layers (128×8, 8×128) and the KWS output layers (×12) use
  under 10 % of their tile; small layers of one chain cannot share a tile.

## 2. Framework levels

| Level | Role | Inputs → outputs | Package |
|---|---|---|---|
| **L1 Functional model** | Hardware-aware training and evaluation | Model, quantization and noise settings → accuracy / AUC, b_req per layer | `src/ascim/hw`, `models`, `train`, `sweep` |
| **L2 Mapping front end** | Trained model (ONNX or YAML spec) → tiles and routing | Op validation (Gemm/MatMul → tiles, ReLU → Stream ReLU, recurrent/dynamic ops rejected), signed-weight scheme, row/column splits, tile assignment, routing report, fit check | `src/ascim/mapping` |
| **L3 Circuit characterization** | Input only | ENOB(fc, T_acc), power and area of the circuit blocks, from published data with provenance (`configs/circuit_65nm.yaml`) | `src/ascim/cost` |
| **L4 System cost model** | Analytic energy / latency / area per workload | L2 counts + L3 table → per-inference latency, energy by term, area; only active rows/columns are charged | `src/ascim/cost`, `scripts/cost.py` |

## 3. Precision chain

1. **Models (L1)** give the required output precision **b_req** (bits) of each layer:
   the smallest b_out within 1 pp accuracy (0.01 AUC) of the same scheme's 8-bit point.
2. **The circuit (L3)** gives the effective resolution **ENOB(fc, T_acc)**, where fc
   is the modulator's natural frequency and T_acc the accumulation time.
3. **Design rule:** choose fc and the **shortest T_acc with ENOB(fc, T_acc) ≥ b_req**.
   fc must stay within the device's read limits and the neuron's input range.
4. Energy per layer ≈ P · T_acc: a layer that needs fewer bits runs a shorter T_acc
   on the same silicon. Latency of one pass = Σ_layers T_acc (no inter-layer
   registers), × passes per inference.

The ENOB table is used only inside its measured range (T_acc 0.2–2.5 ms); it is never
extrapolated.

## 4. Circuit and device parameters

Every value carries its provenance (`configs/circuit_65nm.yaml`, `configs/hardware.yaml`):
**published** (paper + figure), **measured**, or **assumed** (placeholder). Assumed
values never feed pass/fail checks; results that depend on them are reported as
relative numbers and swept ×0.1 / ×1 / ×10 in the sensitivity analysis.

**Published**

| Parameter | Value | Source |
|---|---|---|
| ENOB(fc, T_acc), 65 nm AΣΔM | table, `data/circuit/enob_vs_tacc_65nm.csv` | EAS-CiM 2.0 (Morsali et al., ISCAS 2025), Fig. 2b, digitized |
| G_max (LRS) / G_min (HRS) | 160 µS / 13.8 µS (72.5 kΩ), on/off 11.6 | M. Liehr, K. Beckmann, N. Cady, IEEE MDTS 2022, Fig. 3 (Icomp = 260 µA), digitized |
| Switching variability σ | ≈ 11 % (LRS) / ≈ 35 % (HRS) | same paper, Fig. 11 (memory window ≈ 11.6), digitized; input for state-dependent noise (not yet used) |
| Modulator power (readout, encoder) | 30 nW at ≈ 6 kHz (VDD 0.5 V, Iref 5 nA, period 168 µs) | Morsali et al., Micromachines 17, 1269 (2026), Table 6 and the energy table |
| Modulator input ceiling | 0.5 µA | same, Sec. 4 |
| Modulator Iref | 5 nA | same, Table 6 |
| Current-divider input fraction | 0.65 of Iref | same, Sec. 6, Table 8 |

**Assumed**

| Parameter | Value | Note |
|---|---|---|
| Modulator power scaling with fc | ∝ fc | scaling from ≈ 6 kHz to 10/50/100 kHz is not published |
| V_read | 0.2 V | example read voltage: at 128 rows, 0.2 V and 160 µS a column draws ≈ 4.1 mA |
| P_relu, P_ref_mirror, E_rowdrive | 0.05 µW, 0.5 µW, 10 fJ | placeholders |
| A_cell, A_readout, A_encoder, A_ref_mirror | 0.25, 200, 50, 50 µm² | placeholders |
| Divider-check Iref | 0.5 µA | what-if at the input ceiling |
| Stream encoding | bipolar (main), unipolar (variant) | row-duty model |

Not included: an ADC/DAC crossbar baseline (planned) and any circuit characterization
beyond the published 65 nm data above.
