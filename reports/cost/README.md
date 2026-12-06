# Cost model (reports/cost)

Made by `python scripts/cost.py`. Tables: `cost_table.md`; all numbers: `cost.json`. Published 65 nm data only.

## Read this first

* **50 kHz and 100 kHz results are upper bounds.** The ENOB table starts at T_acc = 0.2 ms, and at 50/100 kHz the lowest point already meets most b_req. T_acc is then reported as "≤ 0.2 ms (range floor)"; latency, cycles and energy at those points are upper bounds. Nothing is extrapolated outside 0.2–2.5 ms; a b_req the range cannot reach is "out of range" (10 kHz cannot reach 8 bits).
* Energy is reported **normalized** to KWS-FC, Scheme A, fc 50 kHz (itself at the 0.2 ms floor, b_req 6). Absolute energy and area depend on the assumed parameters below.
* The energy-optimal fc is picked among these values; where several fc sit at the floor it compares upper bounds.
* Main energy charges every block (readouts, encoders, ReLUs, reference mirrors, cells, row drivers) for the **whole pass** (Σ T_acc): without inter-layer registers a layer keeps streaming while the later layers accumulate. The per-layer T_acc version is the lower bound. KWS-TC = 20 windows × one pass.
* b_req = smallest b_out within 1 pp (0.01 AUC) of the same scheme's b_out 8 point. AE-256S has no b_out sweep: b_req = 8 (not swept).
* No ADC baseline in this version (configs/adc_baseline.yaml is TODO).

## ENOB data

`data/circuit/enob_vs_tacc_65nm.csv`: EAS-CiM 2.0 (Morsali et al., ISCAS 2025), values read by eye (approximate), Fig. 2b; source = digitized_approx. The file is tracked in git on purpose: it is small and derived from a published figure. Fit per fc: isotonic (non-decreasing) regression, then linear interpolation; T_acc = shortest with ENOB ≥ b_req.

## Assumed parameters

Each is swept ×0.1 / ×1 / ×10 one at a time (`cost_table.md`, Sensitivity).

| Parameter | Value | Scaling | Note |
|---|---|---|---|
| v_read | 0.2 V | fixed | example read voltage (docs/overview.md §4) |
| p_readout: fc scaling only | 0.03 uW (published) | ∝ fc, given at 5.95 kHz — the scaling to 10/50/100 kHz is assumed | value: Morsali et al., Micromachines 17, 1269 (2026), Table 6 and the energy table |
| p_encoder: fc scaling only | 0.03 uW (published) | ∝ fc, given at 5.95 kHz — the scaling to 10/50/100 kHz is assumed | value: Morsali et al., Micromachines 17, 1269 (2026), Table 6 and the energy table |
| p_relu | 0.05 uW | fixed | placeholder |
| e_rowdrive | 10 fJ | fixed | placeholder |
| p_ref_mirror | 0.5 uW | fixed | placeholder |
| a_cell | 0.25 um2 | fixed | placeholder |
| a_readout | 200 um2 | fixed | placeholder |
| a_encoder | 50 um2 | fixed | placeholder |
| a_ref_mirror | 50 um2 | fixed | placeholder |
| stream encoding | bipolar (main), unipolar (variant) | row duty model | configs/hardware.yaml circuit.stream_encoding stays TODO |
| divider check Iref | 0.5 uA | – | what-if: Iref at the published 0.5 uA input ceiling (Sec. 4) |

## Published parameters

| Parameter | Value | Source | Conditions |
|---|---|---|---|
| p_readout | 0.03 uW | Morsali et al., Micromachines 17, 1269 (2026), Table 6 and the energy table | VDD 0.5 V, Iref 5 nA, oscillation period 168 us (x = 0.4) |
| p_encoder | 0.03 uW | Morsali et al., Micromachines 17, 1269 (2026), Table 6 and the energy table | VDD 0.5 V, Iref 5 nA, oscillation period 168 us (x = 0.4) |
| i_in_max_modulator | 0.5 uA | Morsali et al., Micromachines 17, 1269 (2026), Sec. 4 |  |
| iref_published | 5 nA | Morsali et al., Micromachines 17, 1269 (2026), Table 6 |  |
| conductance (G_min / G_max) | 13.8 / 160 µS | M. Liehr, K. Beckmann, N. Cady, IEEE MDTS 2022, Fig. 3 (LRS/HRS vs. compliance current, at Icomp = 260 uA) | HfOx RRAM, LRS ~160 uS, HRS ~72.5 kOhm (13.8 uS), on/off 11.6; digitized from the figure (approximate) |
| divider check input fraction | 0.65 | Morsali et al., Micromachines 17, 1269 (2026), Sec. 6, Table 8 | K is chosen so the full-scale bitline current reaches the modulator at 65 % of Iref |

Calibration batch for the stream duty: every k-th validation vector, 1024 vectors, through each point's fine-tuned hardware model (mean over seeds).

