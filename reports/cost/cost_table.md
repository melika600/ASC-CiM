# Cost model: latency, energy, area

Energy is normalized to KWS-FC, Scheme A, fc 50 kHz (main result). Absolute energy and area depend on assumed parameters (README.md). T_acc at the range floor (0.2 ms) is an upper bound: 50/100 kHz latency and energy are upper bounds. Main energy charges every block for the whole pass (Σ T_acc); the lower bound charges each layer's own T_acc. Bipolar streams (unipolar: variant column).

## Required bits (b_req)

Smallest b_out within 1 pp (0.01 AUC) of the same scheme's b_out 8 point (after fine-tune, mean over seeds); one b_out for all layers (as swept).

| Model | Scheme | b_req (vs b_out 8) | b_out 8 metric | b_req vs float | Float | Metric | b_out points |
|---|---|---|---|---|---|---|---|
| KWS-FC | A | 6 | 0.8076 | 6 | 0.8105 | top-1 accuracy | 2: 0.5962, 3: 0.7261, 4: 0.7792, 5: 0.7952, 6: 0.8067, 8: 0.8076 |
| KWS-FC | B | 5 | 0.8004 | none | 0.8105 | top-1 accuracy | 2: 0.5886, 3: 0.7217, 4: 0.7733, 5: 0.7907, 6: 0.7971, 8: 0.8004 |
| KWS-TC | A | 4 | 0.9117 | 6 | 0.9194 | top-1 accuracy | 2: 0.7662, 3: 0.8851, 4: 0.9043, 5: 0.9091, 6: 0.9117, 8: 0.9117 |
| KWS-TC | B | 4 | 0.8980 | none | 0.9194 | top-1 accuracy | 2: 0.7391, 3: 0.8733, 4: 0.8888, 5: 0.8989, 6: 0.8972, 8: 0.8980 |
| AE-256S | A | 8 (not swept) | 0.7764 | none | 0.8214 | AUC | 8: 0.7764 |
| AE-256S | B | 8 (not swept) | 0.7806 | none | 0.8214 | AUC | 8: 0.7806 |

## Latency

| Model | Scheme | fc | b_req | T_acc per layer | Cycles / inference (fc × Σ T_acc × passes) | Latency (ms) | Inferences / s |
|---|---|---|---|---|---|---|---|
| KWS-FC | A | 10 kHz | 6 | 0.28 ms | 8 | 0.84 | 1190 |
| KWS-FC | A | 50 kHz | 6 | ≤ 0.2 ms (range floor) | ≤ 30 | ≤ 0.6 | ≥ 1667 |
| KWS-FC | A | 100 kHz | 6 | ≤ 0.2 ms (range floor) | ≤ 60 | ≤ 0.6 | ≥ 1667 |
| KWS-FC | B | 10 kHz | 5 | ≤ 0.2 ms (range floor) | ≤ 6 | ≤ 0.6 | ≥ 1667 |
| KWS-FC | B | 50 kHz | 5 | ≤ 0.2 ms (range floor) | ≤ 30 | ≤ 0.6 | ≥ 1667 |
| KWS-FC | B | 100 kHz | 5 | ≤ 0.2 ms (range floor) | ≤ 60 | ≤ 0.6 | ≥ 1667 |
| KWS-TC | A | 10 kHz | 4 | ≤ 0.2 ms (range floor) | ≤ 160 | ≤ 16 | ≥ 62.5 |
| KWS-TC | A | 50 kHz | 4 | ≤ 0.2 ms (range floor) | ≤ 800 | ≤ 16 | ≥ 62.5 |
| KWS-TC | A | 100 kHz | 4 | ≤ 0.2 ms (range floor) | ≤ 1600 | ≤ 16 | ≥ 62.5 |
| KWS-TC | B | 10 kHz | 4 | ≤ 0.2 ms (range floor) | ≤ 160 | ≤ 16 | ≥ 62.5 |
| KWS-TC | B | 50 kHz | 4 | ≤ 0.2 ms (range floor) | ≤ 800 | ≤ 16 | ≥ 62.5 |
| KWS-TC | B | 100 kHz | 4 | ≤ 0.2 ms (range floor) | ≤ 1600 | ≤ 16 | ≥ 62.5 |
| AE-256S | A | 10 kHz | 8 | out of range | – | – | – |
| AE-256S | A | 50 kHz | 8 | 0.4 ms | 120 | 2.4 | 416.7 |
| AE-256S | A | 100 kHz | 8 | ≤ 0.2 ms (range floor) | ≤ 120 | ≤ 1.2 | ≥ 833.3 |
| AE-256S | B | 10 kHz | 8 | out of range | – | – | – |
| AE-256S | B | 50 kHz | 8 | 0.4 ms | 120 | 2.4 | 416.7 |
| AE-256S | B | 100 kHz | 8 | ≤ 0.2 ms (range floor) | ≤ 120 | ≤ 1.2 | ≥ 833.3 |

## Energy per inference

| Model | Scheme | fc | Energy (norm., main) | Lower bound (norm.) | Unipolar (norm.) | Dominant term | Cycles | Absolute energy (depends on assumed parameters) |
|---|---|---|---|---|---|---|---|---|
| KWS-FC | A | 10 kHz | 1.4 | 0.466 | 1.41 | cells | 8 | 8.81e+04 nJ |
| KWS-FC | A | 50 kHz (energy-optimal fc) | ≤ 1 | ≤ 0.333 | ≤ 1.01 | cells | ≤ 30 | 6.3e+04 nJ |
| KWS-FC | A | 100 kHz | ≤ 1 | ≤ 0.334 | ≤ 1.01 | cells | ≤ 60 | 6.31e+04 nJ |
| KWS-FC | B | 10 kHz (energy-optimal fc) | ≤ 1.38 | ≤ 0.459 | ≤ 1.11 | cells | ≤ 6 | 8.67e+04 nJ |
| KWS-FC | B | 50 kHz | ≤ 1.38 | ≤ 0.459 | ≤ 1.11 | cells | ≤ 30 | 8.68e+04 nJ |
| KWS-FC | B | 100 kHz | ≤ 1.38 | ≤ 0.46 | ≤ 1.12 | cells | ≤ 60 | 8.69e+04 nJ |
| KWS-TC | A | 10 kHz (energy-optimal fc) | ≤ 5.38 | ≤ 1.35 | ≤ 5.47 | cells | ≤ 160 | 3.39e+05 nJ |
| KWS-TC | A | 50 kHz | ≤ 5.4 | ≤ 1.35 | ≤ 5.49 | cells | ≤ 800 | 3.4e+05 nJ |
| KWS-TC | A | 100 kHz | ≤ 5.42 | ≤ 1.35 | ≤ 5.51 | cells | ≤ 1600 | 3.42e+05 nJ |
| KWS-TC | B | 10 kHz (energy-optimal fc) | ≤ 7.26 | ≤ 1.82 | ≤ 3.67 | cells | ≤ 160 | 4.58e+05 nJ |
| KWS-TC | B | 50 kHz | ≤ 7.28 | ≤ 1.82 | ≤ 3.68 | cells | ≤ 800 | 4.59e+05 nJ |
| KWS-TC | B | 100 kHz | ≤ 7.3 | ≤ 1.82 | ≤ 3.7 | cells | ≤ 1600 | 4.6e+05 nJ |
| AE-256S | A | 10 kHz | out of range | – | – | – | – | – |
| AE-256S | A | 50 kHz | 3.65 | 0.609 | 3.7 | cells | 120 | 2.3e+05 nJ |
| AE-256S | A | 100 kHz (energy-optimal fc) | ≤ 1.83 | ≤ 0.305 | ≤ 1.85 | cells | ≤ 120 | 1.15e+05 nJ |
| AE-256S | B | 10 kHz | out of range | – | – | – | – | – |
| AE-256S | B | 50 kHz | 6.86 | 1.14 | 2.47 | cells | 120 | 4.32e+05 nJ |
| AE-256S | B | 100 kHz (energy-optimal fc) | ≤ 3.43 | ≤ 0.572 | ≤ 1.24 | cells | ≤ 120 | 2.16e+05 nJ |

## Energy-optimal fc

Per model × scheme, the fc in {10, 50, 100} kHz with the lowest main energy that meets b_req. Where several fc sit at the 0.2 ms floor the comparison is between upper bounds (a higher fc may reach b_req below 0.2 ms).

| Model | Scheme | Energy-optimal fc | b_req | T_acc | Latency (ms) | Energy (norm.) | Dominant term |
|---|---|---|---|---|---|---|---|
| KWS-FC | A | 50 kHz | 6 | ≤ 0.2 ms (range floor) | ≤ 0.6 | ≤ 1 | cells |
| KWS-FC | B | 10 kHz | 5 | ≤ 0.2 ms (range floor) | ≤ 0.6 | ≤ 1.38 | cells |
| KWS-TC | A | 10 kHz | 4 | ≤ 0.2 ms (range floor) | ≤ 16 | ≤ 5.38 | cells |
| KWS-TC | B | 10 kHz | 4 | ≤ 0.2 ms (range floor) | ≤ 16 | ≤ 7.26 | cells |
| AE-256S | A | 100 kHz | 8 | ≤ 0.2 ms (range floor) | ≤ 1.2 | ≤ 1.83 | cells |
| AE-256S | B | 100 kHz | 8 | ≤ 0.2 ms (range floor) | ≤ 1.2 | ≤ 3.43 | cells |

## Energy breakdown at the energy-optimal fc (main charging)

| Model | Scheme | fc | readout | encoder | relu | ref_mirror | cells | rowdrive |
|---|---|---|---|---|---|---|---|---|
| KWS-FC | A | 50 kHz | 0.1 % | 0.1 % | 0.0 % | 0.0 % | 99.8 % | 0.0 % |
| KWS-FC | B | 10 kHz | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 100.0 % | 0.0 % |
| KWS-TC | A | 10 kHz | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 99.9 % | 0.0 % |
| KWS-TC | B | 10 kHz | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 99.9 % | 0.0 % |
| AE-256S | A | 100 kHz | 0.4 % | 0.1 % | 0.0 % | 0.0 % | 99.4 % | 0.0 % |
| AE-256S | B | 100 kHz | 0.2 % | 0.1 % | 0.0 % | 0.0 % | 99.7 % | 0.0 % |

## Scheme B / Scheme A

| Model | Latency B/A (each at its energy-optimal fc) | Energy B/A (same) | Area B/A (tile 128) | Per fc (same fc for both) |
|---|---|---|---|---|
| KWS-FC | 1 | 1.38 | 0.501 | 10 kHz: lat 0.714, E 0.985; 50 kHz: lat 1, E 1.38; 100 kHz: lat 1, E 1.38 |
| KWS-TC | 1 | 1.35 | 0.802 | 10 kHz: lat 1, E 1.35; 50 kHz: lat 1, E 1.35; 100 kHz: lat 1, E 1.35 |
| AE-256S | 1 | 1.88 | 0.535 | 50 kHz: lat 1, E 1.88; 100 kHz: lat 1, E 1.88 |

## Column current and current-divider ratio (report only, no pass/fail)

Largest combined column current (after M8/KCL) × V_read; K = I_col,max / (0.65 × Iref) (0.65: published, Morsali et al., Micromachines 17, 1269 (2026), Sec. 6, Table 8). Readout modulator input ceiling 0.5 µA (published, Morsali et al. 2026, Sec. 4). Iref 5 nA: published operating point; 0.5 µA: assumed what-if at the ceiling. V_read is assumed. K > 1e4: divider-limited. Typical: trained weights at the operating point, bipolar duty; worst case: every input on at G_max.

| Model | Scheme | Case | I_col,max (µA) | I_col,max / 0.5 µA ceiling | K at Iref 5 nA | K at Iref 0.5 µA |
|---|---|---|---|---|---|---|
| KWS-FC | A | typical | 4106 | 8.21e+03 | 1.26e+06 (divider-limited) | 1.26e+04 (divider-limited) |
| KWS-FC | A | worst case | 1.568e+04 | 3.14e+04 | 4.82e+06 (divider-limited) | 4.82e+04 (divider-limited) |
| KWS-FC | B | typical | 4473 | 8.95e+03 | 1.38e+06 (divider-limited) | 1.38e+04 (divider-limited) |
| KWS-FC | B | worst case | 1.568e+04 | 3.14e+04 | 4.82e+06 (divider-limited) | 4.82e+04 (divider-limited) |
| KWS-TC | A | typical | 826.7 | 1.65e+03 | 2.54e+05 (divider-limited) | 2.54e+03 |
| KWS-TC | A | worst case | 3200 | 6.4e+03 | 9.85e+05 (divider-limited) | 9.85e+03 |
| KWS-TC | B | typical | 932.6 | 1.87e+03 | 2.87e+05 (divider-limited) | 2.87e+03 |
| KWS-TC | B | worst case | 3200 | 6.4e+03 | 9.85e+05 (divider-limited) | 9.85e+03 |
| AE-256S | A | typical | 2487 | 4.97e+03 | 7.65e+05 (divider-limited) | 7.65e+03 |
| AE-256S | A | worst case | 8192 | 1.64e+04 | 2.52e+06 (divider-limited) | 2.52e+04 (divider-limited) |
| AE-256S | B | typical | 3426 | 6.85e+03 | 1.05e+06 (divider-limited) | 1.05e+04 (divider-limited) |
| AE-256S | B | worst case | 8192 | 1.64e+04 | 2.52e+06 (divider-limited) | 2.52e+04 (divider-limited) |

## Area (relative; absolute values depend on assumed parameters)

| Model | Scheme | Tile size | Tiles | Area / (Scheme A, tile 128) | Area / (same scheme, tile 128) | Absolute (assumed) |
|---|---|---|---|---|---|---|
| KWS-FC | A | 64 | 44 | 1.72 | 1.72 | 0.755 mm² |
| KWS-FC | B | 64 | 22 | 0.862 | 1.72 | 0.379 mm² |
| KWS-TC | A | 64 | 10 | 0.937 | 0.937 | 0.172 mm² |
| KWS-TC | B | 64 | 5 | 0.47 | 0.586 | 0.0861 mm² |
| AE-256S | A | 64 | 54 | 1.69 | 1.69 | 0.926 mm² |
| AE-256S | B | 64 | 28 | 0.878 | 1.64 | 0.482 mm² |
| KWS-FC | A | 128 | 12 | 1 | 1 | 0.439 mm² |
| KWS-FC | B | 128 | 6 | 0.501 | 1 | 0.22 mm² |
| KWS-TC | A | 128 | 5 | 1 | 1 | 0.183 mm² |
| KWS-TC | B | 128 | 4 | 0.802 | 1 | 0.147 mm² |
| AE-256S | A | 128 | 15 | 1 | 1 | 0.549 mm² |
| AE-256S | B | 128 | 8 | 0.535 | 1 | 0.294 mm² |
| KWS-FC | A | 256 | 6 | 1.13 | 1.13 | 0.495 mm² |
| KWS-FC | B | 256 | 4 | 0.752 | 1.5 | 0.33 mm² |
| KWS-TC | A | 256 | 4 | 1.8 | 1.8 | 0.33 mm² |
| KWS-TC | B | 256 | 4 | 1.8 | 2.25 | 0.33 mm² |
| AE-256S | A | 256 | 7 | 1.05 | 1.05 | 0.577 mm² |
| AE-256S | B | 256 | 6 | 0.902 | 1.69 | 0.496 mm² |

## Sensitivity (one assumed parameter at a time, at the energy-optimal fc)

Energy relative to the same row at factor 1; B/A ratios of energy and of area (tile 128).

| Parameter | Factor | Terms it changes | Result (energy rel., dominant term, B/A) |
|---|---|---|---|
| v_read | ×0.1 | cells | KWS-FC: A ×0.0119 (cells), B ×0.0104 (cells), E B/A 1.2, area B/A 0.501<br>KWS-TC: A ×0.0112 (cells), B ×0.0109 (cells), E B/A 1.32, area B/A 0.802<br>AE-256S: A ×0.0156 (cells), B ×0.013 (cells), E B/A 1.56, area B/A 0.535 |
| v_read | ×1 | cells | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| v_read | ×10 | cells | KWS-FC: A ×99.8 (cells), B ×100 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×99.9 (cells), B ×99.9 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×99.4 (cells), B ×99.7 (cells), E B/A 1.88, area B/A 0.535 |
| p_readout | ×0.1 | readout | KWS-FC: A ×0.999 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×0.996 (cells), B ×0.998 (cells), E B/A 1.88, area B/A 0.535 |
| p_readout | ×1 | readout | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| p_readout | ×10 | readout | KWS-FC: A ×1.01 (cells), B ×1 (cells), E B/A 1.37, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1.04 (cells), B ×1.02 (cells), E B/A 1.84, area B/A 0.535 |
| p_encoder | ×0.1 | encoder | KWS-FC: A ×0.999 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×0.999 (cells), B ×0.999 (cells), E B/A 1.88, area B/A 0.535 |
| p_encoder | ×1 | encoder | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| p_encoder | ×10 | encoder | KWS-FC: A ×1.01 (cells), B ×1 (cells), E B/A 1.36, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1.01 (cells), B ×1.01 (cells), E B/A 1.87, area B/A 0.535 |
| p_relu | ×0.1 | relu | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| p_relu | ×1 | relu | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| p_relu | ×10 | relu | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.87, area B/A 0.535 |
| e_rowdrive | ×0.1 | rowdrive | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| e_rowdrive | ×1 | rowdrive | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| e_rowdrive | ×10 | rowdrive | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| p_ref_mirror | ×0.1 | ref_mirror | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| p_ref_mirror | ×1 | ref_mirror | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| p_ref_mirror | ×10 | ref_mirror | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| a_cell | ×0.1 | cells | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.801<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.534 |
| a_cell | ×1 | cells | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| a_cell | ×10 | cells | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.502<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.804<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.536 |
| a_readout | ×0.1 | readouts | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.503<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.805<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.537 |
| a_readout | ×1 | readouts | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| a_readout | ×10 | readouts | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.5<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.8<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.534 |
| a_encoder | ×0.1 | encoders | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| a_encoder | ×1 | encoders | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| a_encoder | ×10 | encoders | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.5<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.801<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.534 |
| a_ref_mirror | ×0.1 | ref_mirror | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.801<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.534 |
| a_ref_mirror | ×1 | ref_mirror | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.501<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.802<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.535 |
| a_ref_mirror | ×10 | ref_mirror | KWS-FC: A ×1 (cells), B ×1 (cells), E B/A 1.38, area B/A 0.507<br>KWS-TC: A ×1 (cells), B ×1 (cells), E B/A 1.35, area B/A 0.812<br>AE-256S: A ×1 (cells), B ×1 (cells), E B/A 1.88, area B/A 0.541 |

