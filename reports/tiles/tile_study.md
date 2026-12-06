# Tile-size study

Tile sizes [64, 128, 256] (rows = cols = size, redundancy = size/16), schemes ['A', 'B']. `configs/models.yaml` is the tile-count oracle for 128 only; the other sizes are checked against independent closed-form counts in the tests.

The sweep accuracies (KWS-FC, KWS-TC) do not depend on the tile size in the current model: a row-split layer is summed losslessly by KCL across its row tiles and quantized once per layer. Only the Scheme B reference-column noise is per tile. No sweep was rerun for this study.

## Tiles per model

| Model | A @ 64 | B @ 64 | A @ 128 | B @ 128 | A @ 256 | B @ 256 |
|---|---|---|---|---|---|---|
| kws_fc | 44 | 22 | 12 | 6 | 6 | 4 |
| kws_tc | 10 | 5 | 5 | 4 | 4 | 4 |
| ae_640 | 134 | 68 | 35 | 18 | 16 | 14 |
| ae_512 | 118 | 60 | 31 | 16 | 14 | 12 |
| ae_256 | 86 | 44 | 23 | 12 | 11 | 10 |
| ae_256s | 54 | 28 | 15 | 8 | 7 | 6 |
| ds_cnn | 100 | 46 | 46 | 26 | 26 | 18 |

## Tile utilization

Classes by programmed weight cells / logical cells of the tile: full ≥ 90 %, half 50–90 %, sparse < 50 %. Physical = weight cells / (tiles × physical rows × physical cols of the scheme).

| Model | Scheme | Tile | Tiles | Full | Half | Sparse | Weight cells / logical | Weight cells / physical |
|---|---|---|---|---|---|---|---|---|
| kws_fc | A | 64 | 44 | 38 | 0 | 6 | 89.5 % | 79.3 % |
| kws_fc | A | 128 | 12 | 9 | 1 | 2 | 82.0 % | 72.7 % |
| kws_fc | A | 256 | 6 | 0 | 4 | 2 | 41.0 % | 36.3 % |
| kws_fc | B | 64 | 22 | 18 | 2 | 2 | 89.5 % | 78.1 % |
| kws_fc | B | 128 | 6 | 4 | 1 | 1 | 82.0 % | 72.1 % |
| kws_fc | B | 256 | 4 | 0 | 1 | 3 | 30.8 % | 27.1 % |
| kws_tc | A | 64 | 10 | 7 | 0 | 3 | 75.0 % | 66.4 % |
| kws_tc | A | 128 | 5 | 0 | 3 | 2 | 37.5 % | 33.2 % |
| kws_tc | A | 256 | 4 | 0 | 0 | 4 | 11.7 % | 10.4 % |
| kws_tc | B | 64 | 5 | 3 | 1 | 1 | 75.0 % | 65.5 % |
| kws_tc | B | 128 | 4 | 0 | 0 | 4 | 23.4 % | 20.6 % |
| kws_tc | B | 256 | 4 | 0 | 0 | 4 | 5.9 % | 5.2 % |
| ae_640 | A | 64 | 134 | 128 | 0 | 6 | 96.3 % | 85.3 % |
| ae_640 | A | 128 | 35 | 32 | 0 | 3 | 92.1 % | 81.6 % |
| ae_640 | A | 256 | 16 | 2 | 12 | 2 | 50.4 % | 44.6 % |
| ae_640 | B | 64 | 68 | 64 | 0 | 4 | 94.9 % | 82.8 % |
| ae_640 | B | 128 | 18 | 16 | 0 | 2 | 89.6 % | 78.8 % |
| ae_640 | B | 256 | 14 | 0 | 4 | 10 | 28.8 % | 25.4 % |
| ae_512 | A | 64 | 118 | 112 | 0 | 6 | 95.8 % | 84.8 % |
| ae_512 | A | 128 | 31 | 28 | 0 | 3 | 91.1 % | 80.7 % |
| ae_512 | A | 256 | 14 | 2 | 10 | 2 | 50.4 % | 44.7 % |
| ae_512 | B | 64 | 60 | 56 | 0 | 4 | 94.2 % | 82.2 % |
| ae_512 | B | 128 | 16 | 14 | 0 | 2 | 88.3 % | 77.6 % |
| ae_512 | B | 256 | 12 | 0 | 4 | 8 | 29.4 % | 26.0 % |
| ae_256 | A | 64 | 86 | 80 | 0 | 6 | 94.2 % | 83.4 % |
| ae_256 | A | 128 | 23 | 20 | 0 | 3 | 88.0 % | 78.0 % |
| ae_256 | A | 256 | 11 | 1 | 8 | 2 | 46.0 % | 40.8 % |
| ae_256 | B | 64 | 44 | 40 | 0 | 4 | 92.0 % | 80.4 % |
| ae_256 | B | 128 | 12 | 10 | 0 | 2 | 84.4 % | 74.2 % |
| ae_256 | B | 256 | 10 | 0 | 2 | 8 | 25.3 % | 22.3 % |
| ae_256s | A | 64 | 54 | 48 | 0 | 6 | 90.7 % | 80.4 % |
| ae_256s | A | 128 | 15 | 12 | 0 | 3 | 81.7 % | 72.3 % |
| ae_256s | A | 256 | 7 | 1 | 4 | 2 | 43.8 % | 38.8 % |
| ae_256s | B | 64 | 28 | 24 | 0 | 4 | 87.5 % | 76.4 % |
| ae_256s | B | 128 | 8 | 6 | 0 | 2 | 76.6 % | 67.3 % |
| ae_256s | B | 256 | 6 | 0 | 2 | 4 | 25.5 % | 22.5 % |
| ds_cnn | A | 64 | 100 | 9 | 0 | 91 | 10.8 % | 9.5 % |
| ds_cnn | A | 128 | 46 | 0 | 4 | 42 | 5.8 % | 5.2 % |
| ds_cnn | A | 256 | 26 | 0 | 0 | 26 | 2.6 % | 2.3 % |
| ds_cnn | B | 64 | 46 | 4 | 1 | 41 | 11.7 % | 10.2 % |
| ds_cnn | B | 128 | 26 | 0 | 0 | 26 | 5.2 % | 4.5 % |
| ds_cnn | B | 256 | 18 | 0 | 0 | 18 | 1.9 % | 1.6 % |

## Fabric fit

Fit by tile count, no tile reuse; pairs are one KWS candidate plus one AE candidate. A budget counts tiles of the listed size, so the logical cells (tiles × size²) give the comparison at equal area. Input encoders = inputs of the first layer only (hidden layers take their streams from the previous readouts). Row drivers = physical crossbar rows that carry a stream, over all tiles (both rows of a Scheme A pair; a column-split layer drives the rows of every column tile).

Readout assumptions: with the M8/KCL combiner a row-split layer has one readout per output column, after the combiner, so readouts = Σ n_out over the layers (the same for both schemes and every tile size). The alternative column counts one readout per tile column, with the streams combined after the readout. Scheme B reference columns (one per tile) are listed on their own and are not counted as readouts: whether they need a readout is an open circuit question (the subtraction can be done in the current domain before the readout).

| Model(s) | Scheme | Tile | Tiles | Fits 4 (2×2) | Fits 16 (4×4) | Fits 24 | Fits 32 | Input encoders | Row drivers | Readouts | Alternative: readout per tile, streams combined after readout | Reference columns | Logical cells |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kws_fc | A | 64 | 44 | no | no | no | no | 490 | 2728 | 268 | 2608 | 0 | 180,224 |
| kws_fc | A | 128 | 12 | no | yes | yes | yes | 490 | 1492 | 268 | 1304 | 0 | 196,608 |
| kws_fc | A | 256 | 6 | no | yes | yes | yes | 490 | 1492 | 268 | 652 | 0 | 393,216 |
| kws_fc | B | 64 | 22 | no | no | yes | yes | 490 | 1364 | 268 | 1304 | 22 | 90,112 |
| kws_fc | B | 128 | 6 | no | yes | yes | yes | 490 | 746 | 268 | 652 | 6 | 98,304 |
| kws_fc | B | 256 | 4 | yes | yes | yes | yes | 490 | 746 | 268 | 396 | 4 | 262,144 |
| kws_tc | A | 64 | 10 | no | yes | yes | yes | 100 | 584 | 204 | 536 | 0 | 40,960 |
| kws_tc | A | 128 | 5 | no | yes | yes | yes | 100 | 584 | 204 | 268 | 0 | 81,920 |
| kws_tc | A | 256 | 4 | yes | yes | yes | yes | 100 | 584 | 204 | 204 | 0 | 262,144 |
| kws_tc | B | 64 | 5 | no | yes | yes | yes | 100 | 292 | 204 | 268 | 5 | 20,480 |
| kws_tc | B | 128 | 4 | yes | yes | yes | yes | 100 | 292 | 204 | 204 | 4 | 65,536 |
| kws_tc | B | 256 | 4 | yes | yes | yes | yes | 100 | 292 | 204 | 204 | 4 | 262,144 |
| ae_640 | A | 64 | 134 | no | no | no | no | 640 | 8480 | 1672 | 8352 | 0 | 548,864 |
| ae_640 | A | 128 | 35 | no | no | no | no | 640 | 4368 | 1672 | 4240 | 0 | 573,440 |
| ae_640 | A | 256 | 16 | no | yes | yes | yes | 640 | 3856 | 1672 | 2184 | 0 | 1,048,576 |
| ae_640 | B | 64 | 68 | no | no | no | no | 640 | 4240 | 1672 | 4240 | 68 | 278,528 |
| ae_640 | B | 128 | 18 | no | no | yes | yes | 640 | 2184 | 1672 | 2184 | 18 | 294,912 |
| ae_640 | B | 256 | 14 | no | yes | yes | yes | 640 | 1928 | 1672 | 1928 | 14 | 917,504 |
| ae_512 | A | 64 | 118 | no | no | no | no | 512 | 7456 | 1544 | 7328 | 0 | 483,328 |
| ae_512 | A | 128 | 31 | no | no | no | yes | 512 | 3856 | 1544 | 3728 | 0 | 507,904 |
| ae_512 | A | 256 | 14 | no | yes | yes | yes | 512 | 3344 | 1544 | 1928 | 0 | 917,504 |
| ae_512 | B | 64 | 60 | no | no | no | no | 512 | 3728 | 1544 | 3728 | 60 | 245,760 |
| ae_512 | B | 128 | 16 | no | yes | yes | yes | 512 | 1928 | 1544 | 1928 | 16 | 262,144 |
| ae_512 | B | 256 | 12 | no | yes | yes | yes | 512 | 1672 | 1544 | 1672 | 12 | 786,432 |
| ae_256 | A | 64 | 86 | no | no | no | no | 256 | 5408 | 1288 | 5280 | 0 | 352,256 |
| ae_256 | A | 128 | 23 | no | no | yes | yes | 256 | 2832 | 1288 | 2704 | 0 | 376,832 |
| ae_256 | A | 256 | 11 | no | yes | yes | yes | 256 | 2576 | 1288 | 1416 | 0 | 720,896 |
| ae_256 | B | 64 | 44 | no | no | no | no | 256 | 2704 | 1288 | 2704 | 44 | 180,224 |
| ae_256 | B | 128 | 12 | no | yes | yes | yes | 256 | 1416 | 1288 | 1416 | 12 | 196,608 |
| ae_256 | B | 256 | 10 | no | yes | yes | yes | 256 | 1288 | 1288 | 1288 | 10 | 655,360 |
| ae_256s | A | 64 | 54 | no | no | no | no | 256 | 3360 | 776 | 3232 | 0 | 221,184 |
| ae_256s | A | 128 | 15 | no | yes | yes | yes | 256 | 1808 | 776 | 1680 | 0 | 245,760 |
| ae_256s | A | 256 | 7 | no | yes | yes | yes | 256 | 1552 | 776 | 904 | 0 | 458,752 |
| ae_256s | B | 64 | 28 | no | no | no | yes | 256 | 1680 | 776 | 1680 | 28 | 114,688 |
| ae_256s | B | 128 | 8 | no | yes | yes | yes | 256 | 904 | 776 | 904 | 8 | 131,072 |
| ae_256s | B | 256 | 6 | no | yes | yes | yes | 256 | 776 | 776 | 776 | 6 | 393,216 |
| ds_cnn | A | 64 | 100 | no | no | no | no | 40 | 5328 | 588 | 920 | 0 | 409,600 |
| ds_cnn | A | 128 | 46 | no | no | no | no | 40 | 5328 | 588 | 588 | 0 | 753,664 |
| ds_cnn | A | 256 | 26 | no | no | no | yes | 40 | 5328 | 588 | 588 | 0 | 1,703,936 |
| ds_cnn | B | 64 | 46 | no | no | no | no | 40 | 2664 | 588 | 588 | 46 | 188,416 |
| ds_cnn | B | 128 | 26 | no | no | no | yes | 40 | 2664 | 588 | 588 | 26 | 425,984 |
| ds_cnn | B | 256 | 18 | no | no | yes | yes | 40 | 2664 | 588 | 588 | 18 | 1,179,648 |
| kws_fc + ae_512 | A | 64 | 162 | no | no | no | no | 1002 | 10184 | 1812 | 9936 | 0 | 663,552 |
| kws_fc + ae_512 | A | 128 | 43 | no | no | no | no | 1002 | 5348 | 1812 | 5032 | 0 | 704,512 |
| kws_fc + ae_512 | A | 256 | 20 | no | no | yes | yes | 1002 | 4836 | 1812 | 2580 | 0 | 1,310,720 |
| kws_fc + ae_512 | B | 64 | 82 | no | no | no | no | 1002 | 5092 | 1812 | 5032 | 82 | 335,872 |
| kws_fc + ae_512 | B | 128 | 22 | no | no | yes | yes | 1002 | 2674 | 1812 | 2580 | 22 | 360,448 |
| kws_fc + ae_512 | B | 256 | 16 | no | yes | yes | yes | 1002 | 2418 | 1812 | 2068 | 16 | 1,048,576 |
| kws_fc + ae_256 | A | 64 | 130 | no | no | no | no | 746 | 8136 | 1556 | 7888 | 0 | 532,480 |
| kws_fc + ae_256 | A | 128 | 35 | no | no | no | no | 746 | 4324 | 1556 | 4008 | 0 | 573,440 |
| kws_fc + ae_256 | A | 256 | 17 | no | no | yes | yes | 746 | 4068 | 1556 | 2068 | 0 | 1,114,112 |
| kws_fc + ae_256 | B | 64 | 66 | no | no | no | no | 746 | 4068 | 1556 | 4008 | 66 | 270,336 |
| kws_fc + ae_256 | B | 128 | 18 | no | no | yes | yes | 746 | 2162 | 1556 | 2068 | 18 | 294,912 |
| kws_fc + ae_256 | B | 256 | 14 | no | yes | yes | yes | 746 | 2034 | 1556 | 1684 | 14 | 917,504 |
| kws_fc + ae_256s | A | 64 | 98 | no | no | no | no | 746 | 6088 | 1044 | 5840 | 0 | 401,408 |
| kws_fc + ae_256s | A | 128 | 27 | no | no | no | yes | 746 | 3300 | 1044 | 2984 | 0 | 442,368 |
| kws_fc + ae_256s | A | 256 | 13 | no | yes | yes | yes | 746 | 3044 | 1044 | 1556 | 0 | 851,968 |
| kws_fc + ae_256s | B | 64 | 50 | no | no | no | no | 746 | 3044 | 1044 | 2984 | 50 | 204,800 |
| kws_fc + ae_256s | B | 128 | 14 | no | yes | yes | yes | 746 | 1650 | 1044 | 1556 | 14 | 229,376 |
| kws_fc + ae_256s | B | 256 | 10 | no | yes | yes | yes | 746 | 1522 | 1044 | 1172 | 10 | 655,360 |
| kws_tc + ae_512 | A | 64 | 128 | no | no | no | no | 612 | 8040 | 1748 | 7864 | 0 | 524,288 |
| kws_tc + ae_512 | A | 128 | 36 | no | no | no | no | 612 | 4440 | 1748 | 3996 | 0 | 589,824 |
| kws_tc + ae_512 | A | 256 | 18 | no | no | yes | yes | 612 | 3928 | 1748 | 2132 | 0 | 1,179,648 |
| kws_tc + ae_512 | B | 64 | 65 | no | no | no | no | 612 | 4020 | 1748 | 3996 | 65 | 266,240 |
| kws_tc + ae_512 | B | 128 | 20 | no | no | yes | yes | 612 | 2220 | 1748 | 2132 | 20 | 327,680 |
| kws_tc + ae_512 | B | 256 | 16 | no | yes | yes | yes | 612 | 1964 | 1748 | 1876 | 16 | 1,048,576 |
| kws_tc + ae_256 | A | 64 | 96 | no | no | no | no | 356 | 5992 | 1492 | 5816 | 0 | 393,216 |
| kws_tc + ae_256 | A | 128 | 28 | no | no | no | yes | 356 | 3416 | 1492 | 2972 | 0 | 458,752 |
| kws_tc + ae_256 | A | 256 | 15 | no | yes | yes | yes | 356 | 3160 | 1492 | 1620 | 0 | 983,040 |
| kws_tc + ae_256 | B | 64 | 49 | no | no | no | no | 356 | 2996 | 1492 | 2972 | 49 | 200,704 |
| kws_tc + ae_256 | B | 128 | 16 | no | yes | yes | yes | 356 | 1708 | 1492 | 1620 | 16 | 262,144 |
| kws_tc + ae_256 | B | 256 | 14 | no | yes | yes | yes | 356 | 1580 | 1492 | 1492 | 14 | 917,504 |
| kws_tc + ae_256s | A | 64 | 64 | no | no | no | no | 356 | 3944 | 980 | 3768 | 0 | 262,144 |
| kws_tc + ae_256s | A | 128 | 20 | no | no | yes | yes | 356 | 2392 | 980 | 1948 | 0 | 327,680 |
| kws_tc + ae_256s | A | 256 | 11 | no | yes | yes | yes | 356 | 2136 | 980 | 1108 | 0 | 720,896 |
| kws_tc + ae_256s | B | 64 | 33 | no | no | no | no | 356 | 1972 | 980 | 1948 | 33 | 135,168 |
| kws_tc + ae_256s | B | 128 | 12 | no | yes | yes | yes | 356 | 1196 | 980 | 1108 | 12 | 196,608 |
| kws_tc + ae_256s | B | 256 | 10 | no | yes | yes | yes | 356 | 1068 | 980 | 980 | 10 | 655,360 |

## Configurable tile

Physical tile that runs either scheme: interleaved G+/G− rows for Scheme A inside the logical rows, plus the Scheme B reference column.

| Tile | Physical rows × cols (superset) |
|---|---|
| 64 | 68×69 |
| 128 | 136×137 |
| 256 | 272×273 |

## Column current

Worst case per column = inputs × G_max × V_read with every input fully on. In Scheme A the two rows of a pair are driven by complementary streams (duty d and 1 − d), so a pair conducts at most max(G+, G−) ≤ G_max and counts once, as a Scheme B cell does. The value with both rows of every pair on (rows × G_max) is listed only as an upper bound. **The combined current after the M8/KCL combiner is the binding value** (one readout per output column of a row-split layer). **The combined value does not depend on the tile size; only the per-tile value does.** A column is flagged above modulator_i_max / current_scale. Values are in µS (column conductance) until `circuit.v_read` is set; currents in µA are then conductance × V_read.

Inputs (`configs/hardware.yaml`): g_lrs_uS = 160.0, g_hrs_uS = 13.8, v_read = not evaluated, modulator_i_max = not evaluated, current_scale = not evaluated, stream_encoding = not evaluated.
Missing for the worst case: circuit.v_read, circuit.modulator_i_max, circuit.current_scale. Missing for the typical case: circuit.v_read, circuit.modulator_i_max, circuit.current_scale, circuit.stream_encoding.

| Model | Scheme | Tile | Inputs per tile column (max) | Per tile column, worst (µS) | Inputs per combined column (max) | Combined, worst (µS) — binding | Combined, both rows on (µS) — upper bound only | Combined, worst (µA) — binding | Flagged combined columns | Combined, typical (µS) |
|---|---|---|---|---|---|---|---|---|---|---|
| kws_fc | A | 64 | 32 | 5120 | 490 | 78400 | 156800 | not evaluated | not evaluated | not evaluated |
| kws_fc | B | 64 | 64 | 10240 | 490 | 78400 | 78400 | not evaluated | not evaluated | not evaluated |
| kws_fc | A | 128 | 64 | 10240 | 490 | 78400 | 156800 | not evaluated | not evaluated | not evaluated |
| kws_fc | B | 128 | 128 | 20480 | 490 | 78400 | 78400 | not evaluated | not evaluated | not evaluated |
| kws_fc | A | 256 | 128 | 20480 | 490 | 78400 | 156800 | not evaluated | not evaluated | not evaluated |
| kws_fc | B | 256 | 256 | 40960 | 490 | 78400 | 78400 | not evaluated | not evaluated | not evaluated |
| kws_tc | A | 64 | 32 | 5120 | 100 | 16000 | 32000 | not evaluated | not evaluated | not evaluated |
| kws_tc | B | 64 | 64 | 10240 | 100 | 16000 | 16000 | not evaluated | not evaluated | not evaluated |
| kws_tc | A | 128 | 64 | 10240 | 100 | 16000 | 32000 | not evaluated | not evaluated | not evaluated |
| kws_tc | B | 128 | 100 | 16000 | 100 | 16000 | 16000 | not evaluated | not evaluated | not evaluated |
| kws_tc | A | 256 | 100 | 16000 | 100 | 16000 | 32000 | not evaluated | not evaluated | not evaluated |
| kws_tc | B | 256 | 100 | 16000 | 100 | 16000 | 16000 | not evaluated | not evaluated | not evaluated |
| ae_640 | A | 64 | 32 | 5120 | 640 | 102400 | 204800 | not evaluated | not evaluated | not evaluated |
| ae_640 | B | 64 | 64 | 10240 | 640 | 102400 | 102400 | not evaluated | not evaluated | not evaluated |
| ae_640 | A | 128 | 64 | 10240 | 640 | 102400 | 204800 | not evaluated | not evaluated | not evaluated |
| ae_640 | B | 128 | 128 | 20480 | 640 | 102400 | 102400 | not evaluated | not evaluated | not evaluated |
| ae_640 | A | 256 | 128 | 20480 | 640 | 102400 | 204800 | not evaluated | not evaluated | not evaluated |
| ae_640 | B | 256 | 256 | 40960 | 640 | 102400 | 102400 | not evaluated | not evaluated | not evaluated |
| ae_512 | A | 64 | 32 | 5120 | 512 | 81920 | 163840 | not evaluated | not evaluated | not evaluated |
| ae_512 | B | 64 | 64 | 10240 | 512 | 81920 | 81920 | not evaluated | not evaluated | not evaluated |
| ae_512 | A | 128 | 64 | 10240 | 512 | 81920 | 163840 | not evaluated | not evaluated | not evaluated |
| ae_512 | B | 128 | 128 | 20480 | 512 | 81920 | 81920 | not evaluated | not evaluated | not evaluated |
| ae_512 | A | 256 | 128 | 20480 | 512 | 81920 | 163840 | not evaluated | not evaluated | not evaluated |
| ae_512 | B | 256 | 256 | 40960 | 512 | 81920 | 81920 | not evaluated | not evaluated | not evaluated |
| ae_256 | A | 64 | 32 | 5120 | 256 | 40960 | 81920 | not evaluated | not evaluated | not evaluated |
| ae_256 | B | 64 | 64 | 10240 | 256 | 40960 | 40960 | not evaluated | not evaluated | not evaluated |
| ae_256 | A | 128 | 64 | 10240 | 256 | 40960 | 81920 | not evaluated | not evaluated | not evaluated |
| ae_256 | B | 128 | 128 | 20480 | 256 | 40960 | 40960 | not evaluated | not evaluated | not evaluated |
| ae_256 | A | 256 | 128 | 20480 | 256 | 40960 | 81920 | not evaluated | not evaluated | not evaluated |
| ae_256 | B | 256 | 256 | 40960 | 256 | 40960 | 40960 | not evaluated | not evaluated | not evaluated |
| ae_256s | A | 64 | 32 | 5120 | 256 | 40960 | 81920 | not evaluated | not evaluated | not evaluated |
| ae_256s | B | 64 | 64 | 10240 | 256 | 40960 | 40960 | not evaluated | not evaluated | not evaluated |
| ae_256s | A | 128 | 64 | 10240 | 256 | 40960 | 81920 | not evaluated | not evaluated | not evaluated |
| ae_256s | B | 128 | 128 | 20480 | 256 | 40960 | 40960 | not evaluated | not evaluated | not evaluated |
| ae_256s | A | 256 | 128 | 20480 | 256 | 40960 | 81920 | not evaluated | not evaluated | not evaluated |
| ae_256s | B | 256 | 256 | 40960 | 256 | 40960 | 40960 | not evaluated | not evaluated | not evaluated |
| ds_cnn | A | 64 | 32 | 5120 | 64 | 10240 | 20480 | not evaluated | not evaluated | not evaluated |
| ds_cnn | B | 64 | 64 | 10240 | 64 | 10240 | 10240 | not evaluated | not evaluated | not evaluated |
| ds_cnn | A | 128 | 64 | 10240 | 64 | 10240 | 20480 | not evaluated | not evaluated | not evaluated |
| ds_cnn | B | 128 | 64 | 10240 | 64 | 10240 | 10240 | not evaluated | not evaluated | not evaluated |
| ds_cnn | A | 256 | 64 | 10240 | 64 | 10240 | 20480 | not evaluated | not evaluated | not evaluated |
| ds_cnn | B | 256 | 64 | 10240 | 64 | 10240 | 10240 | not evaluated | not evaluated | not evaluated |

### Scheme A / Scheme B, total over all active columns

Ratio of the total conductance. Worst case: one G_max per input in both schemes; Scheme B adds its reference columns at (G_min + G_max)/2. Typical: per pair d·G+ + (1 − d)·G− in Scheme A; d·G per cell plus the reference column in Scheme B; it needs the stream encoding and trained weights.

| Model | Tile | A total, worst (µS) | B total, worst (µS) | A / B, worst | A / B, typical |
|---|---|---|---|---|---|
| kws_fc | 64 | 12902400 | 13020932 | 0.99 | not evaluated |
| kws_fc | 128 | 12902400 | 12967227 | 1.00 | not evaluated |
| kws_fc | 256 | 12902400 | 12967227 | 1.00 | not evaluated |
| kws_tc | 64 | 2457600 | 2482975 | 0.99 | not evaluated |
| kws_tc | 128 | 2457600 | 2482975 | 0.99 | not evaluated |
| kws_tc | 256 | 2457600 | 2482975 | 0.99 | not evaluated |
| ae_640 | 64 | 42270720 | 42639176 | 0.99 | not evaluated |
| ae_640 | 128 | 42270720 | 42460510 | 1.00 | not evaluated |
| ae_640 | 256 | 42270720 | 42438263 | 1.00 | not evaluated |
| ae_512 | 64 | 37027840 | 37351803 | 0.99 | not evaluated |
| ae_512 | 128 | 37027840 | 37195383 | 1.00 | not evaluated |
| ae_512 | 256 | 37027840 | 37173137 | 1.00 | not evaluated |
| ae_256 | 64 | 26542080 | 26777058 | 0.99 | not evaluated |
| ae_256 | 128 | 26542080 | 26665130 | 1.00 | not evaluated |
| ae_256 | 256 | 26542080 | 26654007 | 1.00 | not evaluated |
| ae_256s | 64 | 16056320 | 16202312 | 0.99 | not evaluated |
| ae_256s | 128 | 16056320 | 16134878 | 1.00 | not evaluated |
| ae_256s | 256 | 16056320 | 16123754 | 1.00 | not evaluated |
| ds_cnn | 64 | 3522560 | 3754062 | 0.94 | not evaluated |
| ds_cnn | 128 | 3522560 | 3754062 | 0.94 | not evaluated |
| ds_cnn | 256 | 3522560 | 3754062 | 0.94 | not evaluated |

