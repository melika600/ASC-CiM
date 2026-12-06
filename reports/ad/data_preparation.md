# AD data preparation

Cache key: `c0f9eb3cfa2090d9cec9c979801db6a468cd9b8e2d4e3b75c06149dbf58b0ca8`

## Clips per machine ID and split

| Split | Machine ID | Normal | Anomaly |
|---|---|---|---|
| train | 01 | 1000 | 0 |
| train | 02 | 1000 | 0 |
| train | 03 | 1000 | 0 |
| train | 04 | 1000 | 0 |
| train | 05 | 1000 | 0 |
| train | 06 | 1000 | 0 |
| train | 07 | 1000 | 0 |
| train | all | 7000 | 0 |
| test | 01 | 350 | 264 |
| test | 02 | 350 | 265 |
| test | 03 | 350 | 265 |
| test | 04 | 350 | 265 |
| test | all | 1400 | 1059 |

## Vectors

- Per clip: frames 50..249 (200 frames, 6.4 s) give 196 vectors of 5 × 128 = 640 values.
- Training: 6300 clips, 1234800 vectors.
- Validation (the last 10% of the vectors in file order, as Keras `validation_split`): 700 clips, 137200 vectors, starting at `normal_id_07_00000300.wav`.
- Test: 2459 clips, 481964 vectors.

## Checks

- train clip length: 176000 to 176000 samples (344 to 344 frames; 250 needed)
- test clip length: 176000 to 176000 samples (344 to 344 frames; 250 needed)
- files ignored (other machine ID or name pattern): 0
- cache vs fresh extraction: 100 of 100 clips match within atol 1e-12 (100 bit-identical), max abs diff 0
- log-mel of the training vectors, per mel bin: mean -62.73 to -5.64 dB, std 3.18 to 6.37 dB
- input clip (99.9th percentile of |normalized training vectors|): global 3.755, per mel bin 3.187 to 5.409

## Archives

- dev: `dev_data_ToyCar.zip`, 1816443231 bytes, MD5 `4dec75ca8d9f666aa9e4c1894a740501` (verified against Zenodo), SHA-256 `f9ba027260be6daad6203d3d2491949cd0b78c9cb20ca52529ef955377536617`, https://zenodo.org/record/3678171/files/dev_data_ToyCar.zip?download=1
- additional_train: `eval_data_train_ToyCar.zip`, 861354584 bytes, MD5 `a5d4ccd498af70b04dd74b644b820006` (verified against Zenodo), SHA-256 `99462b591d5e9d131d6512e905ed3dc81fa5dadc3895feea68fdf83a222b10f9`, https://zenodo.org/record/3727685/files/eval_data_train_ToyCar.zip?download=1

## Deviations from the MLPerf Tiny reference

- Input normalization: per mel bin (128 means and stds, from the training vectors). The reference feeds the log-mel values in dB without normalization; the loss and the anomaly score are then in normalized units. Mode `none` reproduces the reference.
- Log-mel values are computed in float64 and stored as float32; librosa computes in float32.

## Scoring

- Ours, as the reference `01_test.py`: anomaly score of a clip = mean squared reconstruction error over its 196 vectors; AUC and pAUC per machine ID, then the average over IDs.
- The reference feature code keeps frames 50..249 only (`common.py`, "take central part only"), so training and scoring both use the central 6.4 s of each clip. This is the same window the MLPerf Tiny paper describes for the benchmark score.

