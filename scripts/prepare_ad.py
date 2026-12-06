"""Build the anomaly-detection feature cache and report clip counts.

Usage:
    python scripts/prepare_ad.py [--config configs/ad.yaml] [--force]

Writes a run directory ``runs/<timestamp>_prepare_ad_<suffix>/`` with
``config.yaml`` (including the cache key), ``metrics.json`` (clip counts per
machine ID and split, the train/validation split, clip lengths, cache check),
``summary_clip_counts.csv``, ``feature_stats.json`` and ``report.md`` (counts,
checks and the deviations from the MLPerf Tiny reference). The features
themselves go to ``$ASCIM_DATA/cache/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

from ascim.data.ad_cache import build_cache, cache_key, verify_cache
from ascim.data.ad_config import AD_CONFIG_PATH, AdConfig, data_root, load_ad_config
from ascim.data.ad_splits import AdFiles, scan_files
from ascim.data.audio import wav_frames
from ascim.utils.config import load_hardware
from ascim.utils.logging import get_logger
from ascim.utils.provenance import DEFAULT_RUNS_ROOT, create_run_dir, write_metrics
from ascim.utils.seeding import set_seed

MANIFEST = "ad_download_manifest.json"   # written by scripts/download_ad.py


def clip_lengths(files: AdFiles) -> dict[str, dict[str, int]]:
    """Shortest and longest clip per split, in samples."""
    out = {}
    for split, clips in (("train", files.train), ("test", files.test)):
        lengths = [wav_frames(files.path(split, c)) for c in clips]
        out[split] = {"min_samples": min(lengths), "max_samples": max(lengths)}
    return out


def render_report(cfg: AdConfig, meta: dict[str, Any], lengths: dict, verify: dict, key: str,
                  stats: dict[str, Any], archives: dict[str, Any] | None) -> str:
    """Markdown report: clip counts per machine ID and split, checks and deviations."""
    feat, split = cfg.features, meta["split"]
    lines = ["# AD data preparation", "", f"Cache key: `{key}`", "",
             "## Clips per machine ID and split", "",
             "| Split | Machine ID | Normal | Anomaly |", "|---|---|---|---|"]
    for name, per_id in meta["clip_counts"].items():
        for machine_id, row in per_id.items():
            lines.append(f"| {name} | {int(machine_id):02d} | {row['normal']} | {row['anomaly']} |")
        lines.append(f"| {name} | all | {sum(r['normal'] for r in per_id.values())} | "
                     f"{sum(r['anomaly'] for r in per_id.values())} |")
    lines += [
        "", "## Vectors", "",
        f"- Per clip: frames {feat.frame_start}..{feat.frame_stop - 1} "
        f"({feat.n_clip_frames} frames, {feat.n_clip_frames * feat.hop_length / feat.sample_rate:g}"
        f" s) give {feat.vectors_per_clip} vectors of {feat.frames} × {feat.n_mels} = "
        f"{feat.n_inputs} values.",
        f"- Training: {split['train_clips']} clips, {split['train_vectors']} vectors.",
        f"- Validation (the last {cfg.split.validation_fraction:.0%} of the vectors in file "
        f"order, as Keras `validation_split`): {split['val_clips']} clips, "
        f"{split['val_vectors']} vectors, starting at `{split['val_first_clip']}`.",
        f"- Test: {split['test_clips']} clips, {split['test_vectors']} vectors.",
        "", "## Checks", "",
    ]
    lines += [f"- {name} clip length: {v['min_samples']} to {v['max_samples']} samples "
              f"({feat.n_frames(v['min_samples'])} to {feat.n_frames(v['max_samples'])} frames; "
              f"{feat.frame_stop} needed)" for name, v in lengths.items()]
    lines += [
        f"- files ignored (other machine ID or name pattern): {meta['ignored_files']}",
        f"- cache vs fresh extraction: {verify['n_match']} of {verify['n']} clips match within "
        f"atol {verify['atol']:g} ({verify['n_identical']} bit-identical), max abs diff "
        f"{verify['max_abs_diff']:.3g}",
        f"- log-mel of the training vectors, per mel bin: mean {min(stats['mean']):.2f} to "
        f"{max(stats['mean']):.2f} dB, std {min(stats['std']):.2f} to {max(stats['std']):.2f} dB",
    ]
    clip = next(iter(stats.get("abs_percentiles", {}).values()), None)
    if clip is not None:
        lines.append(f"- input clip ({clip['percentile']:g}th percentile of |normalized training "
                     f"vectors|): global {clip['global']:.3f}, per mel bin "
                     f"{min(clip['per_mel_bin']):.3f} to {max(clip['per_mel_bin']):.3f}")
    lines += ["", "## Archives", ""]
    if archives:
        lines += [f"- {name}: `{a['file']}`, {a['bytes']} bytes, MD5 `{a.get('md5')}` ({'verified against Zenodo' if a.get('md5_verified_against_zenodo') else 'not verified against Zenodo'}), SHA-256 `{a['sha256']}`, {a['url']}"
                  for name, a in archives.items()]
    else:
        lines.append(f"- `{MANIFEST}` not found in the data root.")
    lines += ["", "## Deviations from the MLPerf Tiny reference", ""]
    lines += [f"- {d}" for d in cfg.deviations]
    lines += [
        "", "## Scoring", "",
        "- Ours, as the reference `01_test.py`: anomaly score of a clip = mean squared "
        f"reconstruction error over its {feat.vectors_per_clip} vectors; AUC and pAUC per "
        "machine ID, then the average over IDs.",
        f"- The reference feature code keeps frames {feat.frame_start}..{feat.frame_stop - 1} "
        f"only (`common.py`, \"take central part only\"), so training and scoring both use the "
        f"central {feat.n_clip_frames * feat.hop_length / feat.sample_rate:g} s of each clip. "
        "This is the same window the MLPerf Tiny paper describes for the benchmark score.",
        "",
    ]
    return "\n".join(lines)


def main() -> Path:
    """Build (or reuse) the cache and write the run directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=AD_CONFIG_PATH)
    parser.add_argument("--force", action="store_true", help="rebuild an existing cache")
    parser.add_argument("--check-clips", type=int, default=100)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    args = parser.parse_args()

    cfg = load_ad_config(args.config)
    set_seed(0)
    root = data_root(cfg)
    files = scan_files(cfg, root)
    key = cache_key(cfg, files)
    config = {"task": "prepare_ad", "ad": cfg.to_dict(), "cache_key": key,
              "file_list_hash": files.file_list_hash(), "data_root": str(root)}
    run_dir = create_run_dir("prepare_ad", config, 0, runs_root=args.runs_root)
    logger = get_logger(run_dir)
    logger.info("cache key %s", key)

    lengths = clip_lengths(files)
    cache, built = build_cache(cfg, root, files, force=args.force, log=logger.info)
    verify = verify_cache(cfg, cache, files, n=args.check_clips)
    cache.input_clip(load_hardware().hw_effects.input_clip.percentile)  # saved in the stats file
    shutil.copy(cache.stats_path, run_dir / cache.stats_path.name)
    stats = json.loads(cache.stats_path.read_text())
    manifest_path = root / MANIFEST
    archives = (json.loads(manifest_path.read_text())["archives"]
                if manifest_path.is_file() else None)
    with (run_dir / "summary_clip_counts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "machine_id", "normal", "anomaly"])
        for split, per_id in cache.meta["clip_counts"].items():
            for machine_id, row in per_id.items():
                writer.writerow([split, machine_id, row["normal"], row["anomaly"]])
    report = render_report(cfg, cache.meta, lengths, verify, key, stats, archives)
    (run_dir / "report.md").write_text(report + "\n")
    logger.info("cache check: %s", verify)
    write_metrics(run_dir, {
        "cache_key": key, "cache_dir": str(cache.directory), "cache_built": built,
        "clip_counts": cache.meta["clip_counts"], "split": cache.meta["split"],
        "clip_lengths": lengths, "ignored_files": cache.meta["ignored_files"],
        "cache_check": verify, "archives": archives,
    })
    print(report)
    return run_dir


if __name__ == "__main__":
    main()
