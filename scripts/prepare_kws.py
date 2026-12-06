"""Build the KWS feature cache and report class counts.

Usage:
    python scripts/prepare_kws.py [--config configs/kws.yaml] [--force]

Writes a run directory ``runs/<timestamp>_prepare_kws_<suffix>/`` with
``config.yaml`` (including the cache key), ``metrics.json`` (class counts per
part, cache check, excluded clips), ``summary_class_counts.csv``,
``feature_stats.json`` and ``report.md`` (counts and the deviations from the
MLPerf Tiny reference). The features themselves go to ``$ASCIM_DATA/cache/``.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from ascim.data.kws_cache import build_cache, cache_key, verify_cache
from ascim.data.kws_config import KWS_CONFIG_PATH, KwsConfig, data_root, load_kws_config
from ascim.data.audio import read_wav
from ascim.data.kws_splits import KwsFiles, excluded_present, scan_files, speaker_of
from ascim.utils.config import load_hardware
from ascim.utils.logging import get_logger
from ascim.utils.provenance import DEFAULT_RUNS_ROOT, create_run_dir, write_metrics
from ascim.utils.seeding import set_seed

MLPERF_SPLIT_SIZES = {"train": 85511, "validation": 10102, "test": 4890}  # kws_util.py comments


def split_checks(cfg: KwsConfig, files: KwsFiles) -> dict[str, object]:
    """Speaker overlap between splits and the test-archive subset check."""
    speakers = {
        "train": {speaker_of(r) for r in files.train},
        "val": {speaker_of(r) for r in files.val},
        "testing_list": {speaker_of(r) for r in files.official_test},
    }
    test_words = {r for r in files.test if r.split("/", 1)[0] in cfg.dataset.words}
    test_speakers = {speaker_of(r) for r in files.test} - {None}
    return {
        "speaker_overlap_train_val": len(speakers["train"] & speakers["val"]),
        "speaker_overlap_train_testing_list": len(speakers["train"] & speakers["testing_list"]),
        "speaker_overlap_val_testing_list": len(speakers["val"] & speakers["testing_list"]),
        "speaker_overlap_train_test_archive": len(speakers["train"] & test_speakers),
        "speaker_overlap_val_test_archive": len(speakers["val"] & test_speakers),
        "test_archive_word_clips": len(test_words),
        "test_archive_word_clips_in_testing_list": len(test_words & set(files.official_test)),
    }


def excluded_table(cfg: KwsConfig, files: KwsFiles) -> list[dict[str, object]]:
    """Excluded clips found in the main archive: path, speaker, split, class, max and min sample."""
    rows: list[dict[str, object]] = []
    for split, rels in excluded_present(cfg, files).items():
        for rel in rels:
            x = read_wav(files.main_dir / rel, cfg.audio.sample_rate)
            word = rel.split("/", 1)[0]
            rows.append({"clip": rel, "speaker": speaker_of(rel), "split": split,
                         "class": word if word in cfg.dataset.words else "unknown pool",
                         "max": int(x.max()) if x.size else 0,
                         "min": int(x.min()) if x.size else 0})
    return sorted(rows, key=lambda r: str(r["clip"]))


def render_report(cfg: KwsConfig, meta: dict, checks: dict, verify: dict, key: str,
                  excluded: list[dict[str, object]]) -> str:
    """Markdown report: class counts per part, checks and deviations."""
    names = meta["label_names"]
    lines = ["# KWS data preparation", "", f"Cache key: `{key}`", "",
             f"Composition: `{cfg.composition.mode}`, data_seed {cfg.composition.data_seed}", "",
             "## Class counts per part", "",
             "| Part | Seed | Total | " + " | ".join(names) + " |",
             "|---|---|---|" + "---|" * len(names)]
    for part, info in meta["parts"].items():
        counts = [str(info["class_counts"][n]) for n in names]
        lines.append(f"| {part} | {info['seed']} | {info['n']} | " + " | ".join(counts) + " |")
    lines += ["", "## Checks", ""]
    lines += [f"- {k}: {v}" for k, v in checks.items()]
    lines += [f"- cache vs fresh extraction: {verify['n_match']} of {verify['n']} clips match "
              f"within atol {verify['atol']:g} ({verify['n_identical']} bit-identical), "
              f"max abs diff {verify['max_abs_diff']:.3g}"]
    listed = len(cfg.composition.excluded_clips)
    lines += ["", "## Excluded clips", "",
              f"{listed} clip(s) in `composition.excluded_clips`, {len(excluded)} found in the "
              "main archive. They are removed before the unknown subset is drawn. Any other "
              "clip with max <= 0 stops the build with an error.", ""]
    if excluded:
        lines += ["| Clip | Speaker | Split | Class | max | min |", "|---|---|---|---|---|---|"]
        lines += [f"| {e['clip']} | {e['speaker']} | {e['split']} | {e['class']} | {e['max']} | "
                  f"{e['min']} |" for e in excluded]
    lines += ["", "## Deviations from the MLPerf Tiny reference", ""]
    lines += [f"- {d}" for d in cfg.deviations]
    sizes = meta["official_split_sizes"]
    lines += [
        "",
        f"The reference's split sizes ({MLPERF_SPLIT_SIZES['train']} train, "
        f"{MLPERF_SPLIT_SIZES['validation']} validation, {MLPERF_SPLIT_SIZES['test']} test) are "
        "for the TFDS composition (`mlperf_tfds`), so the train and validation sizes above "
        "differ in `balanced` mode. Files found: "
        f"{sizes['train']} train, {sizes['val']} validation, {sizes['testing_list']} in "
        f"testing_list.txt (unused), {sizes['test_archive']} in the test archive. "
        "With the excluded clips removed, the `mlperf_tfds` train size is "
        f"{MLPERF_SPLIT_SIZES['train']} minus the excluded train clips.",
        "",
    ]
    return "\n".join(lines)


def main() -> Path:
    """Build (or reuse) the cache and write the run directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=KWS_CONFIG_PATH)
    parser.add_argument("--force", action="store_true", help="rebuild an existing cache")
    parser.add_argument("--check-clips", type=int, default=100)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    args = parser.parse_args()

    cfg = load_kws_config(args.config)
    set_seed(cfg.composition.data_seed)
    root = data_root(cfg)
    files = scan_files(cfg, root)
    key = cache_key(cfg, files)
    config = {"task": "prepare_kws", "kws": cfg.to_dict(), "cache_key": key,
              "file_list_hash": files.file_list_hash(), "data_root": str(root)}
    run_dir = create_run_dir("prepare_kws", config, cfg.composition.data_seed,
                             runs_root=args.runs_root)
    logger = get_logger(run_dir)
    logger.info("cache key %s", key)

    cache, built = build_cache(cfg, root, files, force=args.force, log=logger.info)
    checks = split_checks(cfg, files)
    verify = verify_cache(cfg, cache, files, n=args.check_clips, seed=cfg.composition.data_seed)
    names = cache.meta["label_names"]
    with (run_dir / "summary_class_counts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["part", "seed", "total", *names])
        for part, info in cache.meta["parts"].items():
            writer.writerow([part, info["seed"], info["n"],
                             *[info["class_counts"][n] for n in names]])
            logger.info("%s (seed %d): %d clips %s", part, info["seed"], info["n"],
                        info["class_counts"])
    cache.input_clip(load_hardware().hw_effects.input_clip.percentile)  # saved in the stats file
    shutil.copy(cache.stats_path, run_dir / cache.stats_path.name)
    excluded = excluded_table(cfg, files)
    report = render_report(cfg, cache.meta, checks, verify, key, excluded)
    (run_dir / "report.md").write_text(report + "\n")
    logger.info("checks: %s", checks)
    logger.info("cache check: %s", verify)
    write_metrics(run_dir, {
        "cache_key": key, "cache_dir": str(cache.directory), "cache_built": built,
        "parts": cache.meta["parts"], "official_split_sizes": cache.meta["official_split_sizes"],
        "checks": checks, "cache_check": verify, "excluded_clips": excluded,
    })
    print(report)
    return run_dir


if __name__ == "__main__":
    main()
