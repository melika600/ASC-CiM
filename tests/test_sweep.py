"""Tests for the sweep runner, hardware-aware fine-tuning and SUSPECT checks."""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from ascim.data.kws_cache import build_cache
from ascim.hw.effects import HwEffects
from ascim.hw.model import build_hw_mlp
from ascim.models.mlp import build_mlp, fold_batchnorm
from ascim.sweep.checks import (
    SuspectRules,
    clip_flags,
    layer_flags,
    load_run_rules,
    monotonic_flags,
)
from ascim.sweep.config import expand_one_at_a_time, load_sweep_config
from ascim.sweep.report import render_findings, within_tolerance
from ascim.sweep.runner import SUMMARY_COLUMNS, summarize
from ascim.train.finetune import FinetuneConfig, calibrate_clips, evaluate_chips, finetune
from ascim.train.loop import flat_part, load_train_config, train_float
from ascim.train.metrics import layer_statistics
from ascim.utils.checkpoint import CheckpointError
from ascim.utils.config import ConfigError, load_hardware, load_models
from ascim.utils.provenance import REPO_ROOT
from ascim.utils.seeding import set_seed
from tests.kws_synth import EXCLUDED, make_dataset, synth_config

HW = load_hardware()
SPEC = load_models(HW)["kws_fc"]
SWEEPS = REPO_ROOT / "configs" / "sweeps"
RULES = load_run_rules()
FT = FinetuneConfig("adam", 1e-4, 100, "last", "cosine", 1e-6)
FT_CONSTANT = FinetuneConfig("adam", 1e-4, 100, "last", "constant", 1e-4)
CPU = torch.device("cpu")
# few threads: on a loaded shared machine the default thread count oversubscribes the CPU
THREADS = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}


# ------------------------------- sweep config ------------------------------- #
def test_scout_and_full_sweep_points() -> None:
    scout = load_sweep_config(SWEEPS / "kws_fc_scout.yaml", HW)
    assert [p.label for p in scout.points] == ["default", "b_out2", "b_out4", "sigma0.1"]
    assert (scout.seeds, scout.schemes, scout.finetune_epochs, scout.n_runs) == (
        (0,), ("A", "B"), 2, 8)
    assert scout.finetune == FT and not scout.eval_every_epoch
    full = load_sweep_config(SWEEPS / "kws_fc_full.yaml", HW)
    labels = [p.label for p in full.points]
    assert labels.count("default") == 1 and len(labels) == len(set(labels)) == 15
    assert labels == ["default", "b_out2", "b_out3", "b_out4", "b_out5", "b_out6",
                      "sigma0.02", "sigma0.05", "sigma0.1", "sigma0.2", "b_w1", "b_w2",
                      "b_in2", "b_in3", "b_in4"]
    assert full.n_runs == 90 and sorted(full.float_runs) == [0, 1, 2]
    d = HW.hw_effects.defaults
    for point in full.points:                                     # one effect varies at a time
        e = point.effects(HW)
        differing = [k for k in ("b_out", "b_in", "b_w", "sigma") if getattr(e, k) != getattr(d, k)]
        assert differing == ([] if point.effect is None else [point.effect])
        assert point.effect is None or getattr(e, point.effect) == point.value
    for epochs in (10, 20):                                       # one file per length (cosine)
        study = load_sweep_config(SWEEPS / f"kws_fc_ft_length{epochs}.yaml", HW)
        assert study.mode == "points" and study.eval_every_epoch
        assert (study.finetune_epochs, study.name) == (epochs, f"kws_fc_ft_length{epochs}")
        assert [p.label for p in study.points] == ["b_w1", "sigma0.2", "b_out2"]
        assert study.n_runs == 6 and study.finetune.schedule == "cosine"
        e = [p.effects(HW) for p in study.points]
        assert [(x.b_w, x.sigma, x.b_out) for x in e] == [(1, 0.0, 8), (3, 0.2, 8), (3, 0.0, 2)]
        assert all(x.weight_range == "mse" and x.clip_mode == "ema_mse" for x in e)


def test_ablation_points_override_the_scaling_options() -> None:
    ablation = load_sweep_config(SWEEPS / "kws_fc_ablation.yaml", HW)
    assert (ablation.n_runs, ablation.seeds, ablation.finetune_epochs) == (18, (0,), 10)
    labels = [p.label for p in ablation.points]
    assert labels[:3] == ["b_out2_ema_percentile_max", "b_out2_ema_mse_max", "b_out2_ema_mse_mse"]
    assert len(set(labels)) == 9
    variants = [("ema_percentile", "max"), ("ema_mse", "max"), ("ema_mse", "mse")]
    for i, point in enumerate(ablation.points):
        e = point.effects(HW)
        assert (e.clip_mode, e.weight_range) == variants[i % 3]
        assert [(e.b_out, e.b_w, e.sigma)] == [[(2, 3, 0.0), (8, 1, 0.0), (8, 3, 0.2)][i // 3]]
        assert dict(point.overrides)["clip_mode"] == e.clip_mode   # recorded in the point


def test_expand_one_at_a_time_skips_the_default_value() -> None:
    points = expand_one_at_a_time({"b_out": [8, 4, 4], "sigma": [0.0]}, HW)
    assert [p.label for p in points] == ["default", "b_out4"]
    with pytest.raises(ConfigError, match="unknown effect"):
        expand_one_at_a_time({"b_x": [1]}, HW)


def test_invalid_sweep_configs(tmp_path: Path) -> None:
    raw = yaml.safe_load((SWEEPS / "kws_fc_scout.yaml").read_text())
    bad = [
        {**raw, "mode": "grid"}, {**raw, "schemes": ["C"]}, {**raw, "seeds": [0, 1]},
        {**raw, "float_epochs_override": 5}, {**raw, "finetune_epochs": -1},
        {**raw, "finetune": {**raw["finetune"], "optimizer": "sgd"}},
        {**raw, "finetune": {**raw["finetune"], "checkpoint": "best_val"}},
        {**raw, "finetune": {**raw["finetune"], "schedule": "step"}},
        {**raw, "finetune": {**raw["finetune"], "lr_end": 1.0}},
        {**raw, "finetune": {k: v for k, v in raw["finetune"].items() if k != "lr_end"}},
        {**raw, "effects": {"b_out": [2.5]}}, {**raw, "effects": {"b_out": [1]}},
        {**raw, "points": [{"b_w": 1}]},
        {**raw, "mode": "points", "effects": None, "points": [{"clip_mode": "max"}]},
        {**raw, "mode": "points", "effects": None, "points": [{"weight_range": "rms"}]},
        {**raw, "mode": "points", "effects": None, "points": [{"b_w_levels_b": "full"}]},
        {k: v for k, v in raw.items() if k != "float_runs"},
    ]
    for i, data in enumerate(bad):
        path = tmp_path / f"bad{i}.yaml"
        path.write_text(yaml.safe_dump(data))
        with pytest.raises(ConfigError):
            load_sweep_config(path, HW)


# ------------------------------- SUSPECT rules ------------------------------- #
def test_run_rules_file() -> None:
    assert RULES == SuspectRules(0.01, 2.0, 1e-3, 0.5, 3.0)


def test_layer_flags() -> None:
    ok = {"layer": "L1", "clip": 4.0, "output_std": 1.0, "fraction_at_clip": 0.01}
    collapsed = {"layer": "L2", "clip": 4.0, "output_std": 0.003, "fraction_at_clip": 0.0}
    saturated = {"layer": "L3", "clip": 4.0, "output_std": 3.9, "fraction_at_clip": 0.6}
    unquantized = {"layer": "L4", "clip": None, "output_std": None, "fraction_at_clip": None}
    assert layer_flags([[ok, unquantized]], RULES) == []
    flags = layer_flags([[ok, collapsed, saturated], [ok, collapsed, ok]], RULES)
    assert flags == ["L2: output std < 0.001 x clip",
                     "L3: more than 50 % of values at the clip limits"]
    assert layer_flags([[{**ok, "output_std": 0.004}]], RULES) == []   # exactly at the limit: ok


def test_runaway_clip_flag() -> None:
    clips = [{"layer": "L1", "start": 5.0, "end": 14.9}, {"layer": "L2", "start": 5.0, "end": 15.5},
             {"layer": "L3", "start": None, "end": None}, {"layer": "L4", "start": 4.0, "end": 0.5}]
    assert clip_flags(clips, RULES) == ["L2: clip grew 3.1x during fine-tuning (limit 3x)"]
    assert clip_flags(clips[:1], RULES) == []


def test_cosine_learning_rate() -> None:
    assert FT.learning_rate(0, 1000) == pytest.approx(1e-4)       # starts at lr
    assert FT.learning_rate(999, 1000) == pytest.approx(1e-6)     # ends at lr_end
    assert FT.learning_rate(500, 1001) == pytest.approx((1e-4 + 1e-6) / 2)
    rates = [FT.learning_rate(s, 50) for s in range(50)]
    assert rates == sorted(rates, reverse=True)
    assert FT_CONSTANT.learning_rate(37, 50) == 1e-4 and FT.learning_rate(0, 1) == 1e-4
    with pytest.raises(ValueError):
        FinetuneConfig("adam", 1e-4, 100, "last", "cosine", 1e-3)


def _point(effect: str | None, mean: float, std: float | None = None, **effects: float) -> dict:
    base = {"b_out": 8, "b_in": 5, "b_w": 3, "sigma": 0.0}
    return {"effect": effect, "effects": {**base, **effects}, "metric_mean": mean,
            "metric_std": std}


def test_monotonic_flags() -> None:
    fine = [_point(None, 0.80), _point("b_out", 0.70, b_out=2), _point("b_out", 0.795, b_out=4),
            _point("sigma", 0.30, sigma=0.2), _point("b_w", 0.5, b_w=1)]
    assert monotonic_flags(fine, RULES) == {}                     # sigma and b_w are not checked
    drop = [_point(None, 0.60), _point("b_out", 0.70, b_out=2), _point("b_out", 0.75, b_out=4)]
    flags = monotonic_flags(drop, RULES)
    assert list(flags) == [0] and "when b_out increases from 4 to 8" in flags[0][0]
    assert "15.00 pp" in flags[0][0]
    # 1.5 pp drop: flagged with a small seed std, not flagged when 2 x std is larger
    small = [_point("b_in", 0.800, 0.002, b_in=4), _point(None, 0.785, 0.002)]
    large = [_point("b_in", 0.800, 0.010, b_in=4), _point(None, 0.785, 0.002)]
    assert list(monotonic_flags(small, RULES)) == [1] and monotonic_flags(large, RULES) == {}
    assert monotonic_flags([_point("b_in", 0.80, b_in=4), _point(None, 0.791)], RULES) == {}
    # only points that differ in that one effect are compared (explicit-points sweeps)
    unrelated = [_point(None, 0.77, b_w=1), _point(None, 0.67, sigma=0.2),
                 _point(None, 0.60, b_out=2)]
    assert monotonic_flags(unrelated, RULES) == {}
    related = [_point(None, 0.70, b_w=1, b_out=4), _point(None, 0.60, b_w=1, b_out=6)]
    assert list(monotonic_flags(related, RULES)) == [1]


# ------------------------------- fine-tuning ------------------------------- #
@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ascim_data_sweep")
    make_dataset(path)
    return path


@pytest.fixture(scope="module")
def float_model(root: Path):  # noqa: ANN201
    """Folded float model trained on the synthetic data, with what a hardware model needs."""
    torch.set_num_threads(4)
    cache, _ = build_cache(synth_config(), root)
    generator = set_seed(0)
    cfg = load_train_config(REPO_ROOT / "configs" / "train" / "kws_fc_float.yaml")
    result = train_float(build_mlp(SPEC, batchnorm=True), cache, cfg, generator, CPU, epochs=6)
    folded = fold_batchnorm(result.model).eval()
    val = flat_part(cache, "val", CPU)
    clip_init = [s["p99_9_abs"] for s in layer_statistics(folded, val[0])]
    return cache, folded.state_dict(), clip_init, cache.input_clip(99.9)


def _run_finetune(float_model, effects: HwEffects, epochs: int, scheme: str = "A",  # noqa: ANN001
                  seed: int = 0, every_epoch: bool = False,
                  ft: FinetuneConfig = FT):  # noqa: ANN202
    cache, state, clip_init, input_clip = float_model
    generator = set_seed(seed)
    model = build_hw_mlp(SPEC, HW, scheme, effects, state=state, clip_init=clip_init,
                         input_clip=input_clip)
    parts = {name: flat_part(cache, name, CPU) for name in ("val", "test")}
    chips = list(HW.hw_effects.eval_noise_seeds())
    before = evaluate_chips(model, parts, chips)
    seen: list[str] = []

    def get_part(name: str):  # noqa: ANN202
        seen.append(name)
        return flat_part(cache, name, CPU)

    on_epoch = (lambda done: {"val": evaluate_chips(model, parts, chips)["val_accuracy"]}
                ) if every_epoch else None
    history = finetune(model, get_part, cache.train_part, ft, generator, epochs, first_epoch=6,
                       on_epoch=on_epoch)
    return model, before, evaluate_chips(model, parts, chips), history, seen


def test_finetune_is_deterministic_and_follows_the_schedule(float_model) -> None:  # noqa: ANN001
    effects = HwEffects.from_defaults(HW, b_w=2, sigma=0.05)
    m1, _, after1, h1, seen = _run_finetune(float_model, effects, 2)
    m2, _, after2, h2, _ = _run_finetune(float_model, effects, 2)
    for a, b in zip(m1.state_dict().values(), m2.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert h1 == h2 and after1 == after2
    # continues the augmented-copy index of the float training (6 float epochs, K = 2)
    assert seen == ["train_aug1", "train_aug2"] and [h["epoch"] for h in h1] == [1, 2]
    assert _run_finetune(float_model, effects, 2, seed=1)[3] != h1
    # evaluating after every epoch does not change the training
    m3, _, _, h3, _ = _run_finetune(float_model, effects, 2, every_epoch=True)
    assert all(torch.equal(a, b) for a, b in
               zip(m1.state_dict().values(), m3.state_dict().values(), strict=True))
    assert h3[1]["val"] == after1["val_accuracy"]
    # cosine: the rate falls to lr_end, and epoch 1 of a 2-epoch run is not a 1-epoch run
    assert h1[0]["lr"] > h1[1]["lr"] and h1[1]["lr"] == pytest.approx(1e-6)
    one = _run_finetune(float_model, effects, 1)
    assert one[3][0]["lr"] == pytest.approx(1e-6) and one[3][0] != h1[0]
    # constant rate: the state after k epochs of a longer run is the k-epoch result
    c2 = _run_finetune(float_model, effects, 2, ft=FT_CONSTANT)
    c1 = _run_finetune(float_model, effects, 1, ft=FT_CONSTANT)
    assert c1[3][0] == c2[3][0] and c2[3][1]["lr"] == 1e-4


def test_calibration_sets_the_clips_from_the_hardware_model(float_model) -> None:  # noqa: ANN001
    cache, state, clip_init, input_clip = float_model
    x = flat_part(cache, "train_aug1", CPU)[0]

    def calibrated(effects: HwEffects, seed: int = 0) -> tuple[list[float], object]:
        set_seed(seed)
        model = build_hw_mlp(SPEC, HW, "B", effects, state=state, clip_init=clip_init,
                             input_clip=input_clip)
        clips = calibrate_clips(model, x, 32, 20, torch.Generator().manual_seed(seed))
        return clips, model

    binary = HwEffects.from_defaults(HW, b_w=1)
    clips, model = calibrated(binary)
    assert clips == [float(l.out_quant.clip) for l in model.layers]
    assert clips == calibrated(binary)[0]                         # deterministic
    assert model.training                                         # mode restored (new models train)
    assert all(l.out_quant._calibration_batches is None for l in model.layers)
    assert all(p.grad is None for p in model.parameters())        # no gradient
    # the start values come from this model's own activations, not from the float statistics
    default_clips, _ = calibrated(HwEffects.from_defaults(HW))
    assert clips != default_clips and clips != clip_init
    low, _ = calibrated(HwEffects.from_defaults(HW, b_out=2))
    assert all(a < b for a, b in zip(low, default_clips, strict=True))   # 3 levels: tighter clip
    # with the calibrated clips the evaluation is not saturated
    parts = {"val": flat_part(cache, "val", CPU)}
    stats = evaluate_chips(model, parts, [0])["val_layers"][0]
    assert all(s["fraction_at_clip"] < 0.5 for s in stats)
    unquantized = build_hw_mlp(SPEC, HW, "B", HwEffects(b_w=3), state=state)
    assert calibrate_clips(unquantized, x, 32, 3, torch.Generator().manual_seed(0)) == [None] * 3


def test_finetune_recovers_accuracy_at_one_bit_weights(float_model) -> None:  # noqa: ANN001
    # the hard regime: scale = max |W| and clips from the float statistics, so the model starts
    # badly and fine-tuning has something to recover (with the MSE scale and calibrated clips
    # binary weights already work on this easy synthetic data)
    effects = HwEffects.from_defaults(HW, b_w=1, weight_range="max", clip_mode="ema_percentile")
    model, before, after, history, _ = _run_finetune(float_model, effects, 4, scheme="B",
                                                     ft=FT_CONSTANT)
    assert before["chip_seeds"] == [None] and len(before["test_accuracy"]) == 1   # no noise
    assert after["val_accuracy"][0] > before["val_accuracy"][0]
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert not model.training                                     # left in eval mode
    for layer in model.layers:                                    # cells stay binary
        assert torch.unique(layer.cells()["main"]).numel() == 2
        assert layer.weight.requires_grad and torch.unique(layer.weight).numel() > 100   # latent


def test_finetune_updates_scales_and_eval_uses_unseen_fixed_chips(float_model) -> None:  # noqa: ANN001
    effects = HwEffects.from_defaults(HW, sigma=0.1)
    cache, state, clip_init, input_clip = float_model
    model, before, after, _, _ = _run_finetune(float_model, effects, 1)
    assert before["chip_seeds"] == after["chip_seeds"] == [0, 1, 2, 3, 4]
    assert len(after["test_accuracy"]) == 5 and len(set(after["test_accuracy"])) > 1
    assert len(after["val_layers"]) == 5 and len(after["val_layers"][0]) == 3
    stats = after["val_layers"][0][0]
    assert set(stats) == {"layer", "clip", "output_std", "fraction_at_clip", "clamped_fraction",
                          "w_absmax", "w_scale_over_max"}
    assert 0 <= stats["clamped_fraction"]["all"] < 0.5 and 0 <= stats["fraction_at_clip"] < 0.5
    clips = [float(l.out_quant.clip) for l in model.layers]
    assert all(abs(c - c0) > 1e-6 for c, c0 in zip(clips, clip_init, strict=True))   # EMA moved
    fresh = build_hw_mlp(SPEC, HW, "A", effects, state=state, clip_init=clip_init,
                         input_clip=input_clip)
    for layer, start in zip(model.layers, fresh.layers, strict=True):
        assert not torch.equal(layer.weight, start.weight)        # latent weights moved
        scale = float(layer.w_absmax)
        layer.refresh_w_absmax()                                  # ... and the scale follows them
        assert float(layer.w_absmax) == scale
    parts = {"val": flat_part(cache, "val", CPU)}
    again = evaluate_chips(model, parts, [0, 1, 2, 3, 4])
    assert again["val_accuracy"] == after["val_accuracy"]         # fixed chips: reproducible
    assert [float(l.out_quant.clip) for l in model.layers] == clips   # frozen in eval


# ------------------------------- summary ------------------------------- #
def _run(scheme: str, point: str, seed: int, before: list[float], after: list[float],
         effect: str | None = None, value: float | None = None, suspect: tuple[str, ...] = (),
         **effects: float) -> dict:
    layers = [[{"layer": "L1", "clip": 4.0, "output_std": 1.0, "fraction_at_clip": 0.02,
                "clamped_fraction": {"all": 0.1} if len(after) > 1 else {},
                "w_scale_over_max": 0.5}]] * len(after)
    return {
        "scheme": scheme, "point": point, "seed": seed, "varied_effect": effect,
        "varied_value": value, "effects": {"b_out": 8, "b_in": 5, "b_w": 3, "sigma": 0.0, **effects},
        "chip_seeds": list(range(len(after))) if len(after) > 1 else [None],
        "float_test_accuracy": 0.80 + 0.01 * seed, "float_val_accuracy": 0.82,
        "test_accuracy_before": sum(before) / len(before),
        "test_accuracy_after": sum(after) / len(after), "val_accuracy_after": 0.8,
        "chip_std_test_after": (torch.tensor(after).std().item() if len(after) > 1 else None),
        "after_finetune": {"val_layers": layers}, "suspect": list(suspect),
        "suspect_before": ["L1: more than 50 % of values at the clip limits"] if seed == 1 else [],
        "clips": [{"layer": "L1", "start": 4.0, "end": 4.0 + seed, "ratio": (4.0 + seed) / 4.0}],
    }


def test_summary_statistics() -> None:
    runs = [
        _run("A", "sigma0.1", 0, [0.50, 0.54], [0.70, 0.74], "sigma", 0.1, sigma=0.1),
        _run("A", "sigma0.1", 1, [0.52, 0.52], [0.75, 0.77], "sigma", 0.1, sigma=0.1),
        _run("A", "default", 0, [0.78], [0.79]), _run("A", "default", 1, [0.79], [0.80]),
        _run("A", "b_out2", 0, [0.2], [0.85], "b_out", 2, ("L1: output std < 0.001 x clip",),
             b_out=2),
        _run("A", "b_out2", 1, [0.2], [0.86], "b_out", 2, b_out=2),
    ]
    rows = {r["point"]: r for r in summarize(runs, RULES)}
    noisy = rows["sigma0.1"]
    assert list(noisy) == SUMMARY_COLUMNS
    assert (noisy["n_seeds"], noisy["n_chips"]) == (2, 2)
    # mean and std across seeds of the per-seed chip mean (0.72, 0.76)
    assert noisy["test_after_mean"] == pytest.approx(0.74)
    assert noisy["test_after_std"] == pytest.approx(torch.tensor([0.72, 0.76]).std().item())
    assert noisy["test_before_mean"] == pytest.approx(0.52) and noisy["test_before_std"] == 0.0
    # drop vs the per-seed float accuracy (0.80, 0.81)
    assert noisy["drop_vs_float_after_pp"] == pytest.approx(100 * ((0.80 - 0.72) + (0.81 - 0.76)) / 2)
    assert noisy["drop_vs_float_before_pp"] == pytest.approx(100 * ((0.80 - 0.52) + (0.81 - 0.52)) / 2)
    # chip-to-chip std is separate: mean over seeds of the std over chips
    expected = 100 * (torch.tensor([0.70, 0.74]).std().item()
                      + torch.tensor([0.75, 0.77]).std().item()) / 2
    assert noisy["chip_std_after_pp"] == pytest.approx(expected)
    assert noisy["clamped_fraction"] == pytest.approx(0.1) and noisy["suspect"] == ""
    assert noisy["fraction_at_clip"] == pytest.approx(0.02)
    assert noisy["clip_ratio_max"] == pytest.approx(1.25) and noisy["w_scale_over_max"] == "0.500"
    # flags of the before evaluation are a separate column
    assert noisy["suspect_before"] == (
        "SUSPECT: seed 1: L1: more than 50 % of values at the clip limits")
    assert rows["default"]["chip_std_after_pp"] is None and rows["default"]["clamped_fraction"] == 0
    # default (b_out 8) is 6 pp below b_out 2: rule (a) flags the default row; the layer flag
    # of seed 0 is kept on its own row
    assert "when b_out increases from 2 to 8" in rows["default"]["suspect"]
    assert rows["b_out2"]["suspect"] == "SUSPECT: seed 0: L1: output std < 0.001 x clip"
    one_seed = summarize(runs[:1], RULES)[0]
    assert one_seed["test_after_std"] is None and one_seed["n_seeds"] == 1


def _row(scheme: str, effect: str | None, value: float | None, after: float, **effects: float) -> dict:
    base = {"b_out": 8, "b_in": 5, "b_w": 3, "sigma": 0.0, **effects}
    return {"scheme": scheme, "point": "default" if effect is None else f"{effect}{value:g}",
            "effect": effect, "value": value, **base, "float_test": 0.81,
            "test_before_mean": after - 0.05, "test_before_std": 0.004, "test_after_mean": after,
            "test_after_std": 0.003, "drop_vs_float_after_pp": 100 * (0.81 - after),
            "chip_std_after_pp": 1.5 if base["sigma"] else None, "suspect_before": "",
            "suspect": "SUSPECT: seed 0: L1: clip grew 3.4x" if value == 2 and scheme == "B" else ""}


def test_findings_numbers() -> None:
    rows = [_row("A", None, None, 0.800), _row("B", None, None, 0.790)]
    for value, a, b in ((2, 0.60, 0.58), (4, 0.795, 0.770), (6, 0.789, 0.785)):
        rows += [_row("A", "b_out", value, a, b_out=value), _row("B", "b_out", value, b, b_out=value)]
    for value, a, b in ((0.05, 0.795, 0.781), (0.1, 0.76, 0.70), (0.2, 0.795, 0.60)):
        rows += [_row("A", "sigma", value, a, sigma=value), _row("B", "sigma", value, b, sigma=value)]
    a_out = [r for r in rows if r["scheme"] == "A" and r["effect"] in ("b_out", None)]
    b_out = [r for r in rows if r["scheme"] == "B" and r["effect"] in ("b_out", None)]
    # A: 6 is 1.1 pp below the default, so only the default (8) qualifies although 4 is close
    assert within_tolerance(a_out, "b_out", 0.01) == 8
    assert within_tolerance(b_out, "b_out", 0.01) == 6            # 78.5 >= 79.0 − 1; 77.0 is not
    a_sigma = [r for r in rows if r["scheme"] == "A" and r["effect"] in ("sigma", None)]
    assert within_tolerance(a_sigma, "sigma", 0.01) == 0.05       # 0.2 is close again, but 0.1 is not
    text = render_findings("demo", rows, 0.01, 3, 10)
    assert "- Float: 81.00" in text
    # next to each result: the gap to the default vs 2× the seed std at that point (0.6 pp)
    assert ("Smallest b_out within 1 pp of the default point: Scheme A: 8 (the default point "
            "itself); Scheme B: 6 (gap to default 0.50 pp, 2× seed std 0.60 pp: gap not larger "
            "than 2× seed std)") in text
    assert ("Largest sigma within 1 pp of the default point: Scheme A: 5 % (gap to default "
            "0.50 pp, 2× seed std 0.60 pp: gap not larger than 2× seed std); Scheme B: 5 % (gap "
            "to default 0.90 pp, 2× seed std 0.60 pp: gap larger than 2× seed std)") in text
    assert "Precision chain" not in text and "## Ablation" not in text
    assert "| 4 | 74.50 ± 0.40 | 79.50 ± 0.30 | – | -0.50 | 72.00 ± 0.40 | 77.00 ± 0.30 | – | -2.00 | +2.50 |" in text
    assert "A − B after fine-tune: from +0.40 pp (at 6) to +2.50 pp (at 4)" in text
    assert "from +1.00 pp (at 0 %) to +19.50 pp (at 20 %)" in text
    assert "- Scheme B, b_out2, after fine-tune: seed 0: L1: clip grew 3.4x" in text
    assert "- none" in render_findings("demo", [r for r in rows if not r["suspect"]], 0.01, 3, 10)


def test_findings_ablation_table_and_precision_chain_line() -> None:
    rows = [_row("A", None, None, 0.800), _row("B", None, None, 0.790)]
    for value, a, b in ((4, 0.770, 0.785), (6, 0.795, 0.789)):
        rows += [_row("A", "b_out", value, a, b_out=value), _row("B", "b_out", value, b, b_out=value)]
    ablation = []
    for scheme, base in (("A", 0.50), ("B", 0.40)):
        for i, (clip, scale) in enumerate((("ema_percentile", "max"), ("ema_mse", "max"),
                                           ("ema_mse", "mse"))):
            for effects in ({"b_out": 2}, {"sigma": 0.2}):
                row = _row(scheme, None, None, base + 0.1 * i, **effects)
                row |= {"point": "x", "clip_mode": clip, "weight_range": scale, "n_seeds": 1,
                        "test_before_std": None, "test_after_std": None, "suspect": ""}
                if (i, scheme) == (0, "B") and "b_out" in effects:
                    row["suspect"] = "SUSPECT: seed 0: L3: clip grew 91.2x"
                ablation.append(row)
    text = render_findings("demo", rows, 0.01, 3, 10, ablation, "KWS-FC")
    assert ("- Precision chain: b_out ≥ 6 (A) / 4 (B) within 1 pp → required readout ENOB "
            "for KWS-FC") in text
    assert ("| Point | Scheme | (ema_percentile, max) before | (ema_percentile, max) after | "
            "(ema_mse, max) before | (ema_mse, max) after | (ema_mse, mse) before | "
            "(ema_mse, mse) after |") in text
    assert "| b_out 2 | A | 45.00 | 50.00 | 55.00 | 60.00 | 65.00 | 70.00 |" in text
    assert "| b_out 2 | B | 35.00 | 40.00 (SUSPECT) | 45.00 | 50.00 | 55.00 | 60.00 |" in text
    assert "| sigma 20 % | B | 35.00 | 40.00 | 45.00 | 50.00 | 55.00 | 60.00 |" in text
    assert "- Ablation, Scheme B, x, after fine-tune: seed 0: L3: clip grew 91.2x" in text
    assert "- none" not in text


def test_findings_model_comparison_and_notes() -> None:
    def sweep(default_a: float, default_b: float, drop: float) -> list[dict]:
        rows = [_row("A", None, None, default_a), _row("B", None, None, default_b)]
        for value, a, b in ((4, default_a - drop, default_b - 0.02), (6, default_a, default_b)):
            rows += [_row("A", "b_out", value, a, b_out=value),
                     _row("B", "b_out", value, b, b_out=value)]
        for value, a, b in ((0.05, default_a - 0.005, default_b - 0.03),):
            rows += [_row("A", "sigma", value, a, sigma=value),
                     _row("B", "sigma", value, b, sigma=value)]
        return rows
    tc, fc = sweep(0.80, 0.79, 0.005), sweep(0.78, 0.77, 0.05)
    comparison = [{"label": "KWS-TC", "rows": tc, "tiles": {"A": 5, "B": 4}, "passes": 20},
                  {"label": "KWS-FC", "rows": fc, "tiles": {"A": 12, "B": 6}, "passes": 1}]
    text = render_findings("demo", tc, 0.01, 3, 10, None, "KWS-TC", comparison,
                           ["Cell noise: the 20 windows share one noise instance per chip."])
    assert "- Cell noise: the 20 windows share one noise instance per chip." in text
    assert "## KWS-TC vs KWS-FC" in text
    assert ("| Model | Scheme | Float | Default point, after | Drop below float (pp) | Smallest "
            "b_out within 1 pp | Largest sigma within 1 pp | Tiles | Passes per inference |") in text
    assert "| KWS-TC | A | 81.00 | 80.00 ± 0.30 | 1.00 | 4 | 5 % | 5 | 20 |" in text
    assert "| KWS-TC | B | 81.00 | 79.00 ± 0.30 | 2.00 | 6 | 0 % | 4 | 20 |" in text
    assert "| KWS-FC | A | 81.00 | 78.00 ± 0.30 | 3.00 | 6 | 5 % | 12 | 1 |" in text
    assert text.index("## KWS-TC vs KWS-FC") < text.index("## SUSPECT rows")


def test_report_script_builds_the_report_folder(tmp_path: Path) -> None:
    """scripts/report.py rebuilds findings and plots from stored summary rows only."""
    rows = [_row("A", None, None, 0.800), _row("A", "b_out", 6, 0.795, b_out=6)]
    summary = tmp_path / "20260101-000000_kws_fc_full_summary_abcd"
    summary.mkdir()
    (summary / "config.yaml").write_text(yaml.safe_dump({
        "task": "sweep_summary", "sweep": "kws_fc_full", "seeds": [0, 1, 2], "finetune_epochs": 10,
        "sweep_file": "configs/sweeps/kws_fc_full.yaml"}))
    (summary / "metrics.json").write_text(json.dumps({
        "rows": rows, "raw": [{}] * 6, "git_commits": ["0123456789abcdef"],
        "all_runs_one_commit_and_clean": True}))
    (summary / "summary_kws_fc_full.md").write_text("# summary\n")
    before = sorted(p.name for p in summary.iterdir())
    out = tmp_path / "reports" / "kws_fc"
    done = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "report.py"), "--sweep", str(summary),
         "--out", str(out)], capture_output=True, text=True, env={**os.environ, **THREADS})
    assert done.returncode == 0, done.stderr
    assert sorted(p.name for p in out.iterdir()) == [
        "accuracy_vs_b_out.png", "findings.md", "summary_kws_fc_full.md"]
    text = (out / "findings.md").read_text()
    assert "required readout ENOB for KWS-FC" in text
    assert "6 runs, git commit(s) 0123456, one commit and clean tree: yes" in text
    assert sorted(p.name for p in summary.iterdir()) == before     # the run directory is untouched
    # --compare adds the model-vs-model table (tiles from the mapper, passes from workloads.yaml)
    done = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "report.py"), "--sweep", str(summary),
         "--compare", str(summary), "--out", str(out)], capture_output=True, text=True,
        env={**os.environ, **THREADS})
    assert done.returncode == 0, done.stderr
    text = (out / "findings.md").read_text()
    assert "## KWS-FC vs KWS-FC" in text and "| KWS-FC | A | 81.00 | 80.00 ± 0.30 | 1.00 | 6 | 12 | 1 |" in text
    assert "share one noise instance" not in text                  # KWS-FC has one pass per inference


# ------------------------------- end to end ------------------------------- #
@pytest.fixture(scope="module")
def float_runs(root: Path, tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    """Two float runs (seeds 0, 1) on the synthetic data, made by scripts/train.py."""
    work = tmp_path_factory.mktemp("sweep_work")
    kws = work / "kws.yaml"
    raw = yaml.safe_load((REPO_ROOT / "configs" / "kws.yaml").read_text())
    raw["augmentation"]["copies"] = 2
    raw["composition"]["excluded_clips"] = list(EXCLUDED)
    kws.write_text(yaml.safe_dump(raw))
    runs = work / "float_runs"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), "--config",
         str(REPO_ROOT / "configs" / "train" / "kws_fc_float.yaml"), "--kws-config", str(kws),
         "--seeds", "0", "1", "--epochs", "3", "--runs-root", str(runs)],
        check=True, capture_output=True, env={**os.environ, **THREADS, "ASCIM_DATA": str(root)},
    )
    return work, kws, {s: next(runs.glob(f"*_kws_fc_float_s{s}_*")) for s in (0, 1)}


def _sweep(work: Path, kws: Path, root: Path, config: dict, name: str,
           *extra: str) -> subprocess.CompletedProcess:
    path = work / f"{name}.yaml"
    path.write_text(yaml.safe_dump({**config, "name": name}))
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "sweep.py"), "--config", str(path),
         "--kws-config", str(kws), "--device", "cpu", "--runs-root", str(work / "runs"), *extra],
        capture_output=True, text=True, env={**os.environ, **THREADS, "ASCIM_DATA": str(root)},
    )


def test_scout_sweep_end_to_end(root: Path, float_runs) -> None:  # noqa: ANN001
    work, kws, runs = float_runs
    config = yaml.safe_load((SWEEPS / "kws_fc_scout.yaml").read_text())
    config.update(seeds=[0, 1], float_runs={s: str(p) for s, p in runs.items()}, finetune_epochs=1,
                  effects={"b_out": [2, 8], "sigma": [0.0, 0.1]})
    done = _sweep(work, kws, root, config, "unit_scout")
    assert done.returncode == 0, done.stderr[-2000:]
    out = work / "runs"
    point_dirs = sorted(out.glob("*_unit_scout_[AB]_*_s[01]_*"))
    assert len(point_dirs) == 2 * 2 * 3                           # seeds x schemes x points
    (summary_dir,) = out.glob("*_unit_scout_summary_*")
    with (summary_dir / "summary_unit_scout.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == SUMMARY_COLUMNS and len(rows) == 6
    assert {(r["scheme"], r["point"]) for r in rows} == {
        (s, p) for s in "AB" for p in ("default", "b_out2", "sigma0.1")}
    for r in rows:
        assert r["n_seeds"] == "2" and r["test_after_std"] != ""
        assert (r["n_chips"], r["chip_std_after_pp"] != "") == (
            ("5", True) if r["point"] == "sigma0.1" else ("1", False))
        assert float(r["drop_vs_float_after_pp"]) == pytest.approx(
            100 * (float(r["float_test"]) - float(r["test_after_mean"])), abs=1e-6)
    markdown = (summary_dir / "summary_unit_scout.md").read_text()
    assert "| A | sigma0.1 |" in markdown and "SUSPECT" in markdown
    summary = json.loads((summary_dir / "metrics.json").read_text())
    assert len(summary["raw"]) == 12                              # raw values: seeds x chips
    noisy = [r for r in summary["raw"] if r["point"] == "sigma0.1"]
    assert all(len(r["test_after_per_chip"]) == 5 and r["chip_seeds"] == [0, 1, 2, 3, 4]
               for r in noisy)
    assert all(len(c) == 3 and {"layer", "float_statistic", "start", "end", "ratio"} == set(c[0])
               for c in
               (r["clips"] for r in summary["raw"]))
    for run_dir in point_dirs:
        for name in ("config.yaml", "metrics.json", "env.json", "run.log", "summary_curves.csv",
                     "checkpoints/hw_finetuned.pt", "seed", "git_commit", "git_dirty"):
            assert (run_dir / name).is_file(), name
        config_out = yaml.safe_load((run_dir / "config.yaml").read_text())
        metrics = json.loads((run_dir / "metrics.json").read_text())
        seed = config_out["seed"]
        assert config_out["checkpoint"]["path"] == str(runs[seed] / "checkpoints" / "folded.pt")
        assert len(config_out["checkpoint"]["sha256"]) == 64
        assert len(config_out["clip_float_statistic"]) == 3 and len(config_out["config_hash"]) == 64
        assert config_out["seeds"]["calibration_generator_seed"] == seed
        assert config_out["effects"]["weight_range"] == "mse"
        assert config_out["effects"]["clip_mode"] == "ema_mse"
        assert config_out["seeds"]["model_seed"] == config_out["seeds"]["finetune_seed"] == seed
        assert config_out["seeds"]["eval_chip_seeds"] == [0, 1, 2, 3, 4]
        assert config_out["first_epoch"] == 3 and config_out["finetune"]["lr"] == 1e-4
        assert "test_accuracy_before" in metrics and "test_accuracy_after" in metrics
        # clips start from the calibration pass, not from the float statistics
        assert [c["float_statistic"] for c in metrics["clips"]] == config_out["clip_float_statistic"]
        assert [c["start"] for c in metrics["clips"]] != config_out["clip_float_statistic"]
        assert [c["start"] for c in metrics["clips"]] == [
            s["clip"] for s in metrics["before_finetune"]["val_layers"][0]]   # used "before"
        assert all(c["ratio"] == pytest.approx(c["end"] / c["start"]) for c in metrics["clips"])
        assert isinstance(metrics["suspect"], list) and isinstance(metrics["suspect_before"], list)
        assert metrics["complete"] is True and len(metrics["history"]) == 1
        assert all(0 < s["w_scale_over_max"] <= 1 for s in metrics["after_finetune"]["val_layers"][0])
        assert "device" in json.loads((run_dir / "env.json").read_text())
    assert summary["n_resumed"] == 0 and all(not r["resumed"] for r in summary["raw"])

    # resume: the same sweep again reuses every completed run and reproduces the summary
    again = _sweep(work, kws, root, config, "unit_scout")
    assert again.returncode == 0, again.stderr[-2000:]
    assert sorted(out.glob("*_unit_scout_[AB]_*_s[01]_*")) == point_dirs      # nothing new ran
    summaries = sorted(out.glob("*_unit_scout_summary_*"))
    assert len(summaries) == 2
    second = json.loads((summaries[-1] / "metrics.json").read_text())
    assert second["n_resumed"] == 12 and second["rows"] == summary["rows"]
    assert second["n_resumed_from_other_commit"] == 0
    assert all(r["resumed"] and len(r["git_commit"]) >= 7 for r in second["raw"])
    assert len(second["git_commits"]) == 1
    assert second["all_runs_one_commit_and_clean"] == (not second["raw"][0]["git_dirty"])
    # outputs of a one-at-a-time sweep: one plot per effect and the findings file
    for effect in ("b_out", "sigma"):
        assert (summary_dir / "plots" / f"accuracy_vs_{effect}.png").is_file()
    findings = (summary_dir / "findings.md").read_text()
    assert "## b_out" in findings and "## sigma" in findings and "## SUSPECT rows" in findings
    assert "Smallest b_out within 1 pp" in findings and "Largest sigma within 1 pp" in findings
    # a run made by another git commit is not reused, unless explicitly allowed
    one = {**config, "seeds": [0], "schemes": ["A"], "effects": {"b_out": [8]}}
    target = sorted(out.glob("*_unit_scout_A_default_s0_*"))[0]
    real_commit = (target / "git_commit").read_text()
    (target / "git_commit").write_text("0000000000000000000000000000000000000000\n")
    assert _sweep(work, kws, root, one, "unit_scout").returncode == 0
    assert len(sorted(out.glob("*_unit_scout_A_default_s0_*"))) == 2           # ran again
    newest = sorted(out.glob("*_unit_scout_A_default_s0_*"))[-1]
    (newest / "git_commit").write_text("0000000000000000000000000000000000000000\n")
    allowed = _sweep(work, kws, root, one, "unit_scout", "--allow-other-commit")
    assert allowed.returncode == 0
    assert len(sorted(out.glob("*_unit_scout_A_default_s0_*"))) == 2           # reused
    last = json.loads((sorted(out.glob("*_unit_scout_summary_*"))[-1] / "metrics.json").read_text())
    assert last["n_resumed_from_other_commit"] == 1
    assert last["resumed_from_other_commit"] == [newest.name]
    assert not last["all_runs_one_commit_and_clean"]
    (target / "git_commit").write_text(real_commit)
    newest.rename(newest.with_name(newest.name + "_INVALID"))                  # keep later counts
    # a changed config is not reused: only the changed points run again
    changed = _sweep(work, kws, root, {**config, "finetune_epochs": 2, "seeds": [0],
                                        "schemes": ["A"], "effects": {"b_out": [8]}}, "unit_scout")
    assert changed.returncode == 0, changed.stderr[-2000:]
    assert len(sorted(out.glob("*_unit_scout_A_default_s0_????"))) == 2
    third = json.loads((sorted(out.glob("*_unit_scout_summary_*"))[-1] / "metrics.json").read_text())
    assert third["n_resumed"] == 0
    # an incomplete run directory (interrupted) is not reused
    newest = sorted(out.glob("*_unit_scout_A_default_s0_????"))[-1]
    metrics = json.loads((newest / "metrics.json").read_text())
    (newest / "metrics.json").write_text(json.dumps({**metrics, "complete": False}))
    redo = _sweep(work, kws, root, {**config, "finetune_epochs": 2, "seeds": [0],
                                     "schemes": ["A"], "effects": {"b_out": [8]}}, "unit_scout")
    assert redo.returncode == 0 and len(sorted(out.glob("*_unit_scout_A_default_s0_????"))) == 3


def test_hw_check_uses_the_sweep_code_path(root: Path, float_runs) -> None:  # noqa: ANN001
    """hw_check.py without fine-tuning reproduces the sweep's "before" numbers exactly."""
    work, kws, runs = float_runs
    out = work / "runs"
    done = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "hw_check.py"), "--float-run", str(runs[0]),
         "--kws-config", str(kws), "--device", "cpu", "--runs-root", str(out), "--sigma", "0.1"],
        capture_output=True, text=True, env={**os.environ, **THREADS, "ASCIM_DATA": str(root)},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    (check_dir,) = out.glob("*_hw_check_*")
    check = json.loads((check_dir / "metrics.json").read_text())
    for scheme in ("A", "B"):
        for point, key in (("default", "defaults"), ("sigma0.1", "defaults_sigma_0.1")):
            sweep_run = sorted(out.glob(f"*_unit_scout_{scheme}_{point}_s0_????"))[0]
            sweep = json.loads((sweep_run / "metrics.json").read_text())
            result = check["results"][f"{key}/{scheme}"]
            assert [c["test_accuracy"] for c in result["per_chip"]] == (
                sweep["before_finetune"]["test_accuracy"])
            assert result["clip_start"] == [c["start"] for c in sweep["clips"]]
    assert (check_dir / "report.md").is_file() and "tolerance_check" in check


def test_per_epoch_evaluation_mode(root: Path, float_runs) -> None:  # noqa: ANN001
    work, kws, runs = float_runs
    config = yaml.safe_load((SWEEPS / "kws_fc_ft_length10.yaml").read_text())
    config.update(float_runs={0: str(runs[0])}, finetune_epochs=2, schemes=["B"],
                  points=[{"b_w": 3, "sigma": 0.2}])
    done = _sweep(work, kws, root, config, "unit_length")
    assert done.returncode == 0, done.stderr[-2000:]
    (run_dir,) = (work / "runs").glob("*_unit_length_B_b_w3_sigma0.2_s0_*")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert [h["epoch"] for h in metrics["history"]] == [1, 2]
    for h in metrics["history"]:
        assert len(h["test_accuracy_per_chip"]) == len(h["val_accuracy_per_chip"]) == 5
    assert metrics["history"][-1]["test_accuracy_per_chip"] == metrics["after_finetune"]["test_accuracy"]
    with (run_dir / "summary_curves.csv").open() as f:
        curve = list(csv.DictReader(f))
    assert len(curve) == 2 and "val_accuracy_chip_mean" in curve[0]
    (summary_dir,) = (work / "runs").glob("*_unit_length_summary_*")
    assert (summary_dir / "plots" / "finetune_curves.png").is_file()
    with (summary_dir / "summary_unit_length_epochs.csv").open() as f:
        epochs = list(csv.DictReader(f))
    assert [e["epoch"] for e in epochs] == ["0", "1", "2"]          # epoch 0 = before fine-tuning
    assert float(epochs[0]["test_chip_mean"]) == pytest.approx(metrics["test_accuracy_before"])
    assert float(epochs[2]["test_chip_mean"]) == pytest.approx(metrics["test_accuracy_after"])


def test_sweep_refuses_a_missing_or_changed_checkpoint(root: Path, float_runs) -> None:  # noqa: ANN001
    work, kws, runs = float_runs
    config = yaml.safe_load((SWEEPS / "kws_fc_scout.yaml").read_text())
    config.update(float_runs={0: str(work / "nowhere")}, finetune_epochs=1)
    done = _sweep(work, kws, root, config, "unit_missing")
    assert done.returncode != 0 and CheckpointError.__name__ in done.stderr
    assert not list((work / "runs").glob("*unit_missing*"))        # nothing ran
    config["float_runs"] = {0: str(runs[1])}                       # seed 1's run for seed 0
    done = _sweep(work, kws, root, config, "unit_wrong_seed")
    assert done.returncode != 0 and "float run has seed 1" in done.stderr
    copy = work / "tampered"
    subprocess.run(["cp", "-r", str(runs[0]), str(copy)], check=True)
    with (copy / "checkpoints" / "folded.pt").open("ab") as f:
        f.write(b"x")
    config["float_runs"] = {0: str(copy)}
    done = _sweep(work, kws, root, config, "unit_tampered")
    assert done.returncode != 0 and "does not match" in done.stderr
