"""Tests for the stream quantizers, weight levels and cell noise."""

from __future__ import annotations

import pytest
import torch

from ascim.hw.effects import HwEffects
from ascim.hw.noise import AdditiveGaussianNoise
from ascim.hw.quant import (
    mse_optimal_clip,
    InputQuantizer,
    OutputQuantizer,
    abs_percentile,
    quantize_symmetric,
)
from ascim.hw.weights import cell_levels, mse_weight_scale, quantize_cells, signed_levels
from ascim.utils.config import load_hardware

HW = load_hardware()


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_symmetric_quantizer_levels(bits: int) -> None:
    x = torch.linspace(-3, 3, 20001, dtype=torch.float64)
    q = quantize_symmetric(x, 2.0, bits)
    levels = torch.unique(q)
    assert levels.numel() == 2 ** bits - 1                       # odd count: zero is a level
    assert float(levels.min()) == -2.0 and float(levels.max()) == 2.0
    assert bool((levels == 0).any()) and torch.allclose(levels, -levels.flip(0))
    steps = levels.diff()
    assert torch.allclose(steps, steps[0].expand_as(steps))      # uniform
    inside = x.abs() <= 2.0
    assert float((q - x)[inside].abs().max()) <= float(steps[0]) / 2 + 1e-12


def test_quantizer_straight_through_gradient() -> None:
    x = torch.tensor([-3.0, -0.4, 0.1, 0.9, 2.5], requires_grad=True)
    quantize_symmetric(x, 1.0, 3).sum().backward()
    assert x.grad.tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]          # 1 inside the clip, 0 beyond


def test_abs_percentile() -> None:
    x = torch.arange(1, 1001, dtype=torch.float32) * torch.tensor([-1.0, 1.0]).repeat(500)
    assert float(abs_percentile(x, 100.0)) == 1000.0
    assert float(abs_percentile(x, 99.9)) == 999.0
    assert float(abs_percentile(x, 50.0)) == 500.0


def test_output_clip_starts_at_init_and_tracks_a_shifting_distribution() -> None:
    torch.manual_seed(0)
    q = OutputQuantizer(8, momentum=0.9, percentile=99.9, clip_init=2.0)
    assert float(q.clip) == 2.0 and q.levels == 255
    q.train()
    for _ in range(200):                                          # distribution grows 5x
        q(torch.randn(4096) * 5.0)
    target = float(abs_percentile(torch.randn(400000) * 5.0, 99.9))
    assert abs(float(q.clip) - target) / target < 0.05
    one_step = OutputQuantizer(8, momentum=0.9, percentile=100.0, clip_init=2.0).train()
    one_step(torch.tensor([0.0, -12.0, 3.0]))
    assert float(one_step.clip) == pytest.approx(0.9 * 2.0 + 0.1 * 12.0)   # EMA of the statistic
    q.eval()
    frozen = float(q.clip)
    q(torch.randn(4096) * 50.0)
    assert float(q.clip) == frozen                                # frozen in eval
    assert float(q.last_fraction_at_clip) > 0.5 and float(q.last_std) > 0
    for _ in range(200):                                          # and it shrinks again
        q.train()(torch.randn(4096))
    assert float(q.clip) < 0.3 * frozen


def test_output_clip_without_init() -> None:
    q = OutputQuantizer(4, momentum=0.99, percentile=100.0)
    with pytest.raises(RuntimeError, match="before its clip was set"):
        q.eval()(torch.ones(3))
    q.train()(torch.tensor([0.5, -4.0]))
    assert float(q.clip) == 4.0                                   # first batch sets it
    with pytest.raises(ValueError):
        OutputQuantizer(1, 0.9)


def test_input_quantizer_is_fixed_and_bipolar() -> None:
    q = InputQuantizer(3, 2.0, n_in=4).train()
    x = torch.tensor([[-5.0, -0.7, 0.2, 9.0]])
    u = q(x)
    assert u.tolist() == [[-1.0, pytest.approx(-1 / 3), 0.0, 1.0]]   # 7 levels on [-1, 1]
    assert q.scale.tolist() == [2.0] * 4                             # no EMA: unchanged by data
    per = InputQuantizer(5, torch.tensor([1.0, 2.0, 4.0, 8.0]), n_in=4)
    assert per.scale.tolist() == [1.0, 2.0, 4.0, 8.0]
    with pytest.raises(ValueError):
        InputQuantizer(5, torch.ones(3), n_in=4)
    with pytest.raises(ValueError):
        InputQuantizer(5, 0.0, n_in=4)


@pytest.mark.parametrize("b_w", [1, 2, 3])
def test_weight_level_counts_per_scheme(b_w: int) -> None:
    g = torch.linspace(0, 1, 5001, dtype=torch.float64)
    a = torch.unique(quantize_cells(g * 0.7, 0.7, cell_levels("A", b_w)))
    assert a.numel() == cell_levels("A", b_w) == 2 ** b_w
    assert float(a[0]) == 0.0 and float(a[-1]) == pytest.approx(0.7)
    assert signed_levels("A", b_w) == 2 * 2 ** b_w - 1
    signed = torch.unique((a[:, None] * (a[None, :] == 0)) - (a[None, :] * (a[:, None] == 0)))
    assert signed.numel() == signed_levels("A", b_w)             # W+ − W− with one cell at 0
    b = torch.unique(quantize_cells(g, 1.0, cell_levels("B", b_w)))
    assert b.numel() == cell_levels("B", b_w) == signed_levels("B", b_w)
    if b_w == 1:
        assert b.tolist() == [0.0, 1.0]                          # binary, no zero weight
        assert float(quantize_cells(torch.tensor(0.5), 1.0, 2)) == 1.0   # tie rounds up
    else:
        assert b.numel() == 2 ** b_w - 1 and bool((b == 0.5).any())   # zero weight exact


def test_weight_quantizer_straight_through_gradient() -> None:
    g = torch.tensor([0.1, 0.33, 0.9], requires_grad=True)
    quantize_cells(g, 1.0, 3).sum().backward()
    assert g.grad.tolist() == [1.0, 1.0, 1.0]


def test_noise_std_is_relative_to_the_cell_full_scale() -> None:
    torch.manual_seed(0)
    noise = AdditiveGaussianNoise(0.1, layer_index=0).train()
    cells = torch.full((400, 500), 0.3)
    for full_scale in (1.0, 0.25):
        delta = noise(cells, full_scale, "main") - cells
        assert abs(float(delta.std()) / (0.1 * full_scale) - 1) < 0.02
        assert abs(float(delta.mean())) < 0.01 * full_scale
    assert not torch.equal(noise(cells, 1.0, "main"), noise(cells, 1.0, "main"))   # resampled


def test_eval_noise_instances_are_fixed_and_shared() -> None:
    cells = torch.zeros(6, 7)
    noise = AdditiveGaussianNoise(0.1, layer_index=1).eval()
    with pytest.raises(RuntimeError, match="set_chip"):
        noise(cells, 1.0, "main")
    noise.set_chip(3)
    first = noise(cells, 1.0, "main")
    assert torch.equal(first, noise(cells, 1.0, "main"))          # fixed instance
    assert not torch.equal(first, noise(cells, 1.0, "minus"))     # independent per role
    noise.set_chip(4)
    assert not torch.equal(first, noise(cells, 1.0, "main"))      # another chip
    # common random numbers: the pattern does not depend on sigma (it only scales)
    stronger = AdditiveGaussianNoise(0.2, layer_index=1).eval()
    stronger.set_chip(3)
    assert torch.allclose(stronger(cells, 1.0, "main"), 2 * first)
    other_layer = AdditiveGaussianNoise(0.1, layer_index=2).eval()
    other_layer.set_chip(3)
    assert not torch.equal(first, other_layer(cells, 1.0, "main"))


def test_effects() -> None:
    assert HwEffects().all_off and HwEffects(sigma=0.0).all_off and not HwEffects(sigma=0.0).noisy
    assert not HwEffects(b_w=3).all_off and HwEffects(sigma=0.05).noisy
    d = HwEffects.from_defaults(HW)
    assert (d.b_out, d.b_in, d.b_w, d.sigma, d.quantize_final, d.input_clip_mode) == (
        8, 5, 3, 0.0, True, "global")
    assert (d.weight_range, d.clip_mode, d.b_w_levels_b) == ("mse", "ema_mse", "odd")   # hardware.yaml
    assert (HwEffects().weight_range, HwEffects().clip_mode) == ("max", "ema_percentile")
    assert HwEffects.from_defaults(HW, sigma=0.1).sigma == 0.1
    for bad in ({"b_out": 1}, {"b_in": 1}, {"b_w": 0}, {"sigma": -0.1},
                {"input_clip_mode": "per_frame"}, {"clip_mode": "max"}):
        with pytest.raises(ValueError):
            HwEffects(**bad)


# ------------------------------ MSE-optimal scales ------------------------------ #
def _clip_error(x: torch.Tensor, clip: float, bits: int) -> float:
    return float((x - quantize_symmetric(x, clip, bits)).pow(2).mean())


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_mse_optimal_clip_minimizes_the_quantization_error(bits: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(20000, dtype=torch.float64)
    clip = float(mse_optimal_clip(x, bits, 100, 0.05))
    top = float(x.abs().max())
    grid = torch.linspace(0.05, 1.0, 100, dtype=torch.float64) * top
    errors = [_clip_error(x, float(c), bits) for c in grid]
    assert _clip_error(x, clip, bits) == pytest.approx(min(errors))
    assert clip == pytest.approx(float(grid[errors.index(min(errors))]))
    assert _clip_error(x, clip, bits) <= _clip_error(x, top, bits)


def test_mse_optimal_clip_widens_with_the_number_of_bits() -> None:
    torch.manual_seed(0)
    x = torch.randn(50000)
    clips = [float(mse_optimal_clip(x, b, 100, 0.05)) for b in (2, 3, 4, 6, 8)]
    assert clips == sorted(clips)
    assert 1.0 < clips[0] < 2.0          # b = 2 ({-c, 0, +c}): about 1.2 std, far below the tails
    assert clips[-1] > 3.5               # b = 8: close to the maximum, like the percentile clip
    p999 = float(abs_percentile(x, 99.9))
    assert 0.8 < clips[-1] / p999 < 1.6
    assert float(mse_optimal_clip(torch.zeros(10), 4, 100, 0.05)) == 0.0


def test_output_quantizer_ema_mse_mode_and_calibration() -> None:
    torch.manual_seed(0)
    q = OutputQuantizer(2, momentum=0.9, clip_init=10.0, mode="ema_mse").train()
    x = torch.randn(4096)
    target = float(mse_optimal_clip(x, 2, 100, 0.05))
    q(x)
    assert float(q.clip) == pytest.approx(0.9 * 10.0 + 0.1 * target)      # EMA of the MSE clip
    for _ in range(100):
        q(torch.randn(4096))
    assert 1.0 < float(q.clip) < 2.0                                      # no runaway upward
    wide = OutputQuantizer(2, momentum=0.9, clip_init=10.0, mode="ema_percentile").train()
    for _ in range(100):
        wide(torch.randn(4096))
    assert float(wide.clip) > 2 * float(q.clip)                           # the percentile clip
    # calibration: plain average of the statistic, the old clip is forgotten
    c = OutputQuantizer(4, momentum=0.99, clip_init=100.0, mode="ema_mse").train()
    batches = [torch.randn(2048) * s for s in (1.0, 2.0, 3.0)]
    c.start_calibration()
    for b in batches:
        c(b)
    c.finish_calibration()
    expected = sum(float(mse_optimal_clip(b, 4, 100, 0.05)) for b in batches) / 3
    assert float(c.clip) == pytest.approx(expected, rel=1e-5)
    c(batches[0])                                                         # EMA again afterwards
    assert float(c.clip) == pytest.approx(
        0.99 * expected + 0.01 * float(mse_optimal_clip(batches[0], 4, 100, 0.05)), rel=1e-5)
    with pytest.raises(ValueError, match="unknown clip mode"):
        OutputQuantizer(4, 0.9, mode="max")


def _weight_error(w: torch.Tensor, scale: float, differential: bool, levels: int) -> float:
    if differential:
        q = quantize_cells(w.abs().clamp(max=scale), scale, levels) * torch.sign(w)
    else:
        q = 2 * scale * (quantize_cells((w / (2 * scale) + 0.5).clamp(0, 1), 1.0, levels) - 0.5)
    return float((w - q).pow(2).sum())


@pytest.mark.parametrize("scheme,b_w", [("A", 1), ("A", 3), ("B", 1), ("B", 2), ("B", 3)])
def test_mse_weight_scale_minimizes_the_weight_error(scheme: str, b_w: int) -> None:
    torch.manual_seed(0)
    w = torch.randn(4000, dtype=torch.float64) * 0.1
    levels = cell_levels(scheme, b_w)
    scale = float(mse_weight_scale(w, scheme == "A", levels, 100, 0.05))
    top = float(w.abs().max())
    grid = torch.linspace(0.05, 1.0, 100, dtype=torch.float64) * top
    errors = [_weight_error(w, float(s), scheme == "A", levels) for s in grid]
    assert _weight_error(w, scale, scheme == "A", levels) == pytest.approx(min(errors))
    assert scale < top                                            # below max |W| for Gaussian weights
    if (scheme, b_w) == ("B", 1):                                 # binary ±s: s = mean |W|
        assert scale == pytest.approx(float(w.abs().mean()), abs=0.011 * top)
    assert float(mse_weight_scale(torch.zeros(5), True, 8, 100, 0.05)) == 0.0
