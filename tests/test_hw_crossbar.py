"""Tests for the Scheme A / B crossbar layers and the hardware model."""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
from torch import nn

import ascim.hw.crossbar as crossbar_module
from ascim.hw.crossbar import CrossbarLinear
from ascim.hw.effects import HwEffects
from ascim.hw.weights import signed_levels
from ascim.hw.model import (
    build_hw_mlp,
    clip_init_from_metrics,
    hw_model_from_run,
    input_clip_tensor,
)
from ascim.mapping.partition import partition
from ascim.models.mlp import build_mlp
from ascim.train.metrics import layer_statistics
from ascim.utils.checkpoint import HASH_KEY, CheckpointError, file_sha256, load_run_checkpoint
from ascim.utils.config import DeviceConfig, load_hardware, load_models
from ascim.utils.provenance import REPO_ROOT, create_run_dir, write_metrics

HW = load_hardware()
SPEC = load_models(HW)["kws_fc"]
SMALL = dataclasses.replace(HW, tile=dataclasses.replace(HW.tile, rows=8, cols=4))
IDEAL = dataclasses.replace(HW, device=DeviceConfig(math.inf))          # G_min = 0
IDEAL_SMALL = dataclasses.replace(SMALL, device=DeviceConfig(math.inf))
G_MIN = 1.0 / (HW.device.g_on_off_ratio - 1.0)                          # in units of the cell range
OFF = HwEffects()
INPUT_CLIP = {"global": 4.0, "per_coefficient": [3.0, 2.5, 4.0, 3.5, 4.5, 5.0, 4.0, 3.0, 2.0, 6.0]}


def _float_model(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return build_mlp(SPEC)


def _layer(scheme: str, effects: HwEffects = OFF, n_in: int = 20, n_out: int = 10,
           hw=SMALL, seed: int = 0, **kwargs) -> CrossbarLinear:  # noqa: ANN001, ANN003
    torch.manual_seed(seed)
    layer = CrossbarLinear(n_in, n_out, scheme, hw, effects, **kwargs)
    with torch.no_grad():
        layer.weight.normal_()
        layer.bias.normal_()
    layer.refresh_w_absmax()
    return layer


# ------------------------------ Done-when (a) ------------------------------ #
@pytest.mark.parametrize("scheme", ["A", "B"])
def test_all_effects_off_equals_the_float_model_exactly(scheme: str) -> None:
    reference = _float_model()
    x = torch.randn(64, 490) * 2
    for effects in (HwEffects(), HwEffects(sigma=0.0)):
        model = build_hw_mlp(SPEC, HW, scheme, effects, state=reference.state_dict())
        assert model.input_quant is None and all(l.out_quant is None for l in model.layers)
        for mode in (model.train(), model.eval()):
            assert torch.equal(mode(x), reference(x))             # bit-identical


@pytest.mark.parametrize("scheme", ["A", "B"])
def test_8_bit_conversions_are_close_to_float(scheme: str) -> None:
    """b_out = b_in = 8, b_w off, σ = 0, clips at the maximum (no clipping).

    Tolerance, in terms of the logits:
    RMS error ≤ 3 % of the RMS float logit, and max \\|error\\| ≤ 5 % of max \\|float logit\\|.

    Where it comes from: a conversion with 255 levels and its clip at the
    maximum (about 4.5 std here) has a step of clip/127 and a rounding error
    of std step/√12 ≈ 1 % of the signal std. Four conversions in the chain
    (input, three outputs) add up to about 2 % RMS; the maximum over
    512 × 12 logits is a few times the RMS error.
    """
    reference = _float_model().eval()
    x = torch.randn(512, 490)
    clip_init = [s["max_abs"] for s in layer_statistics(reference, x)]
    model = build_hw_mlp(SPEC, HW, scheme, HwEffects(b_out=8, b_in=8),
                         state=reference.state_dict(), clip_init=clip_init,
                         input_clip={"global": float(x.abs().max())}).eval()
    with torch.no_grad():
        expected, got = reference(x), model(x)
    error = got - expected
    relative_rms = float(error.pow(2).mean().sqrt() / expected.pow(2).mean().sqrt())
    relative_max = float(error.abs().max() / expected.abs().max())
    assert relative_rms <= 0.03, relative_rms
    assert relative_max <= 0.05, relative_max
    assert float((got.argmax(1) == expected.argmax(1)).float().mean()) >= 0.97
    assert torch.unique(got).numel() <= 255


# --------------------------- Done-when (b) and (c) --------------------------- #
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 1e-5)])
def test_scheme_b_reference_reproduces_xw_and_matches_scheme_a(dtype, tol: float) -> None:  # noqa: ANN001
    x = torch.randn(32, 20, dtype=dtype)
    a, b = _layer("A").to(dtype), _layer("B").to(dtype)
    assert torch.equal(a.weight, b.weight)
    exact = x @ a.weight.T
    scale = float(exact.detach().abs().max())
    exact = exact.detach()
    ya = a.kcl_sum(x, through_cells=True).detach()
    yb = b.kcl_sum(x, through_cells=True).detach()
    assert float((yb - exact).abs().max()) <= tol * scale         # (b) x·W' − x·c reproduces x·W
    assert float((ya - exact).abs().max()) <= tol * scale
    assert float((ya - yb).abs().max()) <= tol * scale            # (c) A and B agree
    cells = {k: v.detach() for k, v in b.cells().items()}
    assert float(cells["main"].min()) >= 0 and float(cells["main"].max()) <= 1
    assert torch.equal(cells["reference"], torch.full((3, 20), 0.5, dtype=dtype))
    ca = {k: v.detach() for k, v in a.cells().items()}
    assert float(ca["plus"].min()) == 0 and bool(((ca["plus"] == 0) | (ca["minus"] == 0)).all())
    assert torch.allclose(a(x), a.kcl_sum(x, through_cells=False) + a.bias, atol=tol * scale)


def test_schemes_agree_at_full_precision_in_the_whole_model() -> None:
    reference = _float_model()
    x = torch.randn(40, 490)
    outputs = []
    for scheme in ("A", "B"):
        model = build_hw_mlp(SPEC, HW, scheme, OFF, state=reference.state_dict()).double().eval()
        h = x.double()
        for layer, relu in zip(model.layers, model.relu, strict=True):
            h = layer.kcl_sum(h, through_cells=True) + layer.bias
            h = torch.relu(h) if relu else h
        outputs.append(h)
    outputs = [o.detach() for o in outputs]
    assert float((outputs[0] - outputs[1]).abs().max()) <= 1e-10
    expected = reference.double()(x.double()).detach()
    assert float((outputs[0] - expected).abs().max()) <= 1e-10


# ------------------------------ partition, tiles ------------------------------ #
def test_layers_use_the_shared_partition_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def spy(n_in, n_out, scheme, hw):  # noqa: ANN001, ANN202
        calls.append((n_in, n_out, scheme))
        return partition(n_in, n_out, scheme, hw)

    monkeypatch.setattr(crossbar_module, "partition", spy)
    model = build_hw_mlp(SPEC, HW, "B", OFF)
    assert calls == [(490, 128, "B"), (128, 128, "B"), (128, 12, "B")]
    assert [l.partition for l in model.layers] == [partition(l.n_in, l.n_out, "B", HW)
                                                   for l in model.layers]
    assert [l.summary()["tiles"] for l in model.layers] == [4, 1, 1]
    assert [l.summary()["tiles"] for l in build_hw_mlp(SPEC, HW, "A", OFF).layers] == [8, 2, 2]


def test_scheme_b_has_one_reference_column_per_tile() -> None:
    layer = _layer("B", HwEffects(sigma=0.1)).eval()              # 20 x 10 on 8 x 4 tiles: 3 x 3
    layer.noise.set_chip(0)
    part = layer.partition
    assert (part.r, part.c) == (3, 3) and layer.summary()["reference_columns"] == 9
    cells = layer.cells()
    assert cells["reference"].shape == (3, 20)
    x = torch.randn(16, 20)
    by_tile = torch.zeros(16, 10)
    for i, (r0, r1) in enumerate(part.input_blocks):
        for j, (c0, c1) in enumerate(part.col_blocks):
            tile_ref = x[:, r0:r1] @ cells["reference"][j, r0:r1]            # this tile's column
            by_tile[:, c0:c1] += x[:, r0:r1] @ cells["main"][c0:c1, r0:r1].T - tile_ref[:, None]
            others = [k for k in range(part.c) if k != j]
            assert not torch.equal(cells["reference"][j, r0:r1],
                                   cells["reference"][others[0], r0:r1])     # independent samples
    expected = 2 * layer.w_absmax * by_tile + layer.bias
    assert torch.allclose(layer(x), expected, atol=1e-5)
    # reference cells are noisy copies of c = 0.5, with the same sigma as the weights
    wide = _layer("B", HwEffects(sigma=0.1), n_in=128, n_out=128, hw=HW).train()
    ref = wide.cells()["reference"]
    assert abs(float(ref.mean()) - 0.5) < 0.05 and abs(float(ref.std()) / 0.1 - 1) < 0.25


@pytest.mark.parametrize("scheme", ["A", "B"])
def test_bias_is_added_once_per_output_in_a_split_layer(scheme: str) -> None:
    layer = _layer(scheme, n_in=20, n_out=10)                     # 5 (A) or 3 (B) row tiles
    assert layer.partition.r > 1 and layer.partition.c > 1
    with torch.no_grad():
        layer.weight.zero_()
    out = layer(torch.randn(5, 20))
    assert torch.equal(out, layer.bias.expand(5, 10))             # bias, not r × bias
    assert torch.allclose(layer.kcl_sum(torch.randn(5, 20), through_cells=True),
                          torch.zeros(5, 10), atol=1e-6)


# --------------------------------- order --------------------------------- #
def test_order_kcl_bias_quantizer_relu() -> None:
    effects = HwEffects(b_out=2)                                  # levels {-clip, 0, +clip}
    layer = CrossbarLinear(1, 2, "A", HW, effects, clip_init=1.0).eval()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.3], [-0.3]]))
        layer.bias.copy_(torch.tensor([0.3, -0.3]))
    out = layer(torch.ones(1, 1))
    # quantizing the KCL sum before the bias would give Q(0.3) + 0.3 = 0.3; the bias counts
    # toward the quantizer range: Q(0.3 + 0.3) = 1
    assert out.tolist() == [[1.0, -1.0]]                          # signed: before the ReLU
    spec = dataclasses.replace(SPEC, layers=SPEC.layers[1:])      # 128 -> 128 (ReLU) -> 12
    model = build_hw_mlp(spec, HW, "A", HwEffects(b_out=3), clip_init=[1.0, 1.0]).eval()
    x = torch.randn(64, 128)
    hidden = model.layers[0](x)
    assert float(hidden.min()) < 0 and torch.unique(hidden).numel() <= 7
    assert model.relu == (True, False)
    assert [s["levels_after_relu"] for s in model.summary()] == [4, None]   # 2^(b_out − 1) = 4
    logits = model(x)
    assert torch.equal(logits, model.layers[1](torch.relu(hidden)))
    assert float(logits.min()) < 0 and torch.unique(logits).numel() <= 7    # final layer: no ReLU
    unquantized = build_hw_mlp(spec, HW, "A", HwEffects(b_out=3, quantize_final=False),
                               clip_init=[1.0, 1.0])
    assert unquantized.layers[0].out_quant is not None and unquantized.layers[1].out_quant is None


# ------------------------------ weight levels ------------------------------ #
@pytest.mark.parametrize("b_w", [1, 2, 3])
def test_stored_cells_are_on_the_level_grid(b_w: int) -> None:
    a = _layer("A", HwEffects(b_w=b_w), n_in=128, n_out=128, hw=HW).eval()
    ca = a.cells()
    grid = torch.unique(torch.cat([ca["plus"].flatten(), ca["minus"].flatten()]))
    assert grid.numel() == 2 ** b_w and float(grid[0]) == 0.0
    assert float(grid[-1]) == pytest.approx(float(a.w_absmax))
    assert torch.unique(ca["plus"] - ca["minus"]).numel() <= 2 * 2 ** b_w - 1
    b = _layer("B", HwEffects(b_w=b_w), n_in=128, n_out=128, hw=HW).eval()
    cb = b.cells()
    assert torch.unique(cb["main"]).numel() == (2 if b_w == 1 else 2 ** b_w - 1)
    assert torch.equal(cb["reference"], torch.full_like(cb["reference"], 0.5))   # not on the grid
    sa, sb = a.summary(), b.summary()
    assert (sa["cell_levels"], sa["signed_weight_levels"]) == (2 ** b_w, 2 * 2 ** b_w - 1)
    expected_b = 2 if b_w == 1 else 2 ** b_w - 1
    assert (sb["cell_levels"], sb["signed_weight_levels"]) == (expected_b, expected_b)
    assert sa["w_max_cell"] == sa["w_absmax"] and sb["w_max_cell"] == 1.0


def test_scheme_b_zero_weight_is_exact_and_gradients_flow() -> None:
    layer = _layer("B", HwEffects(b_w=3))
    with torch.no_grad():
        layer.weight[0].zero_()
    layer.refresh_w_absmax()
    x = torch.randn(8, 20)
    assert torch.equal(layer.cells()["main"][0], torch.full((20,), 0.5))   # stored exactly
    assert torch.allclose(layer.kcl_sum(x)[:, 0], torch.zeros(8), atol=1e-5)   # float32 summation
    for scheme in ("A", "B"):
        layer = _layer(scheme, HwEffects(b_w=2, b_out=4, sigma=0.05), clip_init=5.0).train()
        layer(x).sum().backward()
        assert float(layer.weight.grad.abs().sum()) > 0 and float(layer.bias.grad.abs().sum()) > 0


def test_w_absmax_follows_training_and_is_frozen_in_eval() -> None:
    layer = _layer("A", HwEffects(b_w=3)).train()
    with torch.no_grad():
        layer.weight.mul_(3.0)
    layer(torch.randn(2, 20))
    assert float(layer.w_absmax) == pytest.approx(float(layer.weight.abs().max()))
    assert not layer.w_absmax.requires_grad
    frozen = float(layer.w_absmax)
    layer.eval()
    with torch.no_grad():
        layer.weight.mul_(2.0)
    layer(torch.randn(2, 20))
    assert float(layer.w_absmax) == frozen


# ---------------------------------- noise ---------------------------------- #
def test_noise_in_weight_units_and_clamp_at_zero_conductance() -> None:
    sigma = 0.1
    normal = torch.distributions.Normal(0.0, 1.0)
    for hw, g_min in ((HW, G_MIN), (IDEAL, 0.0)):
        a = _layer("A", HwEffects(sigma=sigma), n_in=128, n_out=128, hw=hw).train()
        b = _layer("B", HwEffects(sigma=sigma), n_in=128, n_out=128, hw=hw).train()
        w, w_absmax = a.weight.detach(), float(a.w_absmax)
        assert a.g_min_fraction == b.g_min_fraction == pytest.approx(g_min)
        ca, cb = a.cells(), b.cells()
        # clamp at physical zero conductance: cell value >= -G_min, conductance >= 0
        for cells in ca.values():
            assert float(cells.min()) >= -g_min * w_absmax - 1e-7
        for cells in cb.values():
            assert float(cells.min()) >= -g_min - 1e-7
        assert float(cb["main"].max()) > 1.0                      # no upper clamp
        if g_min:
            assert float(ca["minus"].min()) < 0                   # not clamped at G_min
        # Scheme A: cells that hold the weight magnitude are (almost) never clamped
        big = w > 0.5 * w_absmax
        assert abs(float((ca["plus"] - w)[big].std()) / (sigma * w_absmax) - 1) < 0.1
        # Scheme B: the same sigma is 2x larger in weight units (w_max_cell = 1 spans 2·w_absmax)
        b_weight_noise = 2 * w_absmax * (cb["main"] - 0.5) - w
        middle = w.abs() < 0.5 * w_absmax
        assert abs(float(b_weight_noise[middle].std()) / (2 * sigma * w_absmax) - 1) < 0.1
        # clamped fraction = P(G_min + cell + noise < 0)
        fa, fb = a.clamped_fraction(), b.clamped_fraction()
        assert set(fa) == {"main", "minus", "all"} and set(fb) == {"main", "ref", "all"}
        clean = torch.cat([torch.relu(w).flatten(), torch.relu(-w).flatten()]) / w_absmax
        expected = float(normal.cdf(-(clean + g_min) / sigma).mean())
        assert abs(fa["all"] - expected) < 0.01
        assert (expected > 0.25) == (g_min == 0.0)                # ideal cell: half of the zero cells
        assert fb["ref"] == 0.0 and fb["all"] < 0.01              # B: only cells near W' = 0
        assert a.summary()["clamped_fraction"] == fa
    assert _layer("A", HwEffects(b_w=3)).clamped_fraction() == {}
    conductances = _layer("A", HwEffects(sigma=0.3), n_in=128, n_out=128, hw=HW).train().conductances()
    assert all(float(g.min()) >= -1e-7 for g in conductances.values())
    assert float((conductances["minus"] == 0).float().mean()) > 0.01   # some cells sit at G = 0


# ------------------------------ physical cell ------------------------------ #
def test_cell_conductances_follow_g_min_plus_level_times_dg() -> None:
    assert HW.device.g_on_off_ratio == 11.6 and IDEAL.device.g_min_fraction == 0.0
    for b_w in (1, 2, 3):
        a = _layer("A", HwEffects(b_w=b_w), n_in=128, n_out=128, hw=HW).eval()
        g = a.conductances()
        w_absmax = float(a.w_absmax)
        g_min, g_max = G_MIN * w_absmax, (G_MIN + 1) * w_absmax
        values = torch.unique(torch.cat([g["plus"].flatten(), g["minus"].flatten()]))
        assert values.numel() == 2 ** b_w                         # levels 0 ... 2^b_w − 1
        assert float(values[0]) == pytest.approx(g_min) and float(values[-1]) == pytest.approx(g_max)
        assert float(values[-1] / values[0]) == pytest.approx(11.6, rel=1e-5)   # G_max / G_min
        steps = values.diff()
        assert torch.allclose(steps, steps[0].expand_as(steps), rtol=1e-4)      # uniform dG
    b = _layer("B", HwEffects(b_w=3), n_in=128, n_out=128, hw=HW).eval()
    g = b.conductances()
    assert float(g["main"].min()) == pytest.approx(G_MIN)
    assert float(g["main"].max() / g["main"].min()) == pytest.approx(11.6, rel=1e-5)
    # the reference column sits at (G_min + G_max) / 2
    assert torch.allclose(g["reference"], torch.full_like(g["reference"], G_MIN + 0.5))
    assert b.summary()["g_on_off_ratio"] == 11.6
    assert b.summary()["g_min_over_cell_range"] == pytest.approx(G_MIN)


@pytest.mark.parametrize("scheme", ["A", "B"])
@pytest.mark.parametrize("b_w", [None, 1, 3])
def test_g_min_cancels_at_sigma_zero(scheme: str, b_w: int | None) -> None:
    """Scheme A: G_min cancels in G+ − G−. Scheme B: it cancels against the reference column.

    At σ = 0 the layer output with the real on/off ratio is bit-identical to
    the ideal cell (G_min = 0), and the KCL sum computed from the physical
    conductances (G_min included) gives the same result.
    """
    effects = HwEffects(b_w=b_w, b_out=8)
    real = _layer(scheme, effects, hw=SMALL, clip_init=6.0).eval()
    ideal = _layer(scheme, effects, hw=IDEAL_SMALL, clip_init=6.0).eval()
    assert real.g_min_fraction > 0 and ideal.g_min_fraction == 0
    x = torch.randn(32, 20)
    assert torch.equal(real(x), ideal(x))                         # exactly the previous model
    assert torch.equal(real.kcl_sum(x, through_cells=True), ideal.kcl_sum(x, through_cells=True))
    # the same from the physical conductances, in float64
    real, x = real.double(), x.double()
    g = real.conductances()
    part = real.partition
    if scheme == "A":
        assert float(g["plus"].min()) > 0 and float(g["minus"].min()) > 0       # G_min, not 0
        physical = x @ g["plus"].T - x @ g["minus"].T
    else:
        physical = torch.zeros(32, 10, dtype=torch.float64)
        for r0, r1 in part.input_blocks:
            for j, (c0, c1) in enumerate(part.col_blocks):
                reference = x[:, r0:r1] @ g["reference"][j, r0:r1]
                physical[:, c0:c1] += x[:, r0:r1] @ g["main"][c0:c1, r0:r1].T - reference[:, None]
        physical = 2 * real.w_absmax * physical
    expected = real.kcl_sum(x, through_cells=True)
    assert float((physical - expected).abs().max()) <= 1e-12 * float(expected.abs().max()) + 1e-12


def test_whole_model_at_sigma_zero_does_not_depend_on_the_on_off_ratio() -> None:
    reference = _float_model()
    x = torch.randn(64, 490)
    effects = HwEffects.from_defaults(HW)
    for scheme in ("A", "B"):
        outputs = [build_hw_mlp(SPEC, hw, scheme, effects, state=reference.state_dict(),
                                clip_init=[5.0, 5.0, 5.0], input_clip=INPUT_CLIP).eval()(x)
                   for hw in (HW, IDEAL)]
        assert torch.equal(outputs[0], outputs[1])


def test_ideal_cell_reproduces_the_clamp_at_the_zero_level() -> None:
    for scheme in ("A", "B"):
        layer = _layer(scheme, HwEffects(sigma=0.2), n_in=64, n_out=64, hw=IDEAL).eval()
        layer.noise.set_chip(0)
        assert all(float(c.min()) >= 0.0 for c in layer.cells().values())
        assert min(float(c.min()) for c in layer.cells().values()) == 0.0   # clamped at level 0
        real = _layer(scheme, HwEffects(sigma=0.2), n_in=64, n_out=64, hw=HW).eval()
        real.noise.set_chip(0)
        x = torch.randn(4, 64)
        assert not torch.equal(layer(x), real(x))                 # with noise the ratio matters
        for role, cells in real.cells().items():                  # same pattern, lower clamp
            ideal_cells = layer.cells()[role]
            assert bool((cells <= ideal_cells + 1e-7).all())
            unclamped = ideal_cells > 0
            assert torch.allclose(cells[unclamped], ideal_cells[unclamped])


# ------------------------------ design options ------------------------------ #
def test_weight_range_percentile_option() -> None:
    assert HwEffects().weight_range == "max"
    effects = HwEffects(b_w=3, weight_range="percentile", weight_percentile=90.0)
    for scheme in ("A", "B"):
        layer = _layer(scheme, effects, n_in=128, n_out=128, hw=HW).eval()
        w = layer.weight.detach()
        expected = float(w.abs().flatten().kthvalue(int(round(0.9 * w.numel()))).values)
        assert float(layer.w_absmax) == pytest.approx(expected) and expected < float(w.abs().max())
        stored = (layer.cells()["plus"] - layer.cells()["minus"] if scheme == "A"
                  else 2 * layer.w_absmax * (layer.cells()["main"] - 0.5))
        assert float(stored.abs().max()) == pytest.approx(expected, rel=1e-5)   # larger weights saturate
        assert layer.summary()["weight_range"] == "percentile"
    noisy = _layer("A", HwEffects(sigma=0.01, weight_range="percentile", weight_percentile=90.0),
                   n_in=128, n_out=128, hw=IDEAL).eval()
    noisy.noise.set_chip(0)
    assert float(noisy.cells()["plus"].max()) < 1.2 * float(noisy.w_absmax)     # saturated without b_w too
    with pytest.raises(ValueError):
        HwEffects(weight_range="rms")


@pytest.mark.parametrize("scheme", ["A", "B"])
def test_weight_range_mse_option(scheme: str) -> None:
    assert HwEffects.from_defaults(HW).weight_range == "mse"      # hardware.yaml default
    for b_w in (1, 3):
        layer = _layer(scheme, HwEffects(b_w=b_w, weight_range="mse"), n_in=128, n_out=128, hw=HW)
        w = layer.weight.detach()
        w_max = float(w.abs().max())
        assert float(layer.w_absmax) < w_max
        s = layer.summary()
        assert s["weight_range"] == "mse"
        assert s["w_scale_over_max"] == pytest.approx(float(layer.w_absmax) / w_max)
        stored = (layer.cells()["plus"] - layer.cells()["minus"] if scheme == "A"
                  else 2 * layer.w_absmax * (layer.cells()["main"] - 0.5)).detach()
        plain = _layer(scheme, HwEffects(b_w=b_w), n_in=128, n_out=128, hw=HW)
        stored_max = (plain.cells()["plus"] - plain.cells()["minus"] if scheme == "A"
                      else 2 * plain.w_absmax * (plain.cells()["main"] - 0.5)).detach()
        assert float((w - stored).pow(2).sum()) < float((w - stored_max).pow(2).sum())
        assert float(stored.abs().max()) == pytest.approx(float(layer.w_absmax), rel=1e-5)
        if (scheme, b_w) == ("B", 1):                             # binary: scale near mean |W|
            assert float(layer.w_absmax) == pytest.approx(float(w.abs().mean()), abs=0.011 * w_max)
        # recomputed from the latent weights on every training forward pass
        layer.train()
        with torch.no_grad():
            layer.weight.mul_(2.0)
        before = float(layer.w_absmax)
        layer(torch.randn(2, 128))
        assert float(layer.w_absmax) == pytest.approx(2 * before, rel=1e-5)
    # without level quantization there is no error to trade: the scale is max |W|
    noisy = _layer(scheme, HwEffects(sigma=0.1, weight_range="mse"), n_in=128, n_out=128, hw=HW)
    assert noisy.summary()["w_scale_over_max"] == pytest.approx(1.0)


def _signed_stored(layer: CrossbarLinear) -> torch.Tensor:
    """The signed weight the cells of a layer encode (σ = 0)."""
    cells = layer.cells()
    if layer.scheme == "A":
        return (cells["plus"] - cells["minus"]).detach()
    return (2 * layer.w_absmax * (cells["main"] - 0.5)).detach()


T5_SEED0_RUN = REPO_ROOT / "runs" / "20261116-205932_kws_fc_float_s0_cc65"


@pytest.mark.parametrize("source", ["random", "float_checkpoint"])
@pytest.mark.parametrize("b_w_a", [1, 2])
def test_scheme_a_and_scheme_b_one_bit_apart_share_the_signed_weight_grid(
        source: str, b_w_a: int) -> None:
    """Scheme A at b_w and Scheme B at b_w + 1 store the same signed weights at σ = 0.

    Both have 2·2^b_w − 1 signed levels on [−w_absmax, +w_absmax] (A: 2^b_w
    levels per cell of the pair; B, odd grid: 2^(b_w+1) − 1 levels), and the
    MSE weight scale searches the same candidates, so the scale, the level
    set and every quantized weight agree. This is why the KWS-FC "before
    fine-tune" values of A b_w 2 / B b_w 3 (and A b_w 1 / B b_w 2) are equal.
    ``float_checkpoint``: the first KWS-FC layer (490 → 128) of the float seed-0
    folded checkpoint (not in git: skipped where the file is absent).
    """
    b_w_b = b_w_a + 1
    n_signed = signed_levels("A", b_w_a)
    assert n_signed == signed_levels("B", b_w_b) == 2 * 2 ** b_w_a - 1
    if source == "random":
        torch.manual_seed(0)
        weight, bias = 0.1 * torch.randn(128, 490), torch.randn(128)
    else:
        if not (T5_SEED0_RUN / "checkpoints" / "folded.pt").exists():
            pytest.skip("float seed-0 folded checkpoint is not on this machine")
        state = load_run_checkpoint(T5_SEED0_RUN).state
        first = min(int(k.split(".")[0]) for k in state)
        weight, bias = state[f"{first}.weight"].cpu(), state[f"{first}.bias"].cpu()
        assert tuple(weight.shape) == (128, 490)
    layers = {}
    for scheme, b_w in (("A", b_w_a), ("B", b_w_b)):
        layer = CrossbarLinear(490, 128, scheme, HW, HwEffects.from_defaults(
            HW, b_w=b_w, b_out=None, b_in=None, sigma=None)).eval()
        with torch.no_grad():
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)
        layer.refresh_w_absmax()
        assert layer.effects.weight_range == "mse" and layer.summary()["signed_weight_levels"] == n_signed
        layers[scheme] = layer
    scale = float(layers["A"].w_absmax)
    assert float(layers["B"].w_absmax) == pytest.approx(scale, rel=1e-6)
    assert scale < float(weight.abs().max())
    stored_a, stored_b = _signed_stored(layers["A"]), _signed_stored(layers["B"])
    step = 2 * scale / (n_signed - 1)
    index_a, index_b = torch.round(stored_a / step), torch.round(stored_b / step)
    assert torch.equal(index_a, index_b)                          # same quantized weight everywhere
    assert sorted(torch.unique(index_a).tolist()) == list(range(-(n_signed // 2), n_signed // 2 + 1))
    for stored, index in ((stored_a, index_a), (stored_b, index_b)):
        assert torch.allclose(stored, index * step, atol=1e-5 * scale)   # on the grid
    x = torch.randn(64, 490)
    with torch.no_grad():
        out_a, out_b = layers["A"](x), layers["B"](x)
    assert torch.allclose(out_a, out_b, atol=1e-4 * float(out_a.abs().max()))


@pytest.mark.parametrize("b_w", [1, 2, 3])
def test_scheme_b_full_level_option(b_w: int) -> None:
    assert HwEffects.from_defaults(HW).b_w_levels_b == "odd"
    full = _layer("B", HwEffects(b_w=b_w, b_w_levels_b="full"), n_in=128, n_out=128, hw=HW).eval()
    cells = full.cells()
    levels = torch.unique(cells["main"])
    assert levels.numel() == 2 ** b_w                             # all 2^b_w levels
    assert not bool((levels == 0.5).any())                        # no zero weight
    assert torch.equal(cells["reference"], torch.full_like(cells["reference"], 0.5))
    below, above = levels[levels < 0.5].max(), levels[levels > 0.5].min()
    assert float(below + above) == pytest.approx(1.0)             # reference between two levels
    s = full.summary()
    assert (s["b_w_levels_B"], s["cell_levels"], s["signed_weight_levels"]) == (
        "full", 2 ** b_w, 2 ** b_w)
    a = _layer("A", HwEffects(b_w=b_w, b_w_levels_b="full"), n_in=128, n_out=128, hw=HW)
    assert a.summary()["cell_levels"] == 2 ** b_w and a.summary()["b_w_levels_B"] is None
    with pytest.raises(ValueError):
        HwEffects(b_w_levels_b="even")


@pytest.mark.parametrize("scheme", ["A", "B"])
def test_training_resamples_and_eval_uses_fixed_chips(scheme: str) -> None:
    reference = _float_model()
    model = build_hw_mlp(SPEC, HW, scheme, HwEffects(sigma=0.1), state=reference.state_dict())
    x = torch.randn(8, 490)
    model.train()
    assert not torch.equal(model(x), model(x))
    model.eval()
    with pytest.raises(RuntimeError, match="set_chip"):
        model(x)
    outputs = []
    for seed in HW.hw_effects.eval_noise_seeds():
        model.set_chip(seed)
        outputs.append(model(x))
        assert torch.equal(outputs[-1], model(x))
    assert len({tuple(o.flatten().tolist()) for o in outputs}) == 5
    again = build_hw_mlp(SPEC, HW, scheme, HwEffects(sigma=0.1), state=reference.state_dict()).eval()
    again.set_chip(HW.hw_effects.eval_noise_seeds()[2])
    assert torch.equal(again(x), outputs[2])                      # reproducible across models


def test_common_random_numbers_across_sweep_points_and_schemes() -> None:
    def cells(scheme: str, **effects) -> dict[str, torch.Tensor]:  # noqa: ANN003
        layer = _layer(scheme, HwEffects(**effects), n_in=16, n_out=8, hw=HW).eval()
        layer.noise.set_chip(1)
        return layer.cells()

    a1, a2 = cells("A", sigma=0.02), cells("A", sigma=0.04, b_w=3, b_out=4)
    b1 = cells("B", sigma=0.02)
    clean_a = _layer("A", n_in=16, n_out=8, hw=HW)
    w, w_absmax = clean_a.weight.detach(), float(clean_a.w_absmax)
    z_a1 = (a1["plus"] - torch.relu(w)) / (0.02 * w_absmax)
    z_b1 = (b1["main"] - (w / (2 * w_absmax) + 0.5)) / 0.02
    unclamped = (a1["plus"] > 0) & (b1["main"] > 0)
    assert float(unclamped.float().mean()) > 0.5
    assert torch.allclose(z_a1[unclamped], z_b1[unclamped], atol=1e-4)   # same pattern in A and B
    quantized = clean_a.weight.new_tensor(0.0)
    del quantized
    plus_q = _layer("A", HwEffects(b_w=3), n_in=16, n_out=8, hw=HW).eval().cells()["plus"]
    z_a2 = (a2["plus"] - plus_q) / (0.04 * w_absmax)
    both = (a1["plus"] > 0) & (a2["plus"] > 0)
    assert torch.allclose(z_a1[both], z_a2[both], atol=1e-4)      # same pattern at another point


# ------------------------------ input clip fold ------------------------------ #
def test_input_clip_tensor() -> None:
    assert input_clip_tensor(INPUT_CLIP, "global", 490).shape == ()
    per = input_clip_tensor(INPUT_CLIP, "per_coefficient", 490)
    assert per.shape == (490,)
    assert per.reshape(49, 10)[7].tolist() == pytest.approx(INPUT_CLIP["per_coefficient"])
    with pytest.raises(ValueError):
        input_clip_tensor(INPUT_CLIP, "per_coefficient", 485)


@pytest.mark.parametrize("mode", ["global", "per_coefficient"])
@pytest.mark.parametrize("scheme", ["A", "B"])
def test_input_clip_folds_exactly_into_the_first_layer(mode: str, scheme: str) -> None:
    """(W·diag(clip)) · Q(x/clip) equals W · (clip·Q(x/clip)): the per-input clip is a row scale."""
    reference = _float_model().double()
    effects = HwEffects(b_in=5, input_clip_mode=mode)
    model = build_hw_mlp(SPEC, HW, scheme, effects, state=reference.state_dict(),
                         input_clip=INPUT_CLIP).double().eval()
    x = torch.randn(64, 490, dtype=torch.float64) * 3
    clip = input_clip_tensor(INPUT_CLIP, mode, 490).double()
    step = clip / 15                                              # 31 levels
    x_hat = torch.clamp(torch.round(x / step), -15, 15) * step    # quantized in feature units
    expected = reference(x_hat)
    assert float((model(x) - expected).abs().max()) <= 1e-10
    first = model.layers[0]
    assert torch.allclose(first.input_scale, clip.expand(490))
    assert torch.equal(first.effective_weight(), first.weight * clip)   # folded into the rows
    assert float(first.w_absmax) == pytest.approx(float((first.weight * clip).abs().max()))
    assert all(l.input_scale is None for l in model.layers[1:])   # first layer only
    u = model.input_quant(x)
    assert float(u.abs().max()) == 1.0 and torch.unique(u).numel() == 31
    with pytest.raises(ValueError, match="input_clip"):
        build_hw_mlp(SPEC, HW, scheme, effects)


# ---------------------------- from a float run ----------------------------- #
def test_model_from_run_verifies_the_checkpoint_and_records_the_clip_init(tmp_path) -> None:  # noqa: ANN001
    reference = _float_model().eval()
    stats = layer_statistics(reference, torch.randn(2000, 490))
    run_dir = create_run_dir("float", {}, 0, runs_root=tmp_path)
    (run_dir / "checkpoints").mkdir()
    path = run_dir / "checkpoints" / "folded.pt"
    torch.save(reference.state_dict(), path)
    write_metrics(run_dir, {"val_layer_statistics_folded": stats,
                            HASH_KEY: {"folded.pt": file_sha256(path)}})
    effects = HwEffects.from_defaults(HW)
    model, source = hw_model_from_run(run_dir, SPEC, HW, "B", effects, input_clip=INPUT_CLIP)
    assert source.checkpoint == {"path": str(path), "sha256": file_sha256(path)}
    assert source.clip_init == [s["p99_9_abs"] for s in stats]    # 99.9th percentile, not the max
    assert source.clip_init != [s["max_abs"] for s in stats] and "p99_9" in source.clip_statistic
    summary = model.summary()
    assert [s["clip_init"] for s in summary] == source.clip_init
    assert [s["clip"] for s in summary] == pytest.approx(source.clip_init)
    assert [(s["layer"], s["b_out"], s["output_levels"]) for s in summary] == [
        ("L1", 8, 255), ("L2", 8, 255), ("L3", 8, 255)]
    assert torch.equal(model.layers[2].weight, reference[4].weight)
    model.eval()(torch.randn(4, 490))
    assert all(0 <= s["fraction_at_clip"] <= 1 and s["output_std"] > 0 for s in model.summary())
    assert clip_init_from_metrics({"val_layer_statistics_folded": stats}, 100.0)[0] == [
        s["max_abs"] for s in stats]
    with pytest.raises(ValueError, match="no saved statistic"):
        clip_init_from_metrics({"val_layer_statistics_folded": stats}, 99.0)
    with path.open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(CheckpointError, match="does not match"):
        hw_model_from_run(run_dir, SPEC, HW, "B", effects, input_clip=INPUT_CLIP)
