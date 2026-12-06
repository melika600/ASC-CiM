"""L4 cost model: ENOB fit, T_acc, latency, energy terms, area, provenance."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch
import yaml

from ascim.cost.circuit import CIRCUIT_PATH, load_circuit, parse_circuit
from ascim.cost.column_current import typical_currents
from ascim.cost.enob import OutOfRange, fit_enob, isotonic, load_enob_table
from ascim.cost.model import (
    ENERGY_TERMS,
    PARAMETER_TERMS,
    conductance_sums,
    divider_ratio,
    energy_terms,
    latency_ms,
    layer_counts,
    layer_t_acc,
    model_area_um2,
    required_bits,
)
from ascim.hw.effects import HwEffects
from ascim.hw.model import build_hw_mlp
from ascim.models.mlp import build_mlp
from ascim.utils.config import CircuitConfig, load_hardware, load_models, load_workloads
from ascim.utils.provenance import REPO_ROOT

HW = load_hardware()
MODELS = load_models(HW)
CIRCUIT = load_circuit()
FITS = fit_enob(load_enob_table(CIRCUIT.enob_path), CIRCUIT.t_acc_range_ms)


def test_enob_table_and_fit_are_monotone() -> None:
    assert sorted(FITS) == [10e3, 50e3, 100e3]
    for fit in FITS.values():
        assert fit.t_range_ms == (0.2, 2.5)
        grid = [0.2 + i * (2.3 / 400) for i in range(401)]
        values = [fit.enob(t) for t in grid]
        assert all(b >= a - 1e-12 for a, b in zip(values, values[1:], strict=False))
    assert isotonic([1.0, 3.0, 2.0, 4.0]) == [1.0, 2.5, 2.5, 4.0]
    assert FITS[10e3].enob(0.2) == pytest.approx(5.6) and FITS[100e3].enob(2.5) == pytest.approx(11.1)


def test_t_acc_is_monotone_in_bits_and_floor_flagged() -> None:
    for fit in FITS.values():
        bits = [b for b in range(2, 12) if b <= fit.enob_points[-1]]
        times = [fit.shortest_t_acc(b).t_acc_ms for b in bits]
        assert all(b >= a for a, b in zip(times, times[1:], strict=False))
        assert fit.enob(fit.shortest_t_acc(bits[-1]).t_acc_ms) >= bits[-1] - 1e-9
    choice = FITS[50e3].shortest_t_acc(6)
    assert choice.at_floor and choice.t_acc_ms == 0.2
    six = FITS[10e3].shortest_t_acc(6)                  # between (0.2, 5.6) and (0.3, 6.1)
    assert not six.at_floor and six.t_acc_ms == pytest.approx(0.28)
    assert FITS[100e3].shortest_t_acc(10.45).t_acc_ms == pytest.approx(1.5)   # flat part: earliest


def test_out_of_range_is_refused() -> None:
    fit = FITS[10e3]
    for t in (0.1, 2.6):
        with pytest.raises(OutOfRange):
            fit.enob(t)
    with pytest.raises(OutOfRange):
        fit.shortest_t_acc(8)                           # highest ENOB at 10 kHz is 7.85
    with pytest.raises(OutOfRange):
        layer_t_acc(fit, [6, 8, 6])


def test_kws_tc_latency_is_20_windows() -> None:
    passes = load_workloads()["kws_tc"].passes_per_inference
    assert passes == 20
    t = [c for c, _ in layer_t_acc(FITS[10e3], [4] * len(MODELS["kws_tc"].layers))]
    assert latency_ms(t, passes) == pytest.approx(20 * latency_ms(t, 1))
    layers = layer_counts(MODELS["kws_tc"], "A", HW)
    g = [100.0] * len(layers)
    one = energy_terms(layers, t, 10e3, CIRCUIT, g, 1)
    twenty = energy_terms(layers, t, 10e3, CIRCUIT, g, passes)
    assert all(twenty[k] == pytest.approx(20 * one[k]) for k in ENERGY_TERMS)


def test_layer_counts() -> None:
    a = layer_counts(MODELS["kws_fc"], "A", HW)
    b = layer_counts(MODELS["kws_fc"], "B", HW)
    assert [l.encoders for l in a] == [490, 0, 0] and [l.readouts for l in a] == [128, 128, 12]
    assert [l.relus for l in a] == [128, 128, 0]
    assert sum(l.rows_driven for l in a) == 1492 and sum(l.rows_driven for l in b) == 746
    assert [l.ref_mirrors for l in a] == [0, 0, 0] and [l.ref_mirrors for l in b] == [4, 1, 1]


@pytest.mark.parametrize("param", [p for p, t in PARAMETER_TERMS.items()
                                   if set(t) <= set(ENERGY_TERMS) and not p.startswith("a_")])
def test_energy_parameter_changes_only_its_terms(param: str) -> None:
    layers = layer_counts(MODELS["kws_fc"], "B", HW)          # B: every term is non-zero
    t, g = [0.3, 0.3, 0.3], [500.0, 200.0, 50.0]
    base = energy_terms(layers, t, 50e3, CIRCUIT, g, 1)
    assert all(v > 0 for v in base.values())
    changed = energy_terms(layers, t, 50e3, CIRCUIT.scaled(param, 10.0), g, 1)
    moved = {k for k in ENERGY_TERMS if changed[k] != pytest.approx(base[k])}
    assert moved == set(PARAMETER_TERMS[param])


@pytest.mark.parametrize("param", ["a_cell", "a_readout", "a_encoder", "a_ref_mirror"])
def test_area_parameter_changes_only_its_terms(param: str) -> None:
    base = model_area_um2(MODELS["kws_fc"], "B", HW, CIRCUIT)
    changed = model_area_um2(MODELS["kws_fc"], "B", HW, CIRCUIT.scaled(param, 10.0))
    moved = {k for k in base if changed[k] != pytest.approx(base[k])}
    assert moved == set(PARAMETER_TERMS[param])
    assert model_area_um2(MODELS["kws_fc"], "A", HW, CIRCUIT)["ref_mirror"] == 0.0


def test_pass_charging_bounds_layer_charging() -> None:
    layers = layer_counts(MODELS["ae_256s"], "A", HW)
    t, g = [0.2, 0.3, 0.2, 0.4, 0.2, 0.2], [10.0] * 6
    per_pass = energy_terms(layers, t, 50e3, CIRCUIT, g, 1, "pass")
    per_layer = energy_terms(layers, t, 50e3, CIRCUIT, g, 1, "layer")
    assert all(per_layer[k] <= per_pass[k] + 1e-30 for k in ENERGY_TERMS)
    assert per_layer["encoder"] == pytest.approx(per_pass["encoder"] * 0.2 / sum(t))


def test_circuit_provenance_required(tmp_path: Path) -> None:
    raw = yaml.safe_load(CIRCUIT_PATH.read_text())
    assert set(CIRCUIT.assumed) >= {"v_read", "p_readout"}
    assert "conductance" not in CIRCUIT.assumed                       # Liehr et al. 2022, Fig. 3
    assert CIRCUIT.conductance_provenance["provenance"] == "published"
    assert CIRCUIT.enob_provenance["provenance"] == "published"
    assert (CIRCUIT.g_min_uS, CIRCUIT.g_max_uS) == (13.8, 160.0)
    for change, message in [
        (lambda r: r["parameters"]["p_relu"].pop("provenance"), "provenance"),
        (lambda r: r["parameters"]["v_read"].update(provenance="guess"), "provenance"),
        (lambda r: r["enob_table"].pop("figure"), "figure"),
        (lambda r: r["parameters"]["a_cell"].update(provenance="measured"), "source"),
        (lambda r: r["parameters"].pop("e_rowdrive"), "missing"),
        (lambda r: r["parameters"]["p_readout"].pop("at_fc_hz"), "at_fc_hz"),
        (lambda r: r["parameters"]["p_encoder"].pop("scaling_provenance"), "scaling_provenance"),
        (lambda r: r["divider_check"]["input_fraction"].pop("provenance"), "provenance"),
    ]:
        bad = json.loads(json.dumps(raw))
        change(bad)
        with pytest.raises(ValueError, match=message):
            parse_circuit(bad, HW)


@pytest.mark.parametrize("encoding", ["bipolar", "unipolar"])
@pytest.mark.parametrize("scheme", ["A", "B"])
def test_conductance_sums_match_typical_currents(scheme: str, encoding: str) -> None:
    hw = dataclasses.replace(HW, circuit=CircuitConfig(0.2, 2000.0, 1.0, encoding))  # test values
    model = build_hw_mlp(MODELS["kws_fc"], hw, scheme, HwEffects.from_defaults(hw),
                         state=build_mlp(MODELS["kws_fc"]).state_dict(), clip_init=[3.0] * 3,
                         input_clip={"global": 4.0, "per_coefficient": [4.0] * 10}).eval()
    x = torch.randn(64, 490) * 2
    sums = conductance_sums(model, x, 13.8, 160.0, encoding)
    assert len(sums) == 3 and all(s > 0 for s in sums)
    assert sum(sums) == pytest.approx(typical_currents(model, x, hw, "kws_fc").total_g_uS)


def test_required_bits_synthetic_and_kws_fc() -> None:
    rows = [{"scheme": "A", "point": "default", "effect": None, "value": None, "b_out": 8,
             "float_test": 0.90, "test_after_mean": 0.885}]
    rows += [{"scheme": "A", "point": f"b_out{b}", "effect": "b_out", "value": b, "b_out": b,
              "float_test": 0.90, "test_after_mean": m}
             for b, m in [(2, 0.6), (4, 0.886), (5, 0.892), (8, 0.895)]]
    req = required_bits(rows, "A")
    assert (req.b_req, req.swept, req.reference_metric) == (4, True, 0.895)
    assert req.b_req_vs_float == 5
    only_default = required_bits(rows[:1], "A")
    assert (only_default.b_req, only_default.swept, only_default.b_req_vs_float) == (8, False, None)
    summary = REPO_ROOT / "runs" / "20261123-041116_kws_fc_full_summary_f6d7" / "metrics.json"
    if summary.exists():                                         # KWS-FC sweep result (tracked metrics)
        kws = json.loads(summary.read_text())["rows"]
        assert required_bits(kws, "A").b_req == 6 and required_bits(kws, "B").b_req == 5
        assert required_bits(kws, "A").b_req_vs_float == 6
        assert required_bits(kws, "B").b_req_vs_float is None


def test_published_modulator_power_and_divider_check() -> None:
    p = CIRCUIT["p_readout"]
    assert (p.provenance, p.scaling_provenance) == ("published", "assumed") and p.assumed
    assert p.at(5952.38) == pytest.approx(30e-9)                     # the published point
    assert p.at(50e3) == pytest.approx(30e-9 * 50e3 / 5952.38)       # assumed ∝ fc
    assert "p_readout" in CIRCUIT.assumed and "p_encoder" in CIRCUIT.assumed
    assert CIRCUIT["i_in_max_modulator"].si == pytest.approx(0.5e-6)
    assert [i.si for i in CIRCUIT.divider_iref] == pytest.approx([5e-9, 0.5e-6])
    assert CIRCUIT.divider_fraction.value == 0.65 and CIRCUIT.divider_k_limit == 1e4
    assert CIRCUIT.divider_fraction.provenance == "published"            # Sec. 6, Table 8
    assert [i.provenance for i in CIRCUIT.divider_iref] == ["published", "assumed"]
    assert divider_ratio(3250.0, 5e-9, 0.65) == pytest.approx(1e6)    # 3.25 mA / 3.25 nA
    assert divider_ratio(0.325, 0.5e-6, 0.65) == pytest.approx(1.0)
