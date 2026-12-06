"""L4 analytic cost model: latency, energy and area per model, scheme and fc.

Usage:
    python scripts/cost.py [--out reports/cost] [--device cpu]

Inputs:
* required bits: the summary runs of the KWS-FC, KWS-TC and AE-256S
  (reduced set) sweeps (``SUMMARIES``): b_req = smallest b_out within 1 pp
  (0.01 AUC) of the same scheme's b_out 8 point (``ascim.cost.model.required_bits``);
* ENOB(fc, T_acc): ``data/circuit/enob_vs_tacc_65nm.csv`` (EAS-CiM 2.0 Fig. 2b);
* circuit / device parameters with provenance: ``configs/circuit_65nm.yaml``;
* tiles, rows driven, readouts: the mapper; passes per inference: ``configs/workloads.yaml``;
* Σ G·duty per layer: every sweep point's fine-tuned hardware model
  (``checkpoints/hw_finetuned.pt``), rebuilt from its run, on one calibration batch
  of ``CALIBRATION_VECTORS`` validation vectors (mean over the point's seeds).

Writes a provenance run ``runs/<ts>_cost_<sfx>/`` (``metrics.json`` = ``cost.json``)
and ``--out``: ``cost_table.md``, ``cost.json``, ``README.md`` (assumed parameters),
``latency_vs_fc``, ``energy_breakdown``, ``pareto`` (PNG at 300 dpi and PDF).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ascim.cost.circuit import CIRCUIT_PATH, CircuitParams, load_circuit  # noqa: E402
from ascim.cost.column_current import typical_currents, worst_case_currents  # noqa: E402
from ascim.cost.enob import EnobFit, OutOfRange, fit_enob, load_enob_table  # noqa: E402
from ascim.cost.model import (  # noqa: E402
    AREA_TERMS,
    ENERGY_TERMS,
    PARAMETER_TERMS,
    BitRequirement,
    LayerCounts,
    conductance_sums,
    cycles,
    divider_ratio,
    energy_terms,
    latency_ms,
    layer_counts,
    layer_t_acc,
    model_area_um2,
    required_bits,
)
from ascim.hw.effects import HwEffects  # noqa: E402
from ascim.hw.model import HwMLP, build_hw_mlp  # noqa: E402
from ascim.mapping.tiles import map_model  # noqa: E402
from ascim.utils.config import HardwareConfig, ModelSpec, load_hardware, load_models, load_workloads  # noqa: E402
from ascim.utils.logging import get_logger  # noqa: E402
from ascim.utils.provenance import DEFAULT_RUNS_ROOT, REPO_ROOT, create_run_dir, write_metrics  # noqa: E402

SUMMARIES = {
    "kws_fc": "runs/20261123-041116_kws_fc_full_summary_f6d7",
    "kws_tc": "runs/20261201-205253_kws_tc_full_summary_591e",
    "ae_256s": "runs/20261204-205843_ae_256s_reduced_summary_ab7c",  # reduced set
}
LABEL = {"kws_fc": "KWS-FC", "kws_tc": "KWS-TC", "ae_256s": "AE-256S"}
WORKLOAD = {"kws_fc": "kws", "kws_tc": "kws", "ae_256s": "ad"}
METRIC = {"kws": "top-1 accuracy", "ad": "AUC"}
SCHEMES = ("A", "B")
ENCODINGS = ("bipolar", "unipolar")
CALIBRATION_VECTORS = 1024
TOLERANCE = 0.01                                # 1 pp accuracy / 0.01 AUC
SCHEME_COLOR = {"A": "#257de0", "B": "#f47230"}
TERM_COLOR = {"readout": "#257de0", "encoder": "#9dc8f7", "relu": "#2e9e6b",
              "ref_mirror": "#f47230", "cells": "#7a4fd0", "rowdrive": "#b9b9b9"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
FLOOR = "≤ 0.2 ms (range floor)"


# ------------------------------- data and models ----------------------------- #
class Calibration:
    """One fixed calibration batch per workload: every k-th validation vector."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._kws: torch.Tensor | None = None
        self._ad: dict[tuple[str, int], torch.Tensor] = {}

    @staticmethod
    def _every_kth(x: torch.Tensor) -> torch.Tensor:
        step = max(1, x.shape[0] // CALIBRATION_VECTORS)
        return x[::step][:CALIBRATION_VECTORS].contiguous()

    def batch(self, workload: str, config: dict[str, Any]) -> torch.Tensor:
        if workload == "kws":
            if self._kws is None:
                from ascim.data.kws_cache import open_cache
                from ascim.data.kws_config import load_kws_config
                from ascim.train.loop import flat_part
                cache = open_cache(load_kws_config())
                if cache is None:
                    raise RuntimeError("KWS feature cache not found under $ASCIM_DATA")
                self._kws = self._every_kth(flat_part(cache, "val", self.device)[0])
            return self._kws
        key = (str(config["normalization"]), int(config["frames_per_vector"]))
        if key not in self._ad:
            from ascim.data.ad_cache import open_cache
            from ascim.data.ad_config import load_ad_config
            from ascim.data.logmel import to_vectors
            cache = open_cache(load_ad_config())
            if cache is None:
                raise RuntimeError("AD feature cache not found under $ASCIM_DATA")
            val = cache.load("val", key[0], key[1])
            self._ad[key] = self._every_kth(to_vectors(val.frames.to(self.device), key[1]))
        return self._ad[key]


def rebuild(run: Path, spec: ModelSpec, hw: HardwareConfig, device: torch.device) -> HwMLP:
    """A sweep point's fine-tuned hardware model, rebuilt from its run, at σ = 0.

    The conductances are the programmed targets of the trained weights (cell
    noise is zero-mean; same convention as ``typical_currents``).
    """
    metrics = json.loads((run / "metrics.json").read_text())
    config = yaml.safe_load((run / "config.yaml").read_text())
    effects = {**metrics["effects"], "sigma": 0.0}
    model = build_hw_mlp(spec, hw, config["scheme"], HwEffects(**effects),
                         input_clip=config["input_clip"],
                         workload=load_workloads().get(spec.name))
    model.load_state_dict(torch.load(run / "checkpoints" / "hw_finetuned.pt",
                                     map_location=device), strict=True)
    return model.to(device).eval()


def point_g_sums(runs: list[Path], spec: ModelSpec, hw: HardwareConfig, circuit: CircuitParams,
                 calibration: Calibration, device: torch.device) -> dict[str, list[float]]:
    """Per encoding, per layer Σ G·duty (µS), mean over the point's seeds."""
    out: dict[str, list[list[float]]] = {e: [] for e in ENCODINGS}
    for run in runs:
        config = yaml.safe_load((run / "config.yaml").read_text())
        model = rebuild(run, spec, hw, device)
        x = calibration.batch(WORKLOAD[spec.name], config)
        for encoding in ENCODINGS:
            out[encoding].append(conductance_sums(model, x, circuit.g_min_uS, circuit.g_max_uS,
                                                  encoding))
    return {e: [sum(v) / len(v) for v in zip(*sums, strict=True)] for e, sums in out.items()}


def column_currents(runs: list[Path], spec: ModelSpec, scheme: str, hw: HardwareConfig,
                    circuit: CircuitParams, calibration: Calibration, device: torch.device,
                    ) -> dict[str, Any]:
    """Largest combined column current (after M8/KCL) and the divider ratio K, report only.

    Typical: the ``typical_currents`` of the operating point's trained models
    (bipolar duty, programmed conductances; the largest over the point's seeds).
    Worst case: the ``worst_case_currents`` of the mapping (every input on at
    G_max). Currents = conductance × V_read of ``circuit_65nm.yaml``.
    """
    v = circuit["v_read"].si
    typical_g = 0.0
    for run in runs:
        config = yaml.safe_load((run / "config.yaml").read_text())
        model = rebuild(run, spec, hw, device)
        x = calibration.batch(WORKLOAD[spec.name], config)
        typical_g = max(typical_g, typical_currents(model, x, hw, spec.name,
                                                    encoding="bipolar").max_combined_g_uS)
    worst_g = worst_case_currents(map_model(spec, scheme, hw), hw).max_combined_g_uS
    out: dict[str, Any] = {"v_read_v": v, "input_ceiling_uA": circuit["i_in_max_modulator"].value,
                           "input_fraction": circuit.divider_fraction.value,
                           "k_limit": circuit.divider_k_limit, "cases": {}}
    for case, g in (("typical", typical_g), ("worst_case", worst_g)):
        i_uA = g * v                                              # µS × V = µA
        ks = [{"iref_a": p.si, "iref_label": f"{p.value:g} {p.unit.replace('u', 'µ')}", "provenance": p.provenance,
               "k": divider_ratio(i_uA, p.si, circuit.divider_fraction.value)}
              for p in circuit.divider_iref]
        for k in ks:
            k["divider_limited"] = k["k"] > circuit.divider_k_limit
        out["cases"][case] = {"g_max_combined_uS": g, "i_col_max_uA": i_uA,
                              "over_input_ceiling": i_uA / circuit["i_in_max_modulator"].value,
                              "k": ks}
    return out


# --------------------------------- evaluation -------------------------------- #
def operating(fit: EnobFit, bits: int, counts: list[LayerCounts], circuit: CircuitParams,
              g: dict[str, list[float]], passes: int) -> dict[str, Any]:
    """Latency and energy of one model × scheme × fc at ``bits`` on every layer."""
    try:
        chosen = layer_t_acc(fit, [bits] * len(counts))
    except OutOfRange as error:
        return {"fc_hz": fit.fc_hz, "out_of_range": True, "reason": str(error)}
    t = [c for c, _ in chosen]
    main = energy_terms(counts, t, fit.fc_hz, circuit, g["bipolar"], passes, "pass")
    lower = energy_terms(counts, t, fit.fc_hz, circuit, g["bipolar"], passes, "layer")
    unipolar = energy_terms(counts, t, fit.fc_hz, circuit, g["unipolar"], passes, "pass")
    lat = latency_ms(t, passes)
    return {"fc_hz": fit.fc_hz, "out_of_range": False, "t_acc_ms": t,
            "at_floor": [f for _, f in chosen], "upper_bound": any(f for _, f in chosen),
            "cycles": cycles(t, fit.fc_hz, passes), "latency_ms": lat,
            "inferences_per_s": 1e3 / lat,
            "energy_terms_j": main, "energy_j": sum(main.values()),
            "energy_lower_bound_j": sum(lower.values()), "energy_lower_terms_j": lower,
            "energy_unipolar_j": sum(unipolar.values()),
            "dominant_term": max(main, key=main.get)}


def evaluate(hw: HardwareConfig, models: dict[str, ModelSpec], circuit: CircuitParams,
             fits: dict[float, EnobFit], device: torch.device, log: Any) -> dict[str, Any]:
    """Everything that goes into cost.json."""
    calibration = Calibration(device)
    workloads = load_workloads()
    out: dict[str, Any] = {"models": {}, "pareto": []}
    for name, summary in SUMMARIES.items():
        spec, passes = models[name], workloads[name].passes_per_inference
        data = json.loads((REPO_ROOT / summary / "metrics.json").read_text())
        rows, raw = data["rows"], data["raw"]
        entry: dict[str, Any] = {"label": LABEL[name], "metric": METRIC[WORKLOAD[name]],
                                 "summary_run": summary, "passes_per_inference": passes,
                                 "schemes": {}}
        for scheme in SCHEMES:
            req: BitRequirement = required_bits(rows, scheme, TOLERANCE)
            counts = layer_counts(spec, scheme, hw)
            g_by_point: dict[str, dict[str, list[float]]] = {}
            for row in (r for r in rows if r["scheme"] == scheme):
                runs = [REPO_ROOT / "runs" / r["run_dir"] for r in raw
                        if r["scheme"] == scheme and r["point"] == row["point"]]
                g_by_point[row["point"]] = point_g_sums(runs, spec, hw, circuit, calibration,
                                                        device)
                log(f"{name} {scheme} {row['point']}: Σ G·duty per layer (bipolar, µS) "
                    f"{[round(v, 1) for v in g_by_point[row['point']]['bipolar']]}")
            op_point = next((r["point"] for r in rows if r["scheme"] == scheme
                             and r["effect"] == "b_out" and int(r["value"]) == req.b_req),
                            "default")
            g = g_by_point[op_point]
            op_runs = [REPO_ROOT / "runs" / r["run_dir"] for r in raw
                       if r["scheme"] == scheme and r["point"] == op_point]
            currents = column_currents(op_runs, spec, scheme, hw, circuit, calibration, device)
            per_fc = [operating(fit, req.b_req, counts, circuit, g, passes)
                      for fit in fits.values()]
            entry["schemes"][scheme] = {
                "b_req": req.b_req, "b_req_swept": req.swept,
                "b_req_vs_float": req.b_req_vs_float, "reference_bits": req.reference_bits,
                "reference_metric": req.reference_metric, "float_metric": req.float_metric,
                "b_out_points": [list(p) for p in req.points], "operating_point": op_point,
                "layers": [vars(c) for c in counts], "tiles": sum(c.tiles for c in counts),
                "g_sum_uS": g, "per_fc": per_fc, "column_current": currents,
            }
            for row in (r for r in rows if r["scheme"] == scheme):
                out["pareto"].append({
                    "model": name, "scheme": scheme, "point": row["point"],
                    "effect": row["effect"], "value": row["value"], "b_out": int(row["b_out"]),
                    "metric": row["test_after_mean"], "metric_std": row["test_after_std"],
                    "float_metric": row["float_test"],
                    "per_fc": {str(int(fit.fc_hz)): operating(
                        fit, int(row["b_out"]), counts, circuit, g_by_point[row["point"]], passes)
                        for fit in fits.values()}})
        out["models"][name] = entry
    return out


def finish(out: dict[str, Any], hw: HardwareConfig, models: dict[str, ModelSpec],
           circuit: CircuitParams, fits: dict[float, EnobFit]) -> dict[str, Any]:
    """Normalization, energy-optimal fc, ratios, area and sensitivity (no model evaluation)."""
    ref = circuit.reference_point
    ref_op = next(o for o in out["models"][ref["model"]]["schemes"][ref["scheme"]]["per_fc"]
                  if o["fc_hz"] == float(ref["fc_hz"]))
    e_ref = ref_op["energy_j"]
    out["reference"] = {**ref, "energy_j": e_ref}

    def norm(op: dict[str, Any]) -> None:
        if not op["out_of_range"]:
            op["energy_norm"] = op["energy_j"] / e_ref
            op["energy_lower_bound_norm"] = op["energy_lower_bound_j"] / e_ref
            op["energy_unipolar_norm"] = op["energy_unipolar_j"] / e_ref

    for entry in out["models"].values():
        for s in entry["schemes"].values():
            for op in s["per_fc"]:
                norm(op)
            ok = [o for o in s["per_fc"] if not o["out_of_range"]]
            best = min(ok, key=lambda o: o["energy_j"])
            s["energy_optimal_fc_hz"] = best["fc_hz"]
    for p in out["pareto"]:
        for op in p["per_fc"].values():
            norm(op)
        opt = out["models"][p["model"]]["schemes"][p["scheme"]]["energy_optimal_fc_hz"]
        p["energy_optimal_fc_hz"] = opt
    # A vs B ratios
    out["ratios_b_over_a"] = {}
    for name, entry in out["models"].items():
        a, b = entry["schemes"]["A"], entry["schemes"]["B"]
        per_fc = {}
        for oa, ob in zip(a["per_fc"], b["per_fc"], strict=True):
            if not (oa["out_of_range"] or ob["out_of_range"]):
                per_fc[str(int(oa["fc_hz"]))] = {"latency": ob["latency_ms"] / oa["latency_ms"],
                                                 "energy": ob["energy_j"] / oa["energy_j"]}
        opt_a = next(o for o in a["per_fc"] if o["fc_hz"] == a["energy_optimal_fc_hz"])
        opt_b = next(o for o in b["per_fc"] if o["fc_hz"] == b["energy_optimal_fc_hz"])
        out["ratios_b_over_a"][name] = {
            "per_fc": per_fc,
            "at_energy_optimal_fc": {"latency": opt_b["latency_ms"] / opt_a["latency_ms"],
                                     "energy": opt_b["energy_j"] / opt_a["energy_j"]}}
    # area
    out["area"] = []
    for size in hw.tile.sizes:
        sized = hw.with_tile_size(size)
        for name in SUMMARIES:
            for scheme in SCHEMES:
                terms = model_area_um2(models[name], scheme, sized, circuit)
                out["area"].append({"model": name, "scheme": scheme, "tile_size": size,
                                    "tiles": map_model(models[name], scheme, sized).tiles,
                                    "area_terms_um2": terms, "area_um2": sum(terms.values())})
    base = {(a["model"], a["scheme"]): a["area_um2"] for a in out["area"]
            if a["tile_size"] == hw.tile.rows}
    for a in out["area"]:
        a["relative_to_scheme_A_project_tile"] = a["area_um2"] / base[(a["model"], "A")]
        a["relative_to_same_scheme_project_tile"] = a["area_um2"] / base[(a["model"], a["scheme"])]
    out["sensitivity"] = sensitivity(out, hw, models, circuit, fits)
    return out


def sensitivity(out: dict[str, Any], hw: HardwareConfig, models: dict[str, ModelSpec],
                circuit: CircuitParams, fits: dict[float, EnobFit]) -> list[dict[str, Any]]:
    """One assumed parameter at a time × each factor, at each model × scheme's energy-optimal fc."""
    workloads = load_workloads()
    rows = []
    for param in circuit.assumed:
        for factor in circuit.sensitivity_factors:
            scaled = circuit.scaled(param, factor)
            entry: dict[str, Any] = {"parameter": param, "factor": factor,
                                     "terms": list(PARAMETER_TERMS[param]), "models": {}}
            for name, m in out["models"].items():
                res = {}
                for scheme, s in m["schemes"].items():
                    fc = s["energy_optimal_fc_hz"]
                    op = next(o for o in s["per_fc"] if o["fc_hz"] == fc)
                    counts = [LayerCounts(**c) for c in s["layers"]]
                    terms = energy_terms(counts, op["t_acc_ms"], fc, scaled, s["g_sum_uS"]["bipolar"],
                                         workloads[name].passes_per_inference)
                    area = sum(model_area_um2(models[name], scheme, hw, scaled).values())
                    res[scheme] = {"energy_rel": sum(terms.values()) / op["energy_j"],
                                   "dominant_term": max(terms, key=terms.get),
                                   "energy_j": sum(terms.values()), "area_um2": area}
                res["energy_b_over_a"] = res["B"]["energy_j"] / res["A"]["energy_j"]
                res["area_b_over_a"] = res["B"]["area_um2"] / res["A"]["area_um2"]
                entry["models"][name] = res
            rows.append(entry)
    return rows


# ---------------------------------- tables ----------------------------------- #
def _t(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(r) + " |" for r in rows), ""]


def _khz(fc: float) -> str:
    return f"{fc / 1e3:g} kHz"


def _tacc(op: dict[str, Any]) -> str:
    values = sorted(set(zip(op["t_acc_ms"], op["at_floor"], strict=True)))
    return ", ".join(FLOOR if f else f"{t:.3g} ms" for t, f in values)


def render(out: dict[str, Any], circuit: CircuitParams) -> str:
    """cost_table.md."""
    ref = out["reference"]
    lines = ["# Cost model: latency, energy, area", "",
             f"Energy is normalized to {LABEL[ref['model']]}, Scheme {ref['scheme']}, "
             f"fc {_khz(ref['fc_hz'])} (main result). Absolute energy and area depend on "
             "assumed parameters (README.md). T_acc at the range floor (0.2 ms) is an upper "
             "bound: 50/100 kHz latency and energy are upper bounds. Main energy charges every "
             "block for the whole pass (Σ T_acc); the lower bound charges each layer's own "
             "T_acc. Bipolar streams (unipolar: variant column).", ""]
    lines += ["## Required bits (b_req)", "",
              "Smallest b_out within 1 pp (0.01 AUC) of the same scheme's b_out 8 point "
              "(after fine-tune, mean over seeds); one b_out for all layers (as swept).", ""]
    rows = []
    for name, m in out["models"].items():
        for scheme, s in m["schemes"].items():
            pts = ", ".join(f"{b}: {v:.4f}" for b, v in s["b_out_points"])
            rows.append([m["label"], scheme, str(s["b_req"]) + ("" if s["b_req_swept"]
                                                               else " (not swept)"),
                         f"{s['reference_metric']:.4f}",
                         "none" if s["b_req_vs_float"] is None else str(s["b_req_vs_float"]),
                         f"{s['float_metric']:.4f}", m["metric"], pts])
    lines += _t(["Model", "Scheme", "b_req (vs b_out 8)", "b_out 8 metric", "b_req vs float",
                 "Float", "Metric", "b_out points"], rows)
    lines += ["## Latency", ""]
    rows = []
    for name, m in out["models"].items():
        for scheme, s in m["schemes"].items():
            for op in s["per_fc"]:
                if op["out_of_range"]:
                    rows.append([m["label"], scheme, _khz(op["fc_hz"]), str(s["b_req"]),
                                 "out of range", "–", "–", "–"])
                    continue
                ub = "≤ " if op["upper_bound"] else ""
                rows.append([m["label"], scheme, _khz(op["fc_hz"]), str(s["b_req"]), _tacc(op),
                             f"{ub}{op['cycles']:.0f}", f"{ub}{op['latency_ms']:.3g}",
                             f"{'≥ ' if ub else ''}{op['inferences_per_s']:.4g}"])
    lines += _t(["Model", "Scheme", "fc", "b_req", "T_acc per layer", "Cycles / inference "
                 "(fc × Σ T_acc × passes)", "Latency (ms)", "Inferences / s"], rows)
    lines += ["## Energy per inference", ""]
    rows = []
    for name, m in out["models"].items():
        for scheme, s in m["schemes"].items():
            for op in s["per_fc"]:
                if op["out_of_range"]:
                    rows.append([m["label"], scheme, _khz(op["fc_hz"])] + ["out of range"]
                                + ["–"] * 5)
                    continue
                ub = "≤ " if op["upper_bound"] else ""
                star = " (energy-optimal fc)" if op["fc_hz"] == s["energy_optimal_fc_hz"] else ""
                rows.append([m["label"], scheme, _khz(op["fc_hz"]) + star,
                             f"{ub}{op['energy_norm']:.3g}",
                             f"{ub}{op['energy_lower_bound_norm']:.3g}",
                             f"{ub}{op['energy_unipolar_norm']:.3g}", op["dominant_term"],
                             f"{ub}{op['cycles']:.0f}",
                             f"{op['energy_j'] * 1e9:.3g} nJ"])
    lines += _t(["Model", "Scheme", "fc", "Energy (norm., main)", "Lower bound (norm.)",
                 "Unipolar (norm.)", "Dominant term", "Cycles", "Absolute energy "
                 "(depends on assumed parameters)"], rows)
    lines += ["## Energy-optimal fc", "",
              "Per model × scheme, the fc in {10, 50, 100} kHz with the lowest main energy "
              "that meets b_req. Where several fc sit at the 0.2 ms floor the comparison is "
              "between upper bounds (a higher fc may reach b_req below 0.2 ms).", ""]
    rows, brk = [], []
    for name, m in out["models"].items():
        for scheme, s in m["schemes"].items():
            op = next(o for o in s["per_fc"] if o["fc_hz"] == s["energy_optimal_fc_hz"])
            ub = "≤ " if op["upper_bound"] else ""
            rows.append([m["label"], scheme, _khz(op["fc_hz"]), str(s["b_req"]), _tacc(op),
                         f"{ub}{op['latency_ms']:.3g}", f"{ub}{op['energy_norm']:.3g}",
                         op["dominant_term"]])
            total = op["energy_j"]
            brk.append([m["label"], scheme, _khz(op["fc_hz"])]
                       + [f"{100 * op['energy_terms_j'][k] / total:.1f} %" for k in ENERGY_TERMS])
    lines += _t(["Model", "Scheme", "Energy-optimal fc", "b_req", "T_acc", "Latency (ms)",
                 "Energy (norm.)", "Dominant term"], rows)
    lines += ["## Energy breakdown at the energy-optimal fc (main charging)", ""]
    lines += _t(["Model", "Scheme", "fc", *ENERGY_TERMS], brk)
    lines += ["## Scheme B / Scheme A", ""]
    rows = []
    for name, r in out["ratios_b_over_a"].items():
        area = {a["scheme"]: a["area_um2"] for a in out["area"]
                if a["model"] == name and a["tile_size"] == 128}
        per_fc = "; ".join(f"{_khz(float(fc))}: lat {v['latency']:.3g}, E {v['energy']:.3g}"
                           for fc, v in r["per_fc"].items())
        opt = r["at_energy_optimal_fc"]
        rows.append([LABEL[name], f"{opt['latency']:.3g}", f"{opt['energy']:.3g}",
                     f"{area['B'] / area['A']:.3g}", per_fc])
    lines += _t(["Model", "Latency B/A (each at its energy-optimal fc)", "Energy B/A (same)",
                 "Area B/A (tile 128)", "Per fc (same fc for both)"], rows)
    f = circuit.divider_fraction
    f_note = (f"{f.value:g}: published, {f.source}, {f.figure}" if f.provenance == "published"
              else f"{f.value:g}: assumed")
    lines += ["## Column current and current-divider ratio (report only, no pass/fail)", "",
              f"Largest combined column current (after M8/KCL) × V_read; K = I_col,max / "
              f"({f.value:g} × Iref) ({f_note}). Readout modulator input ceiling 0.5 µA "
              "(published, Morsali et al. 2026, Sec. 4). Iref 5 nA: published operating point; "
              "0.5 µA: assumed what-if at the ceiling. V_read is assumed. K > 1e4: "
              "divider-limited. Typical: trained weights at the operating point, bipolar duty; "
              "worst case: every input on at G_max.", ""]
    rows = []
    for name, m in out["models"].items():
        for scheme, s in m["schemes"].items():
            for case, c in s["column_current"]["cases"].items():
                ks = [f"{k['k']:.3g}{' (divider-limited)' if k['divider_limited'] else ''}"
                      for k in c["k"]]
                rows.append([m["label"], scheme, case.replace("_", " "),
                             f"{c['i_col_max_uA']:.4g}", f"{c['over_input_ceiling']:.3g}", *ks])
    irefs = [k["iref_label"] for k in next(iter(next(iter(out["models"].values()))["schemes"]
                                                .values()))["column_current"]["cases"]
             ["typical"]["k"]]
    lines += _t(["Model", "Scheme", "Case", "I_col,max (µA)", "I_col,max / 0.5 µA ceiling",
                 *(f"K at Iref {i}" for i in irefs)], rows)
    lines += ["## Area (relative; absolute values depend on assumed parameters)", ""]
    rows = []
    for a in out["area"]:
        rows.append([LABEL[a["model"]], a["scheme"], str(a["tile_size"]), str(a["tiles"]),
                     f"{a['relative_to_scheme_A_project_tile']:.3g}",
                     f"{a['relative_to_same_scheme_project_tile']:.3g}",
                     f"{a['area_um2'] / 1e6:.3g} mm²"])
    lines += _t(["Model", "Scheme", "Tile size", "Tiles", "Area / (Scheme A, tile 128)",
                 "Area / (same scheme, tile 128)", "Absolute (assumed)"], rows)
    lines += ["## Sensitivity (one assumed parameter at a time, at the energy-optimal fc)", "",
              "Energy relative to the same row at factor 1; B/A ratios of energy and of area "
              "(tile 128).", ""]
    rows = []
    for e in out["sensitivity"]:
        cells = []
        for name, r in e["models"].items():
            cells.append(f"{LABEL[name]}: A ×{r['A']['energy_rel']:.3g} ({r['A']['dominant_term']}), "
                         f"B ×{r['B']['energy_rel']:.3g} ({r['B']['dominant_term']}), "
                         f"E B/A {r['energy_b_over_a']:.3g}, area B/A {r['area_b_over_a']:.3g}")
        rows.append([e["parameter"], f"×{e['factor']:g}", ", ".join(e["terms"]), "<br>".join(cells)])
    lines += _t(["Parameter", "Factor", "Terms it changes", "Result (energy rel., dominant term, "
                 "B/A)"], rows)
    return "\n".join(lines)


def readme(out: dict[str, Any], circuit: CircuitParams) -> str:
    """README.md: method and every assumed parameter."""
    lines = ["# Cost model (reports/cost)", "",
             "Made by `python scripts/cost.py`. Tables: `cost_table.md`; all numbers: "
             "`cost.json`. Published 65 nm data only.", "",
             "## Read this first", "",
             "* **50 kHz and 100 kHz results are upper bounds.** The ENOB table starts at "
             "T_acc = 0.2 ms, and at 50/100 kHz the lowest point already meets most b_req. "
             "T_acc is then reported as \"≤ 0.2 ms (range floor)\"; latency, cycles and energy "
             "at those points are upper bounds. Nothing is extrapolated outside 0.2–2.5 ms; a "
             "b_req the range cannot reach is \"out of range\" (10 kHz cannot reach 8 bits).",
             "* Energy is reported **normalized** to KWS-FC, Scheme A, fc 50 kHz (itself at the "
             "0.2 ms floor, b_req 6). Absolute energy and area depend on the assumed parameters "
             "below.",
             "* The energy-optimal fc is picked among these values; where several fc sit at the "
             "floor it compares upper bounds.",
             "* Main energy charges every block (readouts, encoders, ReLUs, reference mirrors, "
             "cells, row drivers) for the **whole pass** (Σ T_acc): without inter-layer "
             "registers a layer keeps streaming while the later layers accumulate. The "
             "per-layer T_acc version is the lower bound. KWS-TC = 20 windows × one pass.",
             "* b_req = smallest b_out within 1 pp (0.01 AUC) of the same scheme's b_out 8 "
             "point. AE-256S has no b_out sweep: b_req = 8 (not swept).",
             "* No ADC baseline in this version (configs/adc_baseline.yaml is TODO).", "",
             "## ENOB data", "",
             f"`{circuit.enob_path.relative_to(REPO_ROOT)}`: "
             f"{circuit.enob_provenance['source']}, {circuit.enob_provenance['figure']}; "
             "source = digitized_approx. The file is tracked in git on purpose: it is small "
             "and derived from a published figure. Fit per fc: isotonic (non-decreasing) "
             "regression, then linear interpolation; T_acc = shortest with ENOB ≥ b_req.", "",
             "## Assumed parameters", "",
             "Each is swept ×0.1 / ×1 / ×10 one at a time (`cost_table.md`, Sensitivity).", ""]
    rows = []
    for p in circuit.params.values():
        if not p.assumed:
            continue
        scaling = (f"∝ fc, given at {p.at_fc_hz / 1e3:.3g} kHz" if p.scaling == "linear_fc"
                   else "fixed")
        if p.provenance == "assumed":
            rows.append([p.name, f"{p.value:g} {p.unit}", scaling, p.note or ""])
        else:
            rows.append([f"{p.name}: fc scaling only", f"{p.value:g} {p.unit} (published)",
                         scaling + " — the scaling to 10/50/100 kHz is assumed",
                         f"value: {p.source}, {p.figure}"])
    cp = circuit.conductance_provenance
    g_label = f"{circuit.g_min_uS:g} / {circuit.g_max_uS:g} µS"
    if cp["provenance"] == "assumed":
        rows.append(["conductance (G_min / G_max)", g_label,
                     "from configs/hardware.yaml device.g_hrs_uS / g_lrs_uS", cp.get("note", "")])
    rows.append(["stream encoding", "bipolar (main), unipolar (variant)", "row duty model",
                 "configs/hardware.yaml circuit.stream_encoding stays TODO"])
    for p in circuit.divider_iref:
        if p.provenance == "assumed":
            rows.append([f"divider check Iref", f"{p.value:g} {p.unit}", "–", p.note or ""])
    f = circuit.divider_fraction
    if f.provenance == "assumed":
        rows.append(["divider check input fraction", f"{f.value:g}", "–", f.note or ""])
    lines += _t(["Parameter", "Value", "Scaling", "Note"], rows)
    lines += ["## Published parameters", ""]
    rows = [[p.name, f"{p.value:g} {p.unit}", f"{p.source}, {p.figure}", p.conditions or ""]
            for p in circuit.params.values() if p.provenance == "published"]
    if cp["provenance"] == "published":
        rows.append(["conductance (G_min / G_max)", g_label, f"{cp['source']}, {cp['figure']}",
                     cp.get("note", "")])
    if f.provenance == "published":
        rows.append(["divider check input fraction", f"{f.value:g}", f"{f.source}, {f.figure}",
                     f.note or ""])
    lines += _t(["Parameter", "Value", "Source", "Conditions"], rows)
    lines += ["Calibration batch for the stream duty: every k-th validation vector, "
              f"{CALIBRATION_VECTORS} vectors, through each point's fine-tuned hardware model "
              "(mean over seeds).", ""]
    return "\n".join(lines)


# ---------------------------------- figures ---------------------------------- #
def _style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=7.5)


def _save(fig: plt.Figure, out: Path, name: str) -> list[Path]:
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def fig_latency(out: dict[str, Any], dest: Path) -> list[Path]:
    fig, axes = plt.subplots(1, len(out["models"]), figsize=(9.5, 3.3))
    for ax, (name, m) in zip(axes, out["models"].items(), strict=True):
        for scheme, s in m["schemes"].items():
            ops = [o for o in s["per_fc"] if not o["out_of_range"]]
            shift = 0.96 if scheme == "A" else 1.04            # side by side where equal
            x = [o["fc_hz"] / 1e3 * shift for o in ops]
            y = [o["latency_ms"] for o in ops]
            color = SCHEME_COLOR[scheme]
            ax.plot(x, y, color=color, linewidth=1.8, label=f"Scheme {scheme} (b_req {s['b_req']})")
            for o, xi, yi in zip(ops, x, y, strict=True):
                ax.plot(xi, yi, marker="o" if scheme == "A" else "s", markersize=6,
                        color=color, markerfacecolor="white" if o["upper_bound"] else color)
        oor = [f"{o['fc_hz'] / 1e3:g} kHz {sc}" for sc, s in m["schemes"].items()
               for o in s["per_fc"] if o["out_of_range"]]
        title = f"{m['label']} ({m['passes_per_inference']} pass"
        title += "es)" if m["passes_per_inference"] > 1 else ")"
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        if oor:
            ax.text(0.02, 0.03, "out of range: " + ", ".join(oor), transform=ax.transAxes,
                    fontsize=6.5, color=MUTED)
        ax.set_xscale("log")
        ax.set_xticks([10, 50, 100], ["10", "50", "100"])
        ax.set_xlabel("fc (kHz)", fontsize=8, color=MUTED)
        _style(ax)
        ax.legend(fontsize=7, frameon=False, loc="center right")
    axes[0].set_ylabel("Latency per inference (ms)", fontsize=8, color=MUTED)
    fig.suptitle("Latency vs modulator frequency (T_acc = shortest with ENOB ≥ b_req)",
                 fontsize=10.5, color=TEXT, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Open markers: T_acc at the 0.2 ms range floor (upper bound). "
             "A and B are drawn slightly left / right of each fc.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    return _save(fig, dest, "latency_vs_fc")


def fig_breakdown(out: dict[str, Any], dest: Path) -> list[Path]:
    fig, axes = plt.subplots(1, len(out["models"]), figsize=(10.5, 3.8))
    for ax, (name, m) in zip(axes, out["models"].items(), strict=True):
        ticks, labels = [], []
        for i, fc in enumerate(sorted({o["fc_hz"] for s in m["schemes"].values()
                                       for o in s["per_fc"]})):
            for k, (scheme, s) in enumerate(m["schemes"].items()):
                x = i * 2.6 + k * 1.05
                op = next(o for o in s["per_fc"] if o["fc_hz"] == fc)
                ticks.append(x)
                labels.append(f"{scheme}\n{fc / 1e3:g}k")
                if op["out_of_range"]:
                    ax.text(x, 0.5, "out of\nrange", ha="center", va="center", fontsize=6,
                            color=MUTED, transform=ax.get_xaxis_transform())
                    continue
                bottom = 0.0
                for term in ENERGY_TERMS:
                    v = op["energy_terms_j"][term] / out["reference"]["energy_j"]
                    ax.bar(x, v, bottom=bottom, width=0.9, color=TERM_COLOR[term],
                           edgecolor="white", linewidth=0.5,
                           label=term if (i, k) == (0, 0) or name == "ae_256s" else None)
                    bottom += v
                if op["fc_hz"] == s["energy_optimal_fc_hz"]:
                    ax.text(x, bottom, "★", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(ticks, labels, fontsize=7)
        ax.set_title(m["label"], fontsize=9, color=TEXT, loc="left")
        _style(ax)
        ax.grid(False, axis="x")
    handles = [plt.Rectangle((0, 0), 1, 1, color=TERM_COLOR[t]) for t in ENERGY_TERMS]
    fig.legend(handles, ENERGY_TERMS, fontsize=7.5, frameon=False, ncol=len(ENERGY_TERMS),
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    axes[0].set_ylabel("Energy / inference (normalized)", fontsize=8, color=MUTED)
    fig.suptitle("Energy breakdown, Scheme A vs B per fc (normalized to KWS-FC A at 50 kHz; "
                 "★ energy-optimal fc)", fontsize=10.5, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return _save(fig, dest, "energy_breakdown")


def _frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated points (lower energy, higher metric), sorted by energy."""
    front, best = [], -math.inf
    for e, m in sorted(points, key=lambda p: (p[0], -p[1])):
        if m > best:
            front.append((e, m))
            best = m
    return front


def fig_pareto(out: dict[str, Any], dest: Path) -> list[Path]:
    fcs = sorted({float(k) for p in out["pareto"] for k in p["per_fc"]})
    columns = [*(str(int(fc)) for fc in fcs), "optimal"]
    names = list(out["models"])
    fig, axes = plt.subplots(len(names), len(columns), figsize=(11.5, 2.6 * len(names)),
                             squeeze=False)
    for r, name in enumerate(names):
        for c, col in enumerate(columns):
            ax = axes[r, c]
            for scheme in SCHEMES:
                pts = []
                for p in out["pareto"]:
                    if p["model"] != name or p["scheme"] != scheme:
                        continue
                    key = str(int(p["energy_optimal_fc_hz"])) if col == "optimal" else col
                    op = p["per_fc"][key]
                    if not op["out_of_range"]:
                        pts.append((op["energy_norm"], p["metric"]))
                if not pts:
                    if scheme == "B" and not ax.collections:
                        ax.text(0.5, 0.5, "b_req out of range\nat this fc", ha="center",
                                va="center", fontsize=7.5, color=MUTED, transform=ax.transAxes)
                        ax.set_yticks([])
                        ax.set_xticks([])
                    continue
                color = SCHEME_COLOR[scheme]
                ax.scatter(*zip(*pts, strict=True), s=14, color=color, alpha=0.55,
                           marker="o" if scheme == "A" else "s", linewidths=0,
                           label=f"Scheme {scheme}")
                ax.plot(*zip(*_frontier(pts), strict=True), color=color, linewidth=1.4)
            float_metric = next(p["float_metric"] for p in out["pareto"] if p["model"] == name)
            if ax.collections:
                ax.axhline(float_metric, color=MUTED, linestyle="--", linewidth=0.8)
            _style(ax)
            if r == 0:
                ax.set_title("energy-optimal fc" if col == "optimal"
                             else f"fc {float(col) / 1e3:g} kHz", fontsize=9, color=TEXT)
            if c == 0:
                ax.set_ylabel(f"{out['models'][name]['label']}\n{out['models'][name]['metric']}",
                              fontsize=8, color=MUTED)
            if r == len(names) - 1:
                ax.set_xlabel("Energy / inference (normalized)", fontsize=8, color=MUTED)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Accuracy vs normalized energy over all sweep points (after fine-tune, mean "
                 "over seeds); lines: Pareto front; dashed: float", fontsize=10.5, color=TEXT,
                 x=0.01, ha="left")
    fig.text(0.01, 0.005, "Energy depends only on b_out (T_acc) and on each point's trained "
             "conductances; σ / b_w / b_in points at b_out 8 share a T_acc. 50/100 kHz: upper "
             "bounds (0.2 ms floor).", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    return _save(fig, dest, "pareto")


# ----------------------------------- main ------------------------------------ #
def main() -> Path:
    """Run the cost model; return the output directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "cost")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    args = parser.parse_args()
    hw = load_hardware()
    models = load_models(hw)
    circuit = load_circuit(CIRCUIT_PATH, hw)
    fits = fit_enob(load_enob_table(circuit.enob_path), circuit.t_acc_range_ms)
    config = {"task": "cost", "circuit_file": str(CIRCUIT_PATH.relative_to(REPO_ROOT)),
              "circuit": yaml.safe_load(CIRCUIT_PATH.read_text()),
              "enob_table": str(circuit.enob_path.relative_to(REPO_ROOT)),
              "summaries": SUMMARIES, "tolerance": TOLERANCE,
              "calibration_vectors": CALIBRATION_VECTORS, "device": args.device,
              "conductance_uS": [circuit.g_min_uS, circuit.g_max_uS]}
    run_dir = create_run_dir("cost", config, seed=0, runs_root=args.runs_root)
    log = get_logger(run_dir).info
    torch.set_grad_enabled(False)
    out = evaluate(hw, models, circuit, fits, torch.device(args.device), log)
    out = finish(out, hw, models, circuit, fits)
    out["enob_fit"] = {str(int(fc)): {"t_ms": list(f.t_ms), "enob": list(f.enob_points)}
                       for fc, f in fits.items()}
    out["assumed_parameters"] = circuit.assumed
    out["run_dir"] = run_dir.name
    write_metrics(run_dir, out)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cost.json").write_text(json.dumps(out, indent=2) + "\n")
    (args.out / "cost_table.md").write_text(render(out, circuit) + "\n")
    (args.out / "README.md").write_text(readme(out, circuit) + "\n")
    for paths in (fig_latency(out, args.out), fig_breakdown(out, args.out),
                  fig_pareto(out, args.out)):
        for p in paths:
            log(f"figure: {p}")
    log(f"written: {args.out} (run {run_dir.name})")
    print(f"run: {run_dir}\nout: {args.out}")
    return args.out


if __name__ == "__main__":
    main()
