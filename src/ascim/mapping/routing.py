"""Routing report for a chain of fully connected layers (L2 mapper).

For every layer the report lists its tiles, how input streams fan out to
column-split tiles, how row-split partial sums are combined (M8 / KCL), the
activation and bias handling, and the links between layers. Tiles are indexed
globally in layer order (no tile reuse inside a model).

All tile geometry comes from :mod:`ascim.mapping.partition` and
:mod:`ascim.mapping.tiles`, the same code that produces the tile counts.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ascim.mapping.onnx_import import ImportedModel
from ascim.mapping.partition import Block, partition
from ascim.mapping.tiles import bias_location, bias_split_rule, fit_report, map_model
from ascim.utils.config import ROLE_REFERENCE_ONLY, HardwareConfig, ModelSpec, WorkloadSpec

COMBINER = "M8/KCL"
DIRECT = "direct"


@dataclass(frozen=True)
class TileRoute:
    """One tile: position in its layer, the streams it handles and its active size."""

    index: int
    layer: str
    row_block: int
    col_block: int
    inputs: Block
    outputs: Block
    rows_used: int
    cols_used: int
    ref_cols: int
    active_cols: int


@dataclass(frozen=True)
class FanOut:
    """Column split: one block of input streams drives ``degree`` tiles."""

    layer: str
    row_block: int
    inputs: Block
    tiles: tuple[int, ...]
    degree: int


@dataclass(frozen=True)
class Combiner:
    """Row split: partial sums of ``tiles`` are combined into one block of outputs.

    ``kind`` is ``"M8/KCL"`` when there are several partial sums and
    ``"direct"`` when the block has a single tile.
    """

    layer: str
    col_block: int
    outputs: Block
    tiles: tuple[int, ...]
    partial_sums: int
    kind: str


@dataclass(frozen=True)
class LayerRoute:
    """Routing of one layer."""

    name: str
    onnx_nodes: tuple[str, ...]
    n_in: int
    n_out: int
    r: int
    c: int
    tiles: tuple[TileRoute, ...]
    fan_outs: tuple[FanOut, ...]
    combiners: tuple[Combiner, ...]
    input_drive: str
    reference: str | None
    activation: str
    bias: str
    source: str
    sink: str
    active_rows: int
    active_cols: int
    utilization: float


@dataclass(frozen=True)
class ModelSummary:
    """Per-model summary row. ``active_cols`` includes the reference columns.

    ``utilization`` = weight cells / (tiles × tile_rows × tile_cols), reference
    and spare cells excluded. ``physical_utilization`` = weight cells /
    (tiles × physical_rows × physical_cols). ``bias`` states where bias is
    applied (active rows contain no bias rows).
    """

    model: str
    scheme: str
    tiles: int
    active_rows: int
    active_cols: int
    ref_cols: int
    utilization: float
    physical_utilization: float
    tile_rows: int
    tile_cols: int
    physical_rows: int
    physical_cols: int
    bias: str
    bias_rule: str
    fits: dict[int, bool]
    role: str
    role_reason: str | None


@dataclass(frozen=True)
class RoutingReport:
    """Routing of one model under one scheme."""

    summary: ModelSummary
    layers: tuple[LayerRoute, ...]
    host_notes: tuple[str, ...]
    passes_per_inference: int
    opset: int | None

    def to_dict(self) -> dict[str, Any]:
        """Plain-data form for ``routing.json``."""
        return dataclasses.asdict(self)


def _span(block: Block) -> str:
    """Inclusive index range of a half-open block, e.g. ``0–127``."""
    return f"{block[0]}–{block[1] - 1}"


def routing_report(
    model: ModelSpec,
    scheme: str,
    hw: HardwareConfig,
    *,
    imported: ImportedModel | None = None,
    workload: WorkloadSpec | None = None,
) -> RoutingReport:
    """Build the routing report of ``model`` under ``scheme``.

    Args:
        model: a chain of dense layers (from models.yaml or ``to_model_spec``).
        scheme: ``"A"`` or ``"B"``.
        hw: hardware configuration.
        imported: the ONNX import result, if any; adds the original node
            names, the bias flags and the opset.
        workload: the model's entry in ``configs/workloads.yaml``: its
            host-side steps (e.g. the 20-window average of KWS-TC) and the
            chip passes per inference are stated in the report. Without
            one: no host steps, one pass.

    Raises:
        ValueError: if a layer is not dense (DS-CNN is tile counts only).
    """
    mapping = map_model(model, scheme, hw)
    sch = hw.scheme(scheme)
    if imported is not None and len(imported.layers) != len(model.layers):
        raise ValueError("imported model and model spec have different layer counts")

    layers: list[LayerRoute] = []
    next_index = 0
    for i, (spec, mapped) in enumerate(zip(model.layers, mapping.layers, strict=True)):
        if spec.type != "dense" or spec.n_in is None or spec.n_out is None:
            raise ValueError(
                f"{model.name}.{spec.name}: the routing report supports dense layers "
                f"only (type {spec.type!r}); DS-CNN is mapped for tile counts only"
            )
        p = partition(spec.n_in, spec.n_out, scheme, hw)
        index = {(t.row_block, t.col_block): next_index + k
                 for k, t in enumerate(mapped.tile_usage)}
        next_index += mapped.tiles
        tiles = tuple(
            TileRoute(
                index=index[(t.row_block, t.col_block)], layer=spec.name,
                row_block=t.row_block, col_block=t.col_block,
                inputs=p.input_blocks[t.row_block], outputs=p.col_blocks[t.col_block],
                rows_used=t.rows_used, cols_used=t.cols_used,
                ref_cols=t.ref_cols, active_cols=t.active_cols,
            )
            for t in mapped.tile_usage
        )
        fan_outs = tuple(
            FanOut(spec.name, a, p.input_blocks[a],
                   tuple(index[(a, b)] for b in range(p.c)), p.c)
            for a in range(p.r)
        ) if p.c > 1 else ()
        combiners = tuple(
            Combiner(spec.name, b, p.col_blocks[b],
                     tuple(index[(a, b)] for a in range(p.r)), p.r,
                     COMBINER if p.r > 1 else DIRECT)
            for b in range(p.c)
        )
        if sch.rows_per_input == 2:
            drive = ("each input stream drives 2 rows: W+ (true stream) and W- "
                     f"(inverted stream), layout {sch.layout}; subtraction by KCL on the column")
        else:
            drive = "each input stream drives 1 row"
        reference = (
            f"1 reference column per tile (c = {sch.offset_c}); its output is "
            "subtracted from every column of the same tile"
        ) if sch.reference_column else None
        has_bias = imported.layers[i].has_bias if imported is not None else True
        last = i == len(model.layers) - 1
        layers.append(LayerRoute(
            name=spec.name,
            onnx_nodes=imported.layers[i].onnx_nodes if imported is not None else (),
            n_in=spec.n_in, n_out=spec.n_out, r=p.r, c=p.c,
            tiles=tiles, fan_outs=fan_outs, combiners=combiners,
            input_drive=drive, reference=reference,
            activation="relu → M7 (stream ReLU)" if spec.act == "relu" else "none → host",
            bias=(f"{bias_location(hw)}, no crossbar row, {bias_split_rule(hw)}"
                  if has_bias else "none"),
            source="host" if i == 0 else model.layers[i - 1].name,
            sink="host" if last else model.layers[i + 1].name,
            active_rows=sum(t.rows_used for t in tiles),
            active_cols=sum(t.active_cols for t in tiles),
            utilization=mapped.utilization,
        ))

    fit = fit_report(mapping, hw)
    cells = sum(t.cells_used for m in mapping.layers for t in m.tile_usage)
    summary = ModelSummary(
        model=model.name, scheme=mapping.scheme, tiles=mapping.tiles,
        active_rows=sum(layer.active_rows for layer in layers),
        active_cols=sum(layer.active_cols for layer in layers),
        ref_cols=sum(t.ref_cols for layer in layers for t in layer.tiles),
        utilization=cells / (mapping.tiles * hw.tile.rows * hw.tile.cols),
        physical_utilization=cells / (
            mapping.tiles * mapping.physical_rows * mapping.physical_cols),
        tile_rows=hw.tile.rows, tile_cols=hw.tile.cols,
        physical_rows=mapping.physical_rows, physical_cols=mapping.physical_cols,
        bias=fit.bias, bias_rule=bias_split_rule(hw),
        fits={e.budget: e.fits for e in fit.entries},
        role=model.role, role_reason=model.role_reason,
    )
    return RoutingReport(
        summary=summary, layers=tuple(layers),
        host_notes=() if workload is None else workload.host_notes(),
        passes_per_inference=1 if workload is None else workload.passes_per_inference,
        opset=imported.opset if imported is not None else None,
    )


def render_markdown(reports: Sequence[RoutingReport]) -> str:
    """Render reports (usually one per scheme) as ``routing.md``.

    The per-model summary table comes first, then the per-layer detail.
    """
    if not reports:
        raise ValueError("no reports to render")
    budgets = list(reports[0].summary.fits)
    lines = [f"# Routing report: {reports[0].summary.model}", "", "## Summary", ""]
    header = ["Scheme", "Tiles", "Active rows", "Active cols (incl. ref)", "Ref cols",
              "Utilization", "Physical utilization", *[f"Fits {b}" for b in budgets],
              "Physical tile", "Role"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for report in reports:
        s = report.summary
        role = (f"reference only ({s.role_reason})" if s.role == ROLE_REFERENCE_ONLY
                else s.role)
        row = [s.scheme, str(s.tiles), str(s.active_rows), str(s.active_cols),
               str(s.ref_cols), f"{100 * s.utilization:.1f} %",
               f"{100 * s.physical_utilization:.1f} %",
               *["yes" if s.fits[b] else "no" for b in budgets],
               f"{s.physical_rows}×{s.physical_cols}", role]
        lines.append("| " + " | ".join(row) + " |")
    first = reports[0]
    s0 = first.summary
    lines += [
        "",
        f"- Utilization = weight cells / (tiles × {s0.tile_rows} × {s0.tile_cols}); "
        "reference and spare cells are excluded.",
        "- Physical utilization = weight cells / (tiles × physical rows × physical cols).",
        f"- Bias: {s0.bias}, {s0.bias_rule}. Active rows contain no bias rows.",
        "",
    ]
    if first.opset is not None:
        lines += [f"ONNX opset: {first.opset}", ""]
    for note in first.host_notes:
        lines += [f"host: {note}", ""]
    lines += [f"Passes per inference: {first.passes_per_inference}", ""]

    for report in reports:
        lines += [f"## Scheme {report.summary.scheme}: per-layer detail", ""]
        for layer in report.layers:
            lines += [
                f"### {layer.name}: {layer.n_in} × {layer.n_out}, "
                f"{len(layer.tiles)} tile(s) ({layer.r}×{layer.c})",
                "",
            ]
            if layer.onnx_nodes:
                lines.append(f"- ONNX nodes: {', '.join(layer.onnx_nodes)}")
            lines += [
                f"- From: {layer.source} → to: {layer.sink}",
                f"- Input drive: {layer.input_drive}",
            ]
            if layer.reference:
                lines.append(f"- Reference: {layer.reference}")
            lines += [
                f"- Activation: {layer.activation}",
                f"- Bias: {layer.bias}",
                f"- Active rows {layer.active_rows}, active cols {layer.active_cols}, "
                f"utilization {100 * layer.utilization:.1f} %",
            ]
            if layer.fan_outs:
                for f in layer.fan_outs:
                    lines.append(
                        f"- Column split, fan-out ×{f.degree}: inputs {_span(f.inputs)} "
                        f"→ tiles {list(f.tiles)}"
                    )
            else:
                lines.append("- Column split: none (no fan-out)")
            for comb in layer.combiners:
                if comb.kind == DIRECT:
                    lines.append(
                        f"- Row split: none; tile {comb.tiles[0]} → outputs "
                        f"{_span(comb.outputs)} (direct)"
                    )
                else:
                    lines.append(
                        f"- Row split: {comb.partial_sums} partial sums of tiles "
                        f"{list(comb.tiles)} combined by {comb.kind} → outputs "
                        f"{_span(comb.outputs)}"
                    )
            lines += [
                "",
                "| Tile | Row block | Col block | Inputs | Outputs | Rows used | "
                "Cols used | Ref cols | Active cols |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for t in layer.tiles:
                lines.append(
                    f"| {t.index} | {t.row_block} | {t.col_block} | {_span(t.inputs)} | "
                    f"{_span(t.outputs)} | {t.rows_used} | {t.cols_used} | {t.ref_cols} | "
                    f"{t.active_cols} |"
                )
            lines.append("")
    return "\n".join(lines)
