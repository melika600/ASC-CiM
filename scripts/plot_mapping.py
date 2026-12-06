"""Mapping figures for the deck and the report, from ``routing.json`` of ``scripts/map.py``.

Usage:
    python scripts/plot_mapping.py --routing runs/<map run>/routing.json [more routing.json ...] \
        [--summary-routing runs/<map run>/routing.json ...] [--layer NAME] [--out reports/figures]
    python scripts/plot_mapping.py --routing runs/<map run>/routing.json --plain-labels

For every ``--routing`` file (PNG at 300 dpi and PDF):

* ``map_<model>_tiles``: one panel per scheme, one block per layer (label on
  the left). A layer's tiles are squares laid out horizontally in tile-index
  order, wrapping after 4 (``TILES_PER_LINE``); each multi-tile layer shows the
  (row block, column block) of every tile. The shade is the tile's fill (weight
  cells used / logical cells), one colour bar under the panels. Spare rows and
  columns are a hatched strip, Scheme B's reference column a coloured strip. The
  footer gives the totals and the fit to the tile budgets.
* ``map_<model>_routing``: the dataflow of one layer that needs splitting
  (``--layer``, default: see :func:`pick_layer`), built from the layer's
  ``tiles``, ``fan_outs`` and ``combiners`` entries.

``map_summary``: tiles per model and scheme for all ``--routing`` and
``--summary-routing`` files, with the tile budgets as dashed lines.

``--plain-labels``: only the routing figures are written, as
``map_<model>_routing_plain``, with the module IDs (M1/M5/M7/M8) dropped from the
box labels ("input encoders", "KCL combiner", "readouts", "Stream ReLU"). The
tiles and summary figures and ``map_figures.json`` are not touched (the plotted
data are the same as in the default run).

Nothing is mapped here: every number comes from ``routing.json``. The plotted
data are also written to ``map_figures.json`` (:func:`tiles_data`,
:func:`routing_data`, :func:`summary_data`).

Footer counts (derived from ``routing.json``, no mapper logic):
encoders = N_in of the first layer; readouts = sum of the output columns over
all layers (one per neuron); rows driven = sum of ``rows_used`` over all tiles
(Scheme A: 2 rows per input in every tile of its row block); reference
columns = sum of ``ref_cols`` over all tiles (Scheme B: one per tile).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from ascim.utils.provenance import REPO_ROOT, portable  # noqa: E402

SCHEME_TITLE = {
    "A": "Scheme A: differential pair, interleaved rows\n(W- row driven by the inverted stream)",
    "B": "Scheme B: shared reference column",
}
SCHEME_COLOR = {"A": "#257de0", "B": "#f47230"}           # as scripts/kws_figures.py
FILL_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
REFERENCE_COLOR = "#f47230"
TEXT, MUTED, GRID, SPARE = "#1f1f1f", "#6b6b6b", "#e7e7e7", "#b9b9b9"
REF_STRIP = 0.05          # drawn width of the reference column, in tile widths (exaggerated: 1/128)
GAP = 0.22                # space between tiles, in tile widths
TILES_PER_LINE = 4        # tiles of a layer per line in the tile map, then wrap
LABEL_WIDTH = 3.4         # space left of a layer's tiles for its label, in tile widths
LAYER_GAP = 0.3           # extra space between layers, in tile widths
BOX_FONT = 7.0            # font size in the routing boxes
BAND_PAIRS = 8            # W+/W- row pairs drawn per tile in Scheme A (schematic)
MODEL_LABEL = {"kws_fc": "KWS-FC", "kws_tc": "KWS-TC", "ae_640": "AE-640", "ae_512": "AE-512",
               "ae_256": "AE-256", "ae_256s": "AE-256S"}


def slug(model: str) -> str:
    """File-name form of a model name: ``kws_fc`` -> ``kwsfc``."""
    return model.replace("_", "")


def label(model: str) -> str:
    """Display name of a model."""
    return MODEL_LABEL.get(model, model.upper().replace("_", "-"))


def load_routing(path: Path | str) -> dict[str, Any]:
    """Read a ``routing.json``; ``{scheme: report}`` in the file's order."""
    raw = json.loads(Path(path).read_text())
    return {report["summary"]["scheme"]: report for report in raw["reports"]}


# ------------------------------- plotted data ------------------------------- #
def tiles_data(report: dict[str, Any]) -> dict[str, Any]:
    """What the tiles figure draws for one scheme, from one routing report.

    ``layers``: name, size, split, label and per tile the block position, the
    used rows / columns, the fill (used cells / logical cells) and the
    reference columns. ``totals``: tiles, encoders, readouts, rows driven,
    reference columns (see the module docstring) and the fit per budget.
    """
    summary = report["summary"]
    rows, cols = summary["tile_rows"], summary["tile_cols"]
    layers = []
    for layer in report["layers"]:
        tiles = [{"index": t["index"], "row_block": t["row_block"], "col_block": t["col_block"],
                  "rows_used": t["rows_used"], "cols_used": t["cols_used"],
                  "ref_cols": t["ref_cols"],
                  "fill": t["rows_used"] * t["cols_used"] / (rows * cols)}
                 for t in layer["tiles"]]
        layers.append({
            "name": layer["name"], "n_in": layer["n_in"], "n_out": layer["n_out"],
            "r": layer["r"], "c": layer["c"], "n_tiles": len(tiles), "tiles": tiles,
            "label": f"{layer['name']}  {layer['n_in']}×{layer['n_out']} → "
                     f"{layer['r']}×{layer['c']} tile{'s' if len(tiles) != 1 else ''}",
        })
    ref_per_tile = max((t["ref_cols"] for layer in layers for t in layer["tiles"]), default=0)
    return {
        "model": summary["model"], "scheme": summary["scheme"],
        "tile_rows": rows, "tile_cols": cols,
        "spare_rows": summary["physical_rows"] - rows,
        "spare_cols": summary["physical_cols"] - cols - ref_per_tile,
        "layers": layers,
        "totals": {
            "tiles": sum(layer["n_tiles"] for layer in layers),
            "encoders": report["layers"][0]["n_in"],
            "readouts": sum(layer["n_out"] for layer in report["layers"]),
            "rows_driven": sum(t["rows_used"] for layer in layers for t in layer["tiles"]),
            "reference_columns": sum(t["ref_cols"] for layer in layers for t in layer["tiles"]),
            "fits": {str(budget): bool(fits) for budget, fits in summary["fits"].items()},
        },
    }


def pick_layer(report: dict[str, Any]) -> str:
    """The layer shown in the routing figure when none is named.

    The first layer that has both a column split (fan-out) and a row split
    (more than one partial sum per combiner); otherwise the first layer with
    a row split; otherwise the first layer with more than one tile; otherwise
    the first layer.
    """
    layers = report["layers"]
    for test in (lambda l: l["r"] > 1 and l["c"] > 1, lambda l: l["r"] > 1,
                 lambda l: len(l["tiles"]) > 1):
        for layer in layers:
            if test(layer):
                return layer["name"]
    return layers[0]["name"]


def routing_data(report: dict[str, Any], layer_name: str) -> dict[str, Any]:
    """Nodes and edges of one layer's dataflow, from its routing entries.

    Sources: one per row block (its input range), from ``fan_outs`` when the
    layer has a column split (each source feeds ``degree`` tiles) and from the
    tiles' ``inputs`` otherwise. Tiles: the layer's ``tiles``. Combiners: the
    layer's ``combiners`` (one per column block, ``partial_sums`` inputs),
    each followed by its readouts (one per output column). Then the
    activation and the sink layer.
    """
    layer = next(l for l in report["layers"] if l["name"] == layer_name)
    tiles = {t["index"]: t for t in layer["tiles"]}
    sources = []
    if layer["fan_outs"]:
        for f in layer["fan_outs"]:
            sources.append({"row_block": f["row_block"], "inputs": f["inputs"],
                            "tiles": list(f["tiles"]), "degree": f["degree"]})
    else:
        for t in layer["tiles"]:
            sources.append({"row_block": t["row_block"], "inputs": t["inputs"],
                            "tiles": [t["index"]], "degree": 1})
    sources.sort(key=lambda s: s["row_block"])
    combiners = [{"col_block": c["col_block"], "outputs": c["outputs"], "tiles": list(c["tiles"]),
                  "partial_sums": c["partial_sums"], "kind": c["kind"],
                  "readouts": c["outputs"][1] - c["outputs"][0]}
                 for c in sorted(layer["combiners"], key=lambda c: c["col_block"])]
    edges = ([["source", s["row_block"], "tile", i] for s in sources for i in s["tiles"]]
             + [["tile", i, "combiner", c["col_block"]] for c in combiners for i in c["tiles"]])
    return {
        "model": report["summary"]["model"], "scheme": report["summary"]["scheme"],
        "layer": layer["name"], "n_in": layer["n_in"], "n_out": layer["n_out"],
        "r": layer["r"], "c": layer["c"],
        "from": layer["source"], "to": layer["sink"], "activation": layer["activation"],
        "input_drive": layer["input_drive"], "reference": layer["reference"],
        "sources": sources, "tiles": [tiles[i] for i in sorted(tiles)], "combiners": combiners,
        "edges": edges,
        "totals": {"tiles": len(tiles), "inputs": sum(s["inputs"][1] - s["inputs"][0]
                                                      for s in sources),
                   "readouts": sum(c["readouts"] for c in combiners),
                   "fan_out_edges": sum(len(s["tiles"]) for s in sources),
                   "partial_sums": sum(c["partial_sums"] for c in combiners)},
    }


def summary_data(routings: list[dict[str, Any]]) -> dict[str, Any]:
    """Tiles per model and scheme, and the budgets, for the summary chart."""
    models, budgets = [], set()
    for routing in routings:
        any_report = next(iter(routing.values()))
        models.append({"model": any_report["summary"]["model"],
                       "tile_size": any_report["summary"]["tile_rows"],
                       "tiles": {s: r["summary"]["tiles"] for s, r in routing.items()}})
        budgets |= {int(b) for r in routing.values() for b in r["summary"]["fits"]}
    return {"models": models, "budgets": sorted(budgets)}


# --------------------------------- drawing ---------------------------------- #
def _fill_map() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("fill", FILL_RAMP)


def _save(fig: plt.Figure, out: Path, name: str) -> list[Path]:
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def _draw_tile(ax: plt.Axes, x: float, y: float, tile: dict[str, Any], data: dict[str, Any],
               cmap: LinearSegmentedColormap, bands: bool, position: bool) -> None:
    """One tile with its top-left corner at (x, y); the logical array is a unit square."""
    spare_w = data["spare_cols"] / data["tile_cols"]
    spare_h = data["spare_rows"] / data["tile_rows"]
    ref_w = REF_STRIP if tile["ref_cols"] else 0.0
    used_w = tile["cols_used"] / data["tile_cols"]
    used_h = tile["rows_used"] / data["tile_rows"]
    color = cmap(tile["fill"])
    ax.add_patch(Rectangle((x, y - 1), 1, 1, facecolor="#ffffff", edgecolor="none"))
    ax.add_patch(Rectangle((x, y - used_h), used_w, used_h, facecolor=color, edgecolor="none"))
    if bands:                                   # W+ / W- row pairs, schematic
        n = max(2, round(2 * BAND_PAIRS * used_h))
        for i in range(1, n, 2):
            ax.add_patch(Rectangle((x, y - used_h * (i + 1) / n), used_w, used_h / n,
                                   facecolor="#000000", alpha=0.13, edgecolor="none"))
    if ref_w:
        ax.add_patch(Rectangle((x + 1, y - 1), ref_w, 1, facecolor=REFERENCE_COLOR,
                               edgecolor="none"))
    ax.add_patch(Rectangle((x + 1 + ref_w, y - 1), spare_w, 1, facecolor="#ffffff",
                           edgecolor=SPARE, hatch="//////", linewidth=0))
    ax.add_patch(Rectangle((x, y - 1 - spare_h), 1 + ref_w + spare_w, spare_h,
                           facecolor="#ffffff", edgecolor=SPARE, hatch="//////", linewidth=0))
    ax.add_patch(Rectangle((x, y - 1 - spare_h), 1 + ref_w + spare_w, 1 + spare_h,
                           facecolor="none", edgecolor=MUTED, linewidth=0.6))
    dark = tile["fill"] > 0.45 and used_h > 0.8 and used_w > 0.6   # both labels on the fill
    # a light box keeps dark text readable where it crosses the edge of the fill
    box = None if dark else {"boxstyle": "round,pad=0.12", "facecolor": "#ffffff",
                             "edgecolor": "none", "alpha": 0.85}
    ax.text(x + 0.5, y - 0.5, f"{100 * tile['fill']:.0f} %", ha="center",
            va="bottom" if position else "center", fontsize=6.5,
            color="#ffffff" if dark else TEXT, bbox=box)
    if position:                                # (row block, column block) of the tile
        ax.text(x + 0.5, y - 0.57, f"r{tile['row_block']} c{tile['col_block']}", ha="center",
                va="top", fontsize=5.5, color="#ffffff" if dark else MUTED, bbox=box)


def _footer(totals: dict[str, Any]) -> tuple[str, str]:
    """The footer of a tile-map panel, as two text columns."""
    fits = sorted(totals["fits"].items(), key=lambda kv: int(kv[0]))
    budgets = " / ".join(b for b, _ in fits)
    answers = " / ".join("yes" if ok else "no" for _, ok in fits)
    return (f"Total tiles: {totals['tiles']}\n"
            f"Encoders: {totals['encoders']}  (N_in, first layer)\n"
            f"Readouts: {totals['readouts']}  (one per neuron)",
            f"Rows driven: {totals['rows_driven']}  (rows used, all tiles)\n"
            f"Reference columns: {totals['reference_columns']}\n"
            f"Fits {budgets} tiles: {answers}")


def plot_tiles(routing: dict[str, Any], out: Path) -> tuple[list[Path], dict[str, Any]]:
    """The tiles figure of one model; returns the files and the plotted data per scheme."""
    data = {scheme: tiles_data(report) for scheme, report in routing.items()}
    schemes = list(data)
    model = data[schemes[0]]["model"]
    cmap = _fill_map()
    n_layers = len(data[schemes[0]]["layers"])
    # a layer takes the same height in every panel, so the layers line up across schemes
    lines = [max(-(-data[s]["layers"][i]["n_tiles"] // TILES_PER_LINE) for s in schemes)
             for i in range(n_layers)]
    pitch_y = 1 + max(d["spare_rows"] / d["tile_rows"] for d in data.values()) + GAP
    pitch = {s: 1 + d["spare_cols"] / d["tile_cols"] + (REF_STRIP if s == "B" else 0) + GAP
             for s, d in data.items()}
    widths = {s: LABEL_WIDTH + TILES_PER_LINE * pitch[s] for s in schemes}
    total_h = sum(n * pitch_y for n in lines) + LAYER_GAP * (n_layers - 1)
    unit = 0.44                                            # inches per tile width
    panel_gap = 0.45                                       # inches between the panels
    top_in, bottom_in = 0.95, 1.5                          # titles; footer, colour bar, legend
    fig_w = unit * sum(widths.values()) + panel_gap * (len(schemes) - 1) + 0.5
    fig_h = unit * total_h + top_in + bottom_in
    fig = plt.figure(figsize=(fig_w, fig_h))
    top, bottom = 1 - top_in / fig_h, bottom_in / fig_h
    left = 0.25 / fig_w
    for s in schemes:
        d = data[s]
        w = unit * widths[s] / fig_w
        ax = fig.add_axes((left, bottom, w, top - bottom))
        ax.set_xlim(0, widths[s])
        ax.set_ylim(-total_h, 0)
        ax.axis("off")
        y = 0.0
        for layer, n_lines in zip(d["layers"], lines, strict=True):
            name, size = layer["label"].split("  ", 1)
            ax.text(0, y - 0.05, name, fontsize=8, color=TEXT, va="top", ha="left",
                    fontweight="bold")
            ax.text(0, y - 0.42, size, fontsize=7.5, color=TEXT, va="top", ha="left")
            tiles = sorted(layer["tiles"], key=lambda t: t["index"])
            for k, tile in enumerate(tiles):
                _draw_tile(ax, LABEL_WIDTH + (k % TILES_PER_LINE) * pitch[s],
                           y - (k // TILES_PER_LINE) * pitch_y, tile, d, cmap,
                           bands=s == "A", position=len(tiles) > 1)
            y -= n_lines * pitch_y + LAYER_GAP
        ax.set_title(SCHEME_TITLE.get(s, f"Scheme {s}"), fontsize=9, color=TEXT, loc="left",
                     pad=6)
        col1, col2 = _footer(d["totals"])
        for dx, text in ((0.0, col1), (1.95, col2)):
            fig.text(left + dx / fig_w, bottom - 0.1 / fig_h, text, fontsize=7, color=TEXT,
                     va="top", ha="left", linespacing=1.35)
        left += w + panel_gap / fig_w
    cax = fig.add_axes((0.25 / fig_w, 0.62 / fig_h, 3.0 / fig_w, 0.09 / fig_h))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 100), cmap=cmap), cax=cax,
                       orientation="horizontal")
    bar.set_label("Tile fill: weight cells used / logical cells (%)", fontsize=7, color=MUTED,
                  labelpad=2)
    bar.ax.tick_params(labelsize=6.5, colors=MUTED, length=2, pad=1)
    bar.outline.set_edgecolor(GRID)
    d0 = data[schemes[0]]
    fig.suptitle(f"{label(model)}: tile map at tile size {d0['tile_rows']}×{d0['tile_cols']}",
                 fontsize=11, color=TEXT, x=0.25 / fig_w, ha="left", y=1 - 0.12 / fig_h)
    legend = ("Hatched strips: spare rows and columns (1 per 16, not for weights). "
              "Scheme A bands: W+ / W- row pairs (schematic).\n"
              "Orange strip: Scheme B reference column (1 column, drawn wider). "
              "r / c: row block / column block of a tile.")
    fig.text(0.25 / fig_w, 0.05 / fig_h, legend, fontsize=6, color=MUTED, va="bottom",
             linespacing=1.3)
    return _save(fig, out, f"map_{slug(model)}_tiles"), data


def _box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, face: str,
         edge: str = MUTED, size: float = 7.0) -> tuple[float, float, float, float]:
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
                                facecolor=face, edgecolor=edge, linewidth=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=TEXT)
    return (x - w / 2, x + w / 2, y, h)


def _arrow(ax: plt.Axes, a: tuple[float, float], b: tuple[float, float], color: str) -> None:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, linewidth=0.9,
                                 color=color, shrinkA=1, shrinkB=1))


def _draw_routing(ax: plt.Axes, d: dict[str, Any], plain: bool = False) -> None:
    """Dataflow of one layer, left to right: sources, tiles, combiners, readouts, activation, sink.

    ``plain``: box labels without the module IDs (M1, M5, M7, M8).
    """
    def mod(text: str, module: str) -> str:
        return text if plain else f"{text} ({module})"

    color = SCHEME_COLOR.get(d["scheme"], MUTED)
    r, c = d["r"], d["c"]
    xs = {"source": 0.0, "tile": 2.6, "combiner": 5.3, "readout": 7.5, "act": 9.5, "sink": 11.3}
    box_h = 0.62
    step = 0.86                                           # vertical pitch of the tile boxes
    tile_y = {t["index"]: -(t["row_block"] * c + t["col_block"]) * step for t in d["tiles"]}
    height = (r * c - 1) * step
    source_y = {}
    for s in d["sources"]:
        ys = [tile_y[i] for i in s["tiles"]]
        source_y[s["row_block"]] = sum(ys) / len(ys)
    comb_y = {}
    for cb in d["combiners"]:                             # at the mean height of its tiles
        ys = [tile_y[i] for i in cb["tiles"]]
        comb_y[cb["col_block"]] = sum(ys) / len(ys)
    stream = "previous-layer streams" if d["from"] != "host" else mod("input encoders", "M1")
    for s in d["sources"]:
        lo, hi = s["inputs"]
        fan = f"\nfan-out to {s['degree']} tiles" if s["degree"] > 1 else ""
        _box(ax, xs["source"], source_y[s["row_block"]], 2.0, box_h,
             f"{stream}\ninputs {lo}–{hi - 1} ({hi - lo}){fan}", "#ffffff", size=BOX_FONT)
        for i in s["tiles"]:
            _arrow(ax, (xs["source"] + 1.0, source_y[s["row_block"]]),
                   (xs["tile"] - 1.0, tile_y[i]), color)
    for t in d["tiles"]:
        ref = f" + {t['ref_cols']} ref" if t["ref_cols"] else ""
        _box(ax, xs["tile"], tile_y[t["index"]], 2.0, box_h,
             f"tile {t['index']}  (row {t['row_block']}, col {t['col_block']})\n"
             f"{t['rows_used']} rows × {t['cols_used']} cols{ref}", "#eaf2fd", color, BOX_FONT)
    for cb in d["combiners"]:
        y = comb_y[cb["col_block"]]
        lo, hi = cb["outputs"]
        kind = cb["kind"].replace("M8/", "") if plain else cb["kind"]
        text = (f"{kind} combiner\n{cb['partial_sums']} partial sums"
                if cb["partial_sums"] > 1 else f"{kind}: 1 tile\nno partial sums to combine")
        _box(ax, xs["combiner"], y, 1.9, box_h, text, "#ffffff", size=BOX_FONT)
        for i in cb["tiles"]:
            _arrow(ax, (xs["tile"] + 1.0, tile_y[i]), (xs["combiner"] - 0.95, y), color)
        _box(ax, xs["readout"], y, 1.8, box_h,
             f"{mod('readouts', 'M5')}\noutputs {lo}–{hi - 1} ({hi - lo})", "#ffffff",
             size=BOX_FONT)
        _arrow(ax, (xs["combiner"] + 0.95, y), (xs["readout"] - 0.9, y), color)
        _arrow(ax, (xs["readout"] + 0.9, y), (xs["act"] - 0.75, -height / 2), color)
    relu = "relu" in d["activation"].lower()
    _box(ax, xs["act"], -height / 2, 1.5, box_h,
         mod("Stream ReLU", "M7") if relu else "no activation\n(final layer)", "#ffffff",
         size=BOX_FONT)
    sink = "host (output)" if d["to"] == "host" else f"next layer: {d['to']}"
    _box(ax, xs["sink"], -height / 2, 1.5, box_h, sink, "#ffffff", size=BOX_FONT)
    _arrow(ax, (xs["act"] + 0.75, -height / 2), (xs["sink"] - 0.75, -height / 2), color)
    ax.set_xlim(-1.2, 12.2)
    ax.set_ylim(-height - 0.6, 0.6)
    ax.axis("off")


def plot_routing(routing: dict[str, Any], out: Path, layer: str | None = None,
                 plain: bool = False) -> tuple[list[Path], dict[str, Any]]:
    """The routing figure of one model; returns the files and the plotted data per scheme.

    ``plain``: box labels without module IDs, written as ``map_<model>_routing_plain``.
    """
    schemes = list(routing)
    layer = layer or pick_layer(routing[schemes[0]])
    data = {s: routing_data(report, layer) for s, report in routing.items()}
    model = data[schemes[0]]["model"]
    heights = [0.55 * (d["r"] * d["c"] - 1) * 0.86 + 1.35 for d in data.values()]
    fig, axes = plt.subplots(len(schemes), 1, figsize=(10.8, sum(heights) + 0.9),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    for ax, s in zip(axes[:, 0], schemes, strict=True):
        d = data[s]
        _draw_routing(ax, d, plain)
        t = d["totals"]
        n_comb = len(d["combiners"])

        def many(n: int, word: str) -> str:
            return f"{n} {word}{'' if n == 1 else 's'}"

        ax.set_title(
            f"Scheme {s}: {d['layer']} {d['n_in']}×{d['n_out']} → {d['r']}×{d['c']} "
            f"{'tile' if t['tiles'] == 1 else 'tiles'}  ·  {many(t['tiles'], 'tile')}, "
            f"{many(t['partial_sums'], 'partial sum')} into {many(n_comb, 'combiner')}, "
            f"{t['readouts']} readouts  ·  {d['input_drive'].split(':')[0]}",
            fontsize=8, color=TEXT, loc="left")
    fig.suptitle(f"{label(model)}: dataflow of layer {layer} (from routing.json)", fontsize=11,
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, out, f"map_{slug(model)}_routing{'_plain' if plain else ''}"), data


def plot_summary(routings: list[dict[str, Any]], out: Path) -> tuple[list[Path], dict[str, Any]]:
    """Grouped bars: tiles per model for each scheme, with the budgets as dashed lines."""
    data = summary_data(routings)
    models = data["models"]
    schemes = sorted({s for m in models for s in m["tiles"]})
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    width = 0.36
    for k, s in enumerate(schemes):
        xs = [i + (k - (len(schemes) - 1) / 2) * (width + 0.03) for i in range(len(models))]
        ys = [m["tiles"].get(s, 0) for m in models]
        ax.bar(xs, ys, width=width, color=SCHEME_COLOR.get(s, MUTED), label=f"Scheme {s}",
               edgecolor="#ffffff", linewidth=1.0)
        for x, y in zip(xs, ys, strict=True):    # inside the bar, below any budget line it meets
            top = y - 0.6
            while hit := [b for b in data["budgets"] if top - 2.0 < b < top + 0.4]:
                top = min(hit) - 0.6
            ax.text(x, top, str(y), ha="center", va="top", fontsize=8, color="#ffffff",
                    fontweight="bold")
    for budget in data["budgets"]:
        ax.axhline(budget, color=MUTED, linestyle="--", linewidth=0.9)
        ax.text(len(models) - 0.42, budget + 0.4, f"{budget} tiles", fontsize=7.5, color=MUTED,
                ha="left", va="bottom")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([label(m["model"]) for m in models], fontsize=9, color=TEXT)
    ax.set_xlim(-0.6, len(models) + 0.25)
    ax.set_ylim(0, max(max(data["budgets"]), max(max(m["tiles"].values()) for m in models)) + 5)
    ax.set_ylabel("Tiles", fontsize=8, color=MUTED)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8)
    ax.tick_params(axis="x", length=0)
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    size = models[0]["tile_size"]
    fig.suptitle(f"Tiles per model at tile size {size}×{size}", fontsize=11, color=TEXT, x=0.02,
                 ha="left")
    fig.text(0.02, 0.01, "Dashed lines: fabric tile budgets. One model per fabric configuration.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    return _save(fig, out, "map_summary"), data


def make_figures(routing_paths: list[Path], summary_paths: list[Path], out: Path,
                 layer: str | None = None, plain: bool = False) -> dict[str, Any]:
    """Build every figure; write and return the plotted data (``map_figures.json``).

    ``plain``: only the routing figures, with plain labels (``*_routing_plain``);
    nothing else is written.
    """
    out.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"models": {}, "files": []}
    if plain:
        for path in routing_paths:
            files_r, flow = plot_routing(load_routing(path), out, layer, plain=True)
            record["models"][next(iter(flow.values()))["model"]] = {"routing_json": str(path),
                                                                    "routing": flow}
            record["files"] += [str(p) for p in files_r]
        return record
    routings = []
    for path in routing_paths:
        routing = load_routing(path)
        routings.append(routing)
        files_t, tiles = plot_tiles(routing, out)
        files_r, flow = plot_routing(routing, out, layer)
        model = next(iter(tiles.values()))["model"]
        record["models"][model] = {"routing_json": str(path), "tiles": tiles, "routing": flow}
        record["files"] += [str(p) for p in files_t + files_r]
    summary_routings = routings + [load_routing(p) for p in summary_paths]
    order = list(MODEL_LABEL)                             # chart order: KWS models, then AE by size
    summary_routings.sort(key=lambda r: (
        order.index(m) if (m := next(iter(r.values()))["summary"]["model"]) in order
        else len(order)))
    files_s, summary = plot_summary(summary_routings, out)
    record["summary"] = summary
    record["summary_sources"] = [str(p) for p in [*routing_paths, *summary_paths]]
    record["files"] += [str(p) for p in files_s]
    (out / "map_figures.json").write_text(json.dumps(portable(record), indent=2) + "\n")
    return record


def main() -> dict[str, Any]:
    """Build the figures; return the plotted data."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--routing", type=Path, nargs="+", required=True,
                        help="routing.json files: tiles and routing figures, and the summary")
    parser.add_argument("--summary-routing", type=Path, nargs="*", default=[],
                        help="more routing.json files for the summary chart only")
    parser.add_argument("--layer", help="layer of the routing figure (default: a split layer)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "figures")
    parser.add_argument("--plain-labels", action="store_true",
                        help="only the routing figures, without module IDs (*_routing_plain)")
    args = parser.parse_args()
    record = make_figures(args.routing, args.summary_routing, args.out, args.layer,
                          args.plain_labels)
    for path in record["files"]:
        print(f"figure: {path}")
    for model, entry in record["models"].items():
        for scheme, tiles in entry.get("tiles", {}).items():
            print(f"{model} scheme {scheme}: {tiles['totals']}")
    return record


if __name__ == "__main__":
    main()
