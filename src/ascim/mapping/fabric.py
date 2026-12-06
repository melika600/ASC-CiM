"""Fabric fit of single models and of KWS + AE pairs."""

from __future__ import annotations

from dataclasses import dataclass

from ascim.mapping.tiles import map_model
from ascim.mapping.utilization import io_counts
from ascim.utils.config import ROLE_CANDIDATE, HardwareConfig, ModelSpec

KWS_PREFIX, AE_PREFIX = "kws_", "ae_"     # model names in configs/models.yaml


@dataclass(frozen=True)
class FabricEntry:
    """One model, or one KWS + AE pair held together without tile reuse."""

    models: tuple[str, ...]
    scheme: str
    tile_size: int
    tiles: int
    input_encoders: int
    row_drivers: int
    readouts: int                      # Σ n_out over the layers (after the M8/KCL combiner)
    readouts_per_tile: int             # alternative: output columns over all tiles
    reference_columns: int
    logical_cells: int                 # tiles × tile_size²
    fits: dict[int, bool]              # budget (tiles of this size) → fits by count

    @property
    def label(self) -> str:
        """``"kws_fc"`` or ``"kws_fc + ae_512"``."""
        return " + ".join(self.models)


def fabric_budgets(hw: HardwareConfig) -> dict[int, str]:
    """Tile budgets to report, ascending: the grids and the budgets of ``hardware.yaml``."""
    labels: dict[int, list[str]] = {}
    for rows, cols in hw.fabric.grids:
        labels.setdefault(rows * cols, []).append(f"{rows}×{cols}")
    for budget in hw.fabric.budgets:
        labels.setdefault(budget, [])
    return {b: f"{b} ({', '.join(labels[b])})" if labels[b] else str(b) for b in sorted(labels)}


def candidate_pairs(models: dict[str, ModelSpec]) -> list[tuple[str, str]]:
    """Every (KWS candidate, AE candidate) pair, in ``models.yaml`` order."""
    names = [n for n, m in models.items() if m.role == ROLE_CANDIDATE]
    return [(k, a) for k in names if k.startswith(KWS_PREFIX)
            for a in names if a.startswith(AE_PREFIX)]


def fabric_entries(models: dict[str, ModelSpec], scheme: str,
                   hw: HardwareConfig) -> list[FabricEntry]:
    """All models alone, then the candidate pairs, for one scheme and the tile size of ``hw``."""
    budgets = fabric_budgets(hw)
    size = hw.tile.rows
    single = {}
    for name, model in models.items():
        mapping = map_model(model, scheme, hw)
        single[name] = (mapping.tiles, io_counts(mapping, model))
    groups = [(name,) for name in models] + candidate_pairs(models)
    entries = []
    for group in groups:
        tiles = sum(single[n][0] for n in group)
        entries.append(FabricEntry(
            models=tuple(group), scheme=scheme, tile_size=size, tiles=tiles,
            input_encoders=sum(single[n][1].input_encoders for n in group),
            row_drivers=sum(single[n][1].row_drivers for n in group),
            readouts=sum(single[n][1].readouts for n in group),
            readouts_per_tile=sum(single[n][1].readouts_per_tile for n in group),
            reference_columns=sum(single[n][1].reference_columns for n in group),
            logical_cells=tiles * size * size,
            fits={b: tiles <= b for b in budgets},
        ))
    return entries


def superset_tile(hw: HardwareConfig) -> tuple[int, int]:
    """Physical (rows, cols) of a tile that can run either scheme.

    Rows: logical + redundancy (Scheme A interleaves G+/G− rows inside them).
    Columns: logical + redundancy + the largest reference-column count of
    the schemes (Scheme B's reference column), e.g. 136 × 137 at 128.
    """
    return hw.tile.physical_rows, max(hw.physical_cols(key) for key in hw.schemes)
