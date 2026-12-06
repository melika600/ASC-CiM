"""ENOB(T_acc) of the AΣΔM per modulator frequency fc, and the shortest T_acc for a precision.

The table (``data/circuit/enob_vs_tacc_65nm.csv``, read by eye from EAS-CiM 2.0
Fig. 2b) gives ENOB at a few T_acc per fc. The fit per fc is monotone: an
isotonic (non-decreasing) regression of the points (pool-adjacent-violators),
then linear interpolation between them. Nothing is extrapolated: a T_acc
outside the table's range, or a precision the range cannot reach, raises
:class:`OutOfRange`. T_acc is in ms.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


class OutOfRange(ValueError):
    """A T_acc or precision outside the characterized range (never extrapolated)."""


def isotonic(values: list[float]) -> list[float]:
    """Non-decreasing least-squares fit of ``values`` (pool adjacent violators)."""
    blocks: list[list[float]] = []          # [sum, count]
    for v in values:
        blocks.append([v, 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, n = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += n
    out: list[float] = []
    for s, n in blocks:
        out += [s / n] * int(n)
    return out


@dataclass(frozen=True)
class TaccChoice:
    """Shortest T_acc meeting a precision; ``at_floor``: the range's lower end already meets it."""

    t_acc_ms: float
    at_floor: bool
    enob: float


@dataclass(frozen=True)
class EnobFit:
    """Monotone ENOB(T_acc) of one fc, defined on the table's T_acc range only."""

    fc_hz: float
    t_ms: tuple[float, ...]
    enob_points: tuple[float, ...]       # isotonic fit at t_ms

    @property
    def t_range_ms(self) -> tuple[float, float]:
        return self.t_ms[0], self.t_ms[-1]

    def enob(self, t_acc_ms: float) -> float:
        """ENOB at ``t_acc_ms``; raises :class:`OutOfRange` outside the table's range."""
        lo, hi = self.t_range_ms
        if not lo <= t_acc_ms <= hi:
            raise OutOfRange(f"T_acc {t_acc_ms} ms outside the characterized range "
                             f"{lo}–{hi} ms at fc {self.fc_hz:g} Hz (no extrapolation)")
        for (t0, e0), (t1, e1) in zip(zip(self.t_ms, self.enob_points),
                                      zip(self.t_ms[1:], self.enob_points[1:]), strict=False):
            if t0 <= t_acc_ms <= t1:
                return e0 + (e1 - e0) * (t_acc_ms - t0) / (t1 - t0)
        return self.enob_points[-1]

    def shortest_t_acc(self, bits: float) -> TaccChoice:
        """Shortest T_acc with ENOB ≥ ``bits``; raises :class:`OutOfRange` if the range cannot reach it.

        If the range's lower end already reaches ``bits``, that end is returned
        with ``at_floor = True``: the true shortest T_acc may be smaller.
        """
        if self.enob_points[0] >= bits:
            return TaccChoice(self.t_ms[0], True, self.enob_points[0])
        if self.enob_points[-1] < bits:
            raise OutOfRange(f"ENOB {bits} not reached at fc {self.fc_hz:g} Hz within "
                             f"{self.t_ms[0]}–{self.t_ms[-1]} ms (highest {self.enob_points[-1]:.2f})")
        for (t0, e0), (t1, e1) in zip(zip(self.t_ms, self.enob_points),
                                      zip(self.t_ms[1:], self.enob_points[1:]), strict=False):
            if e0 < bits <= e1:
                return TaccChoice(t0 + (t1 - t0) * (bits - e0) / (e1 - e0), False, float(bits))
        raise AssertionError("unreachable: monotone fit")


def load_enob_table(path: Path | str) -> dict[float, list[tuple[float, float]]]:
    """``{fc_hz: [(t_acc_ms, enob), ...]}`` from the CSV (``#`` lines are comments)."""
    with Path(path).open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    table: dict[float, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        table[float(row["fc_hz"])].append((float(row["tacc_ms"]), float(row["enob"])))
    return {fc: sorted(points) for fc, points in sorted(table.items())}


def fit_enob(table: dict[float, list[tuple[float, float]]],
             t_range_ms: tuple[float, float] | None = None) -> dict[float, EnobFit]:
    """One monotone fit per fc. ``t_range_ms`` must lie within each fc's points."""
    fits = {}
    for fc, points in table.items():
        t = [p[0] for p in points]
        if t_range_ms is not None and not (t[0] <= t_range_ms[0] and t_range_ms[1] <= t[-1]):
            raise ValueError(f"fc {fc:g} Hz: points cover {t[0]}–{t[-1]} ms, "
                             f"not the declared range {t_range_ms}")
        keep = [i for i, ti in enumerate(t)
                if t_range_ms is None or t_range_ms[0] <= ti <= t_range_ms[1]]
        fits[fc] = EnobFit(fc, tuple(t[i] for i in keep),
                           tuple(isotonic([points[i][1] for i in keep])))
    return fits
