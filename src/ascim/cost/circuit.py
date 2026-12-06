"""Circuit and device parameters of the cost model, with provenance (``configs/circuit_65nm.yaml``).

Every entry must say where its value comes from: ``published`` (``source`` and
``figure``), ``measured`` (``source``) or ``assumed`` (a placeholder, ``note``).
An entry without a valid provenance is rejected. G_min / G_max are not copied
into the file: they are read from ``configs/hardware.yaml`` (``device.g_hrs_uS``,
``device.g_lrs_uS``) and carry the provenance given in the file.

Units inside this module: powers in W, energies in J, areas in µm², conductances
in µS, voltages in V, frequencies in Hz.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ascim.utils.config import HardwareConfig, load_hardware
from ascim.utils.provenance import REPO_ROOT

CIRCUIT_PATH = REPO_ROOT / "configs" / "circuit_65nm.yaml"
PROVENANCES = ("published", "measured", "assumed")
SCALINGS = ("none", "linear_fc")
UNIT_FACTOR = {"V": 1.0, "uW": 1e-6, "fJ": 1e-15, "um2": 1.0, "uA": 1e-6, "nA": 1e-9}
REQUIRED = {"v_read": "V", "p_readout": "uW", "p_encoder": "uW", "p_relu": "uW",
            "e_rowdrive": "fJ", "p_ref_mirror": "uW", "a_cell": "um2", "a_readout": "um2",
            "a_encoder": "um2", "a_ref_mirror": "um2", "i_in_max_modulator": "uA",
            "iref_published": "nA"}


@dataclass(frozen=True)
class Param:
    """One circuit parameter: value in its own unit, scaling with fc, provenance."""

    name: str
    value: float
    unit: str
    provenance: str
    source: str | None = None
    figure: str | None = None
    note: str | None = None
    scaling: str = "none"
    at_fc_hz: float | None = None
    scaling_provenance: str | None = None     # provenance of the fc scaling (if any)
    conditions: str | None = None

    @property
    def assumed(self) -> bool:
        """True if the value, or its scaling with fc, is assumed."""
        return self.provenance == "assumed" or self.scaling_provenance == "assumed"

    @property
    def si(self) -> float:
        """Value in SI units (W, J, V; areas stay in µm²)."""
        return self.value * UNIT_FACTOR[self.unit]

    def at(self, fc_hz: float) -> float:
        """SI value at modulator frequency ``fc_hz`` (``linear_fc``: ∝ fc)."""
        if self.scaling == "linear_fc":
            return self.si * fc_hz / float(self.at_fc_hz)
        return self.si


@dataclass(frozen=True)
class CircuitParams:
    """The parsed ``circuit_65nm.yaml`` plus G_min / G_max from ``hardware.yaml``."""

    params: dict[str, Param]
    enob_path: Path
    enob_provenance: dict[str, Any]
    t_acc_range_ms: tuple[float, float]
    g_min_uS: float          # noqa: N815
    g_max_uS: float          # noqa: N815
    conductance_provenance: dict[str, Any]
    sensitivity_factors: tuple[float, ...]
    reference_point: dict[str, Any]
    divider_iref: tuple[Param, ...] = ()
    divider_fraction: Param | None = None
    divider_k_limit: float | None = None
    scale: dict[str, float] = dataclasses.field(default_factory=dict)   # sensitivity factors applied

    def __getitem__(self, name: str) -> Param:
        return self.params[name]

    @property
    def assumed(self) -> list[str]:
        """Parameters whose value or fc scaling is assumed (``conductance`` included if assumed).

        These are the ones the sensitivity sweep varies.
        """
        names = [n for n, p in self.params.items() if p.assumed]
        if self.conductance_provenance["provenance"] == "assumed":
            names.append("conductance")
        return names

    def scaled(self, name: str, factor: float) -> CircuitParams:
        """A copy with parameter ``name`` (or ``conductance``: G_min and G_max) times ``factor``."""
        scale = {**self.scale, name: self.scale.get(name, 1.0) * factor}
        if name == "conductance":
            return dataclasses.replace(self, g_min_uS=self.g_min_uS * factor,
                                       g_max_uS=self.g_max_uS * factor, scale=scale)
        if name not in self.params:
            raise KeyError(f"unknown circuit parameter {name!r}")
        param = dataclasses.replace(self.params[name], value=self.params[name].value * factor)
        return dataclasses.replace(self, params={**self.params, name: param}, scale=scale)


def _check_provenance(entry: dict[str, Any], where: str) -> None:
    kind = entry.get("provenance")
    if kind not in PROVENANCES:
        raise ValueError(f"{where}: provenance must be one of {list(PROVENANCES)}, got {kind!r}")
    if kind == "published" and not (entry.get("source") and entry.get("figure")):
        raise ValueError(f"{where}: a published value needs 'source' (paper) and 'figure'")
    if kind == "measured" and not entry.get("source"):
        raise ValueError(f"{where}: a measured value needs 'source'")


def _param(name: str, entry: Any) -> Param:
    where = f"circuit parameter {name!r}"
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: needs value, unit and provenance (got {entry!r})")
    _check_provenance(entry, where)
    value = entry.get("value")
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where}: value must be a number, got {value!r}")
    unit = entry.get("unit")
    if unit not in UNIT_FACTOR:
        raise ValueError(f"{where}: unit must be one of {list(UNIT_FACTOR)}, got {unit!r}")
    if name in REQUIRED and unit != REQUIRED[name]:
        raise ValueError(f"{where}: unit must be {REQUIRED[name]!r}, got {unit!r}")
    scaling = entry.get("scaling", "none")
    if scaling not in SCALINGS:
        raise ValueError(f"{where}: scaling must be one of {list(SCALINGS)}, got {scaling!r}")
    if scaling == "linear_fc" and not entry.get("at_fc_hz"):
        raise ValueError(f"{where}: scaling linear_fc needs at_fc_hz")
    scaling_provenance = entry.get("scaling_provenance")
    if scaling != "none" and entry["provenance"] != "assumed":
        if scaling_provenance not in PROVENANCES:   # a published value at one fc says nothing of others
            raise ValueError(f"{where}: a {entry['provenance']} value with scaling {scaling} needs "
                             f"scaling_provenance (one of {list(PROVENANCES)})")
    return Param(name, float(value), unit, entry["provenance"], entry.get("source"),
                 entry.get("figure"), entry.get("note"), scaling,
                 None if entry.get("at_fc_hz") is None else float(entry["at_fc_hz"]),
                 scaling_provenance, entry.get("conditions"))


def parse_circuit(raw: dict[str, Any], hw: HardwareConfig) -> CircuitParams:
    """Validate a ``circuit_65nm.yaml`` mapping; raise ``ValueError`` on any missing provenance."""
    table = raw.get("enob_table") or {}
    _check_provenance(table, "enob_table")
    conductance = raw.get("conductance") or {}
    _check_provenance(conductance, "conductance")
    if (conductance.get("g_min_from"), conductance.get("g_max_from")) != ("device.g_hrs_uS",
                                                                         "device.g_lrs_uS"):
        raise ValueError("conductance: g_min_from / g_max_from must be device.g_hrs_uS / "
                         "device.g_lrs_uS (configs/hardware.yaml)")
    if hw.device.g_hrs_uS is None or hw.device.g_lrs_uS is None:
        raise ValueError("configs/hardware.yaml: device.g_hrs_uS / g_lrs_uS are not set")
    params = {name: _param(name, entry) for name, entry in (raw.get("parameters") or {}).items()}
    missing = sorted(set(REQUIRED) - set(params))
    if missing:
        raise ValueError(f"circuit parameters missing: {missing}")
    divider = raw.get("divider_check") or {}
    irefs = []
    for k, item in enumerate(divider.get("iref", [])):
        if "parameter" in item:
            irefs.append(params[item["parameter"]])
        else:
            irefs.append(_param(f"divider_check.iref[{k}]", item))
    fraction = None
    if divider:
        entry = divider.get("input_fraction") or {}
        _check_provenance(entry, "divider_check.input_fraction")
        fraction = Param("input_fraction", float(entry["value"]), "V", entry["provenance"],
                         entry.get("source"), entry.get("figure"), entry.get("note"))
    lo, hi = (float(v) for v in table.get("t_acc_range_ms", (0.0, 0.0)))
    if not 0 < lo < hi:
        raise ValueError("enob_table.t_acc_range_ms must be [lo, hi] with 0 < lo < hi")
    return CircuitParams(
        params=params, enob_path=REPO_ROOT / table["path"],
        enob_provenance={k: v for k, v in table.items() if k != "t_acc_range_ms"},
        t_acc_range_ms=(lo, hi), g_min_uS=float(hw.device.g_hrs_uS),
        g_max_uS=float(hw.device.g_lrs_uS), conductance_provenance=dict(conductance),
        sensitivity_factors=tuple(float(f) for f in raw.get("sensitivity_factors", (1.0,))),
        reference_point=dict(raw["reference_point"]),
        divider_iref=tuple(irefs), divider_fraction=fraction,
        divider_k_limit=None if not divider else float(divider["k_limit"]),
    )


def load_circuit(path: Path | str = CIRCUIT_PATH, hw: HardwareConfig | None = None,
                 ) -> CircuitParams:
    """Load and validate ``configs/circuit_65nm.yaml``."""
    return parse_circuit(yaml.safe_load(Path(path).read_text()), hw or load_hardware())
