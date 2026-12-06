"""Typed loaders for ``configs/hardware.yaml``, ``models.yaml`` and ``model_roles.yaml``.

``hardware.yaml`` is authoritative for the tile size (docs/spec.md §2); loading
``models.yaml`` fails if its ``tile_rows``/``tile_cols`` differ.

Layer names follow ``models.yaml``. Older documents (docs/overview.md §1) name the
autoencoder layers D1..D8; they map in order: D1 = D1, D2-D4 = E2-E4, D5-D8 = Dd1-Dd4.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"
HARDWARE_PATH = CONFIG_DIR / "hardware.yaml"
MODELS_PATH = CONFIG_DIR / "models.yaml"
MODEL_ROLES_PATH = CONFIG_DIR / "model_roles.yaml"
WORKLOADS_PATH = CONFIG_DIR / "workloads.yaml"

LAYER_TYPES = ("dense", "conv_im2col", "depthwise")
ACTIVATIONS = ("relu", "none")
HOST_OPS = {"flatten": {"frames", "coefficients"},
            "window": {"frames", "coefficients", "window_frames", "stride_frames"},
            "average": {"windows"}}
# Differential (2 rows per input) row layouts. "interleaved": rows 2i/2i+1 hold
# W+/W- of input i, W- driven by the inverted stream, subtraction by KCL.
LAYOUTS = ("interleaved",)
RESERVED_LAYOUTS = ("paired_arrays",)
# Bias: where it is applied, and how often in a row-split layer. The
# functional model must add the bias once per output column.
BIAS_APPLIED_AT = ("column_offset_current",)
BIAS_SPLIT_LAYERS = ("once_per_output",)
REDUNDANCY_GROUP = 16  # one redundancy spare per 16 logical rows / columns
ROLE_CANDIDATE = "candidate"
ROLE_REFERENCE_ONLY = "reference_only"


class ConfigError(ValueError):
    """A configuration file has a missing, unknown or invalid entry."""


# --------------------------------------------------------------------------- #
# hardware.yaml
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TileConfig:
    """Logical tile size and redundancy spares. The physical size is derived."""

    rows: int
    cols: int
    redundancy_rows: int
    redundancy_cols: int
    sizes: tuple[int, ...] = ()     # tile sizes of the tile-size study

    @property
    def physical_rows(self) -> int:
        """Logical rows plus redundancy rows."""
        return self.rows + self.redundancy_rows

    def physical_cols(self, ref_cols: int = 0) -> int:
        """Logical columns plus redundancy columns plus reference columns.

        The Scheme B reference column is an extra physical column, not a
        redundancy spare, so the result depends on the scheme.
        """
        return self.cols + self.redundancy_cols + ref_cols


@dataclass(frozen=True)
class FabricConfig:
    """Tile budget of the fabric."""

    tile_budget: int
    tile_budget_alternatives: tuple[int, ...]
    grids: tuple[tuple[int, int], ...] = ()     # tile grids to report

    @property
    def budgets(self) -> tuple[int, ...]:
        """Default budget followed by the alternatives to report."""
        return (self.tile_budget, *self.tile_budget_alternatives)


@dataclass(frozen=True)
class SchemeConfig:
    """One signed-weight scheme (A = differential, B = offset + reference)."""

    key: str
    name: str
    rows_per_input: int
    reference_column: bool
    offset_c: float | None
    layout: str | None = None

    @property
    def ref_cols(self) -> int:
        """Reference columns per tile (extra physical columns): 1 or 0."""
        return 1 if self.reference_column else 0


@dataclass(frozen=True)
class HwEffectValues:
    """One operating point of the hardware effects."""

    b_out: int
    sigma: float
    b_w: int
    b_in: int


@dataclass(frozen=True)
class HwSweepValues:
    """Values swept for each hardware effect."""

    b_out: tuple[int, ...]
    sigma: tuple[float, ...]
    b_w: tuple[int, ...]
    b_in: tuple[int, ...]


INPUT_CLIP_MODES = ("global", "per_coefficient")
WEIGHT_RANGE_MODES = ("mse", "max", "percentile")
WEIGHT_EQUALIZATION_MODES = ("none", "cle")
CLIP_MODES = ("ema_mse", "ema_percentile")
B_LEVEL_MODES = ("odd", "full")


@dataclass(frozen=True)
class DeviceConfig:
    """RRAM cell: G = G_min + level·ΔG."""

    g_on_off_ratio: float   # G_max / G_min; ``inf`` = ideal cell with G_min = 0
    g_lrs_uS: float | None = None   # noqa: N815  G_max in µS (None: not given)
    g_hrs_uS: float | None = None   # noqa: N815  G_min in µS (None: not given)

    @property
    def g_min_fraction(self) -> float:
        """G_min as a fraction of the cell range G_max − G_min: 1 / (ratio − 1)."""
        return 0.0 if math.isinf(self.g_on_off_ratio) else 1.0 / (self.g_on_off_ratio - 1.0)


@dataclass(frozen=True)
class WeightRangeConfig:
    """How a layer's weight full scale ``w_absmax`` is set."""

    mode: str               # "max" or "percentile"
    percentile: float


@dataclass(frozen=True)
class ClipConfig:
    """Clip tracking of the quantizers."""

    per_layer: bool
    ema_momentum: float
    percentile: float = 100.0
    mode: str = "ema_percentile"
    calibration_batches: int = 20
    calibration_batch_size: int = 100


@dataclass(frozen=True)
class MseSearchConfig:
    """Candidate grid of the MSE-optimal clip and weight scale."""

    points: int
    min_fraction: float


@dataclass(frozen=True)
class InputClipConfig:
    """Fixed clip of the first-layer input (encoder M1)."""

    mode: str          # "global" or "per_coefficient"
    percentile: float


@dataclass(frozen=True)
class NoiseConfig:
    """Cell-noise modeling choices."""

    clamp: str         # "nonnegative": a noisy cell is clamped at 0 (assumption)
    eval_seed_base: int


@dataclass(frozen=True)
class HwEffectsConfig:
    """Hardware-effect defaults and sweep values (docs/spec.md §3)."""

    defaults: HwEffectValues
    sweep_values: HwSweepValues
    clip: ClipConfig
    eval_noise_instances: int
    input_clip: InputClipConfig = InputClipConfig("global", 99.9)
    noise: NoiseConfig = NoiseConfig("nonnegative", 0)
    weight_range: WeightRangeConfig = WeightRangeConfig("max", 99.9)
    mse_search: MseSearchConfig = MseSearchConfig(100, 0.05)
    b_w_levels_b: str = "odd"
    weight_equalization: str = "none"   # "cle": cross-layer equalization of the folded checkpoint

    def to_dict(self) -> dict[str, Any]:
        """Plain-data form for run configs.

        ``weight_equalization`` is left out when it is ``"none"``, so the
        resolved configs (and their hashes) of runs made before the option
        existed are unchanged.
        """
        out = dataclasses.asdict(self)
        if self.weight_equalization == "none":
            del out["weight_equalization"]
        return out

    def eval_noise_seeds(self) -> tuple[int, ...]:
        """Seeds of the N_chip evaluation noise instances (same for every sweep point)."""
        return tuple(self.noise.eval_seed_base + k for k in range(self.eval_noise_instances))


STREAM_ENCODINGS = ("bipolar", "unipolar")
G_RATIO_TOLERANCE = 0.01   # g_lrs_uS / g_hrs_uS against g_on_off_ratio


@dataclass(frozen=True)
class CircuitConfig:
    """Inputs of the column-current check. ``None`` = TODO in the file: not evaluated."""

    v_read: float | None = None            # volts
    modulator_i_max: float | None = None   # microamperes
    current_scale: float | None = None     # modulator input current / column current
    stream_encoding: str | None = None     # "bipolar" | "unipolar"


@dataclass(frozen=True)
class UtilizationConfig:
    """Tile classes by programmed cells / logical cells: full, half, sparse."""

    full_min: float = 0.90
    half_min: float = 0.50

    def classify(self, fraction: float) -> str:
        """``"full"``, ``"half"`` or ``"sparse"``."""
        if fraction >= self.full_min:
            return "full"
        return "half" if fraction >= self.half_min else "sparse"


@dataclass(frozen=True)
class HardwareConfig:
    """Contents of ``configs/hardware.yaml``."""

    tile: TileConfig
    fabric: FabricConfig
    schemes: dict[str, SchemeConfig]
    bias_uses_crossbar_row: bool
    hw_effects: HwEffectsConfig
    seeds: tuple[int, ...]
    accuracy_tolerance: float
    bias_applied_at: str
    bias_split_layers: str
    device: DeviceConfig = DeviceConfig(math.inf)
    circuit: CircuitConfig = CircuitConfig()
    utilization: UtilizationConfig = UtilizationConfig()

    def with_tile_size(self, size: int) -> HardwareConfig:
        """The same hardware with ``size × size`` logical tiles and ``size/16`` spares.

        ``configs/models.yaml`` (the tile-count oracle) is loaded and checked
        with the file's own tile size; only the mapper gets the result of this.
        """
        if size < REDUNDANCY_GROUP or size % REDUNDANCY_GROUP:
            raise ConfigError(f"tile size must be a positive multiple of {REDUNDANCY_GROUP}, got {size}")
        spares = size // REDUNDANCY_GROUP
        return dataclasses.replace(self, tile=dataclasses.replace(
            self.tile, rows=size, cols=size, redundancy_rows=spares, redundancy_cols=spares))

    def physical_cols(self, scheme: str) -> int:
        """Physical columns of a tile under this scheme (A: 136, B: 137)."""
        return self.tile.physical_cols(self.scheme(scheme).ref_cols)

    def scheme(self, key: str) -> SchemeConfig:
        """Return the scheme with this key (``"A"`` or ``"B"``)."""
        try:
            return self.schemes[key]
        except KeyError:
            raise ConfigError(
                f"unknown scheme {key!r}; available: {sorted(self.schemes)}"
            ) from None


# --------------------------------------------------------------------------- #
# models.yaml + model_roles.yaml
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExpectedTiles:
    """Expected mapping of one layer under one scheme (test oracle)."""

    tiles: int
    r: int | None = None
    c: int | None = None
    channels_per_tile: int | None = None


@dataclass(frozen=True)
class LayerSpec:
    """One layer of a model.

    ``dense`` and ``conv_im2col`` layers have ``n_in``/``n_out`` (the logical
    matrix); ``depthwise`` layers have ``channels``/``rows_per_channel``.
    ``positions`` is the number of times the weights are reused per inference.
    """

    name: str
    type: str
    act: str | None
    positions: int
    expected: dict[str, ExpectedTiles]
    n_in: int | None = None
    n_out: int | None = None
    channels: int | None = None
    rows_per_channel: int | None = None

    @property
    def weights(self) -> int:
        """Number of weights (bias excluded)."""
        if self.type == "depthwise":
            assert self.channels is not None and self.rows_per_channel is not None
            return self.channels * self.rows_per_channel
        assert self.n_in is not None and self.n_out is not None
        return self.n_in * self.n_out


@dataclass(frozen=True)
class ModelSpec:
    """One model of ``configs/models.yaml`` with its role."""

    name: str
    description: str
    weights: int
    expected_tiles: dict[str, int]
    layers: tuple[LayerSpec, ...]
    role: str
    role_reason: str | None


# --------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------- #
def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(Path(path).read_text())
    except FileNotFoundError:
        raise ConfigError(f"{path}: file not found") from None
    except yaml.YAMLError as err:
        raise ConfigError(f"{path}: invalid YAML: {err}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def _mapping(
    value: Any, where: str, required: set[str], optional: set[str] | None = None
) -> dict[str, Any]:
    """Check that ``value`` is a mapping with exactly the allowed keys."""
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected a mapping, got {value!r}")
    optional = optional or set()
    missing = required - set(value)
    unknown = set(value) - required - optional
    if missing:
        raise ConfigError(f"{where}: missing key(s) {sorted(missing)}")
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(map(str, unknown))}")
    return value


def _int(value: Any, where: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{where}: expected an integer >= {minimum}, got {value!r}")
    return value


def _float(value: Any, where: str, low: float, high: float) -> float:
    """Number in ``[low, high]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    if not low <= value <= high:
        raise ConfigError(f"{where}: {value!r} is outside [{low}, {high}]")
    return float(value)


TODO = "TODO"


def _todo_float(value: Any, where: str) -> float | None:
    """A positive number, or ``None`` for the literal ``TODO`` (value not known yet)."""
    if value == TODO:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ConfigError(f"{where}: expected a positive number or TODO, got {value!r}")
    return float(value)


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where}: expected true/false, got {value!r}")
    return value


def _str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where}: expected a non-empty list, got {value!r}")
    if len(set(map(repr, value))) != len(value):
        raise ConfigError(f"{where}: duplicate entries in {value!r}")
    return value


# --------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------- #
def load_hardware(path: Path | str = HARDWARE_PATH) -> HardwareConfig:
    """Load and validate ``hardware.yaml``. Raises ``ConfigError`` on any problem."""
    path = Path(path)
    f = path.name
    raw = _mapping(
        _read_yaml(path), f,
        {"tile", "fabric", "schemes", "bias", "device", "hw_effects", "seeds",
         "accuracy_tolerance", "utilization", "circuit"},
    )

    t = _mapping(raw["tile"], f"{f}: tile",
                 {"rows", "cols", "redundancy_rows", "redundancy_cols", "sizes"})
    sizes = tuple(_int(v, f"{f}: tile.sizes") for v in _list(t["sizes"], f"{f}: tile.sizes"))
    tile = TileConfig(**{k: _int(t[k], f"{f}: tile.{k}") for k in t if k != "sizes"}, sizes=sizes)
    for spares, size, axis in ((tile.redundancy_rows, tile.rows, "rows"),
                               (tile.redundancy_cols, tile.cols, "cols")):
        if spares * REDUNDANCY_GROUP != size:
            raise ConfigError(
                f"{f}: tile.redundancy_{axis}: must be {axis}/{REDUNDANCY_GROUP} "
                f"(1 spare per {REDUNDANCY_GROUP}), got {spares} for {size} {axis}"
            )

    for size in sizes:
        if size % (2 * REDUNDANCY_GROUP):
            raise ConfigError(f"{f}: tile.sizes: {size} is not a multiple of {2 * REDUNDANCY_GROUP}")
    if tile.rows not in sizes or tile.rows != tile.cols:
        raise ConfigError(f"{f}: tile.sizes must contain the square project tile ({tile.rows}×{tile.cols})")

    fb = _mapping(raw["fabric"], f"{f}: fabric",
                  {"tile_budget", "tile_budget_alternatives", "grids"})
    grids = []
    for g in _list(fb["grids"], f"{f}: fabric.grids"):
        if not isinstance(g, list) or len(g) != 2:
            raise ConfigError(f"{f}: fabric.grids: expected [rows, cols] pairs, got {g!r}")
        grids.append((_int(g[0], f"{f}: fabric.grids"), _int(g[1], f"{f}: fabric.grids")))
    fabric = FabricConfig(
        tile_budget=_int(fb["tile_budget"], f"{f}: fabric.tile_budget"),
        tile_budget_alternatives=tuple(
            _int(v, f"{f}: fabric.tile_budget_alternatives")
            for v in _list(fb["tile_budget_alternatives"], f"{f}: fabric.tile_budget_alternatives")
        ),
        grids=tuple(grids),
    )

    schemes: dict[str, SchemeConfig] = {}
    for key, s in _mapping(raw["schemes"], f"{f}: schemes", {"A", "B"}).items():
        w = f"{f}: schemes.{key}"
        s = _mapping(s, w, {"name", "rows_per_input", "reference_column"},
                     {"offset_c", "layout"})
        rows_per_input = _int(s["rows_per_input"], f"{w}.rows_per_input")
        if rows_per_input not in (1, 2):
            raise ConfigError(f"{w}.rows_per_input: must be 1 or 2, got {rows_per_input}")
        if tile.rows % rows_per_input:
            raise ConfigError(
                f"{w}.rows_per_input: tile.rows ({tile.rows}) must be a multiple of it, "
                "so the rows of one input stay in one tile"
            )
        reference = _bool(s["reference_column"], f"{w}.reference_column")
        offset_c = None
        if reference:
            if "offset_c" not in s:
                raise ConfigError(f"{w}: reference_column needs offset_c")
            offset_c = _float(s["offset_c"], f"{w}.offset_c", 0.0, 1.0)
        elif "offset_c" in s:
            raise ConfigError(f"{w}: offset_c given without reference_column")
        layout = s.get("layout")
        if rows_per_input == 2:
            if layout in RESERVED_LAYOUTS:
                raise ConfigError(f"{w}.layout: {layout!r} is reserved and not implemented")
            if layout not in LAYOUTS:
                raise ConfigError(
                    f"{w}.layout: differential rows need layout in {list(LAYOUTS)}, got {layout!r}"
                )
        elif layout is not None:
            raise ConfigError(f"{w}.layout: only valid with rows_per_input = 2")
        schemes[key] = SchemeConfig(key, _str(s["name"], f"{w}.name"), rows_per_input,
                                    reference, offset_c, layout)

    bias = _mapping(raw["bias"], f"{f}: bias",
                    {"uses_crossbar_row", "applied_at", "split_layers"})
    for key, allowed in (("applied_at", BIAS_APPLIED_AT), ("split_layers", BIAS_SPLIT_LAYERS)):
        if bias[key] not in allowed:
            raise ConfigError(f"{f}: bias.{key}: {bias[key]!r} is not one of {list(allowed)}")
    bias_row = _bool(bias["uses_crossbar_row"], f"{f}: bias.uses_crossbar_row")
    if bias_row:
        raise ConfigError(
            f"{f}: bias.uses_crossbar_row: true is not supported (docs/spec.md §2: "
            "bias is a per-column offset and uses no crossbar row)"
        )

    hw_effects = _load_hw_effects(raw["hw_effects"], f"{f}: hw_effects")
    seeds = tuple(_int(v, f"{f}: seeds", 0) for v in _list(raw["seeds"], f"{f}: seeds"))
    tolerance = _float(raw["accuracy_tolerance"], f"{f}: accuracy_tolerance", 0.0, 1.0)
    dev = _mapping(raw["device"], f"{f}: device", {"g_on_off_ratio", "g_lrs_uS", "g_hrs_uS"})
    ratio = dev["g_on_off_ratio"]
    ratio = math.inf if ratio == "inf" else ratio
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not ratio > 1:
        raise ConfigError(f"{f}: device.g_on_off_ratio: must be a number > 1 or inf, got {ratio!r}")
    g_lrs = _todo_float(dev["g_lrs_uS"], f"{f}: device.g_lrs_uS")
    g_hrs = _todo_float(dev["g_hrs_uS"], f"{f}: device.g_hrs_uS")
    if g_lrs is not None and g_hrs is not None:
        if abs(g_lrs / g_hrs - ratio) > G_RATIO_TOLERANCE * ratio:
            raise ConfigError(
                f"{f}: device: g_lrs_uS / g_hrs_uS = {g_lrs / g_hrs:.4g} differs from "
                f"g_on_off_ratio = {ratio:g} by more than {100 * G_RATIO_TOLERANCE:g} %")
    u = _mapping(raw["utilization"], f"{f}: utilization", {"full_min", "half_min"})
    utilization = UtilizationConfig(_float(u["full_min"], f"{f}: utilization.full_min", 0.0, 1.0),
                                    _float(u["half_min"], f"{f}: utilization.half_min", 0.0, 1.0))
    if utilization.half_min > utilization.full_min:
        raise ConfigError(f"{f}: utilization: half_min exceeds full_min")
    c = _mapping(raw["circuit"], f"{f}: circuit",
                 {"v_read", "modulator_i_max", "current_scale", "stream_encoding"})
    encoding = None if c["stream_encoding"] == TODO else c["stream_encoding"]
    if encoding is not None and encoding not in STREAM_ENCODINGS:
        raise ConfigError(f"{f}: circuit.stream_encoding: {encoding!r} is not one of "
                          f"{list(STREAM_ENCODINGS)} (or TODO)")
    circuit = CircuitConfig(
        v_read=_todo_float(c["v_read"], f"{f}: circuit.v_read"),
        modulator_i_max=_todo_float(c["modulator_i_max"], f"{f}: circuit.modulator_i_max"),
        current_scale=_todo_float(c["current_scale"], f"{f}: circuit.current_scale"),
        stream_encoding=encoding)
    return HardwareConfig(tile, fabric, schemes, bias_row, hw_effects, seeds, tolerance,
                          bias_applied_at=bias["applied_at"],
                          bias_split_layers=bias["split_layers"],
                          device=DeviceConfig(float(ratio), g_lrs, g_hrs),
                          circuit=circuit, utilization=utilization)


def _load_hw_effects(raw: Any, w: str) -> HwEffectsConfig:
    effects = {"b_out", "sigma", "b_w", "b_in"}
    raw = _mapping(raw, w, {"defaults", "sweep_values", "clip", "mse_search", "input_clip", "noise",
                              "weight_range", "b_w_levels_B", "eval_noise_instances",
                              "weight_equalization"})
    d = _mapping(raw["defaults"], f"{w}.defaults", effects)
    sv = _mapping(raw["sweep_values"], f"{w}.sweep_values", effects)

    def value(name: str, v: Any, where: str) -> int | float:
        return _float(v, where, 0.0, 1.0) if name == "sigma" else _int(v, where)

    defaults = {k: value(k, d[k], f"{w}.defaults.{k}") for k in sorted(effects)}
    sweeps = {
        k: tuple(value(k, v, f"{w}.sweep_values.{k}")
                 for v in _list(sv[k], f"{w}.sweep_values.{k}"))
        for k in sorted(effects)
    }
    for k in sorted(effects):
        if defaults[k] not in sweeps[k]:
            raise ConfigError(
                f"{w}.defaults.{k}: {defaults[k]!r} is not in sweep_values.{k} {list(sweeps[k])}"
            )
    clip = _mapping(raw["clip"], f"{w}.clip", {"per_layer", "ema_momentum", "percentile", "mode",
                                               "calibration_batches", "calibration_batch_size"})
    if clip["mode"] not in CLIP_MODES:
        raise ConfigError(f"{w}.clip.mode: {clip['mode']!r} is not one of {list(CLIP_MODES)}")
    ms = _mapping(raw["mse_search"], f"{w}.mse_search", {"points", "min_fraction"})
    mse_search = MseSearchConfig(
        _int(ms["points"], f"{w}.mse_search.points", minimum=2),
        _float(ms["min_fraction"], f"{w}.mse_search.min_fraction", 0.0, 1.0))
    if not 0.0 < mse_search.min_fraction < 1.0:
        raise ConfigError(f"{w}.mse_search.min_fraction: must be strictly between 0 and 1")
    momentum = _float(clip["ema_momentum"], f"{w}.clip.ema_momentum", 0.0, 1.0)
    if momentum in (0.0, 1.0):
        raise ConfigError(f"{w}.clip.ema_momentum: must be strictly between 0 and 1")
    percentile = _float(clip["percentile"], f"{w}.clip.percentile", 50.0, 100.0)
    ic = _mapping(raw["input_clip"], f"{w}.input_clip", {"mode", "percentile"})
    if ic["mode"] not in INPUT_CLIP_MODES:
        raise ConfigError(f"{w}.input_clip.mode: {ic['mode']!r} is not one of "
                          f"{list(INPUT_CLIP_MODES)}")
    wr = _mapping(raw["weight_range"], f"{w}.weight_range", {"mode", "percentile"})
    if wr["mode"] not in WEIGHT_RANGE_MODES:
        raise ConfigError(f"{w}.weight_range.mode: {wr['mode']!r} is not one of "
                          f"{list(WEIGHT_RANGE_MODES)}")
    if raw["b_w_levels_B"] not in B_LEVEL_MODES:
        raise ConfigError(f"{w}.b_w_levels_B: {raw['b_w_levels_B']!r} is not one of "
                          f"{list(B_LEVEL_MODES)}")
    if raw["weight_equalization"] not in WEIGHT_EQUALIZATION_MODES:
        raise ConfigError(f"{w}.weight_equalization: {raw['weight_equalization']!r} is not one "
                          f"of {list(WEIGHT_EQUALIZATION_MODES)}")
    noise = _mapping(raw["noise"], f"{w}.noise", {"clamp", "eval_seed_base"})
    if noise["clamp"] != "nonnegative":
        raise ConfigError(f"{w}.noise.clamp: only 'nonnegative' is implemented")
    return HwEffectsConfig(
        defaults=HwEffectValues(**defaults),  # type: ignore[arg-type]
        sweep_values=HwSweepValues(**sweeps),  # type: ignore[arg-type]
        clip=ClipConfig(_bool(clip["per_layer"], f"{w}.clip.per_layer"), momentum, percentile,
                        clip["mode"],
                        _int(clip["calibration_batches"], f"{w}.clip.calibration_batches"),
                        _int(clip["calibration_batch_size"],
                             f"{w}.clip.calibration_batch_size")),
        mse_search=mse_search,
        input_clip=InputClipConfig(
            ic["mode"], _float(ic["percentile"], f"{w}.input_clip.percentile", 50.0, 100.0)),
        noise=NoiseConfig(noise["clamp"],
                          _int(noise["eval_seed_base"], f"{w}.noise.eval_seed_base", minimum=0)),
        weight_range=WeightRangeConfig(
            wr["mode"], _float(wr["percentile"], f"{w}.weight_range.percentile", 50.0, 100.0)),
        b_w_levels_b=raw["b_w_levels_B"],
        weight_equalization=raw["weight_equalization"],
        eval_noise_instances=_int(raw["eval_noise_instances"], f"{w}.eval_noise_instances"),
    )


def load_model_roles(path: Path | str = MODEL_ROLES_PATH) -> dict[str, tuple[str, str | None]]:
    """Load ``model_roles.yaml`` as ``{model: (role, reason)}``.

    Raises ``ConfigError`` if a model is listed under both roles.
    """
    path = Path(path)
    f = path.name
    raw = _mapping(_read_yaml(path), f, {"reference_only", "candidates"})
    roles: dict[str, tuple[str, str | None]] = {}
    reference = _mapping(raw["reference_only"], f"{f}: reference_only", set(),
                         set(raw["reference_only"]) if isinstance(raw["reference_only"], dict)
                         else set())
    for name, reason in reference.items():
        roles[_str(name, f"{f}: reference_only")] = (
            ROLE_REFERENCE_ONLY, _str(reason, f"{f}: reference_only.{name}"))
    for name in _list(raw["candidates"], f"{f}: candidates"):
        name = _str(name, f"{f}: candidates")
        if name in roles:
            raise ConfigError(f"{f}: model {name!r} has more than one role")
        roles[name] = (ROLE_CANDIDATE, None)
    return roles


@dataclass(frozen=True)
class HostOp:
    """One host-side step of a workload (``configs/workloads.yaml``)."""

    op: str
    params: tuple[tuple[str, int], ...]

    def __getitem__(self, key: str) -> int:
        return dict(self.params)[key]

    def describe(self) -> str:
        """One line for the routing report."""
        if self.op == "flatten":
            return (f"flatten {self['frames']} frames × {self['coefficients']} coefficients "
                    f"→ {self['frames'] * self['coefficients']} inputs")
        if self.op == "window":
            return (f"window: {self['window_frames']} frames × {self['coefficients']} "
                    f"coefficients, stride {self['stride_frames']} frames → {n_windows(self)} "
                    f"windows of {self['window_frames'] * self['coefficients']} inputs "
                    f"(from {self['frames']} frames)")
        return f"average over {self['windows']} windows"


def n_windows(op: HostOp) -> int:
    """Number of windows a ``window`` host op makes."""
    return (op["frames"] - op["window_frames"]) // op["stride_frames"] + 1


@dataclass(frozen=True)
class WorkloadSpec:
    """Host-side steps of one model and its chip passes per inference."""

    name: str
    passes_per_inference: int
    host_ops: tuple[HostOp, ...]

    @property
    def window(self) -> HostOp | None:
        """The ``window`` op, if the workload has one."""
        return next((o for o in self.host_ops if o.op == "window"), None)

    def host_notes(self) -> tuple[str, ...]:
        """The host steps as report lines."""
        return tuple(o.describe() for o in self.host_ops)


def load_workloads(models: dict[str, ModelSpec] | None = None,
                   path: Path | str = WORKLOADS_PATH) -> dict[str, WorkloadSpec]:
    """Load and validate ``workloads.yaml``.

    With ``models``, every workload must name a model and its input size must
    equal the first layer's ``n_in``. A ``window`` op needs a matching
    ``average`` op, and ``passes_per_inference`` must equal the window count
    (1 without windows).
    """
    path = Path(path)
    f = path.name
    raw = _mapping(_read_yaml(path), f, {"workloads"})["workloads"]
    if not isinstance(raw, dict):
        raise ConfigError(f"{f}: workloads: expected a mapping, got {raw!r}")
    out: dict[str, WorkloadSpec] = {}
    for name, entry in raw.items():
        w = f"{f}: workloads.{name}"
        entry = _mapping(entry, w, {"passes_per_inference", "host_ops"})
        ops = []
        for i, item in enumerate(_list(entry["host_ops"], f"{w}.host_ops")):
            wi = f"{w}.host_ops[{i}]"
            if not isinstance(item, dict) or item.get("op") not in HOST_OPS:
                raise ConfigError(f"{wi}: op must be one of {sorted(HOST_OPS)}, got {item!r}")
            item = _mapping(item, wi, {"op"} | HOST_OPS[item["op"]])
            ops.append(HostOp(item["op"], tuple(
                (k, _int(item[k], f"{wi}.{k}")) for k in sorted(HOST_OPS[item["op"]]))))
        spec = WorkloadSpec(str(name), _int(entry["passes_per_inference"],
                                            f"{w}.passes_per_inference"), tuple(ops))
        kinds = [o.op for o in ops]
        if kinds not in (["flatten"], ["window", "average"]):
            raise ConfigError(f"{w}.host_ops: expected [flatten] or [window, average], got {kinds}")
        window = spec.window
        if window is None:
            passes, n_in = 1, ops[0]["frames"] * ops[0]["coefficients"]
        else:
            if window["window_frames"] > window["frames"]:
                raise ConfigError(f"{w}: window_frames exceeds frames")
            passes, n_in = n_windows(window), window["window_frames"] * window["coefficients"]
            if ops[1]["windows"] != passes:
                raise ConfigError(f"{w}: average.windows is {ops[1]['windows']}, the window op "
                                  f"makes {passes} windows")
        if spec.passes_per_inference != passes:
            raise ConfigError(f"{w}: passes_per_inference is {spec.passes_per_inference}, the "
                              f"host ops give {passes}")
        if models is not None:
            if name not in models:
                raise ConfigError(f"{w}: unknown model; models.yaml has {sorted(models)}")
            if models[name].layers[0].n_in != n_in:
                raise ConfigError(f"{w}: the host ops give {n_in} inputs per pass, "
                                  f"{name}.{models[name].layers[0].name} has n_in "
                                  f"{models[name].layers[0].n_in}")
        out[spec.name] = spec
    return out


def load_models(
    hardware: HardwareConfig,
    path: Path | str = MODELS_PATH,
    roles_path: Path | str = MODEL_ROLES_PATH,
) -> dict[str, ModelSpec]:
    """Load and validate ``models.yaml`` and attach each model's role.

    Raises ``ConfigError`` if the tile size differs from ``hardware`` or if a
    model does not have exactly one role in ``model_roles.yaml``.
    """
    path = Path(path)
    f = path.name
    raw = _mapping(_read_yaml(path), f, {"tile_rows", "tile_cols", "models"})
    for key, expected in (("tile_rows", hardware.tile.rows), ("tile_cols", hardware.tile.cols)):
        if _int(raw[key], f"{f}: {key}") != expected:
            raise ConfigError(
                f"{f}: {key} = {raw[key]} differs from hardware.yaml ({expected}); "
                "hardware.yaml is authoritative"
            )
    if not isinstance(raw["models"], dict) or not raw["models"]:
        raise ConfigError(f"{f}: models: expected a non-empty mapping")

    roles = load_model_roles(roles_path)
    roles_file = Path(roles_path).name
    without_role = set(raw["models"]) - set(roles)
    not_a_model = set(roles) - set(raw["models"])
    if without_role:
        raise ConfigError(f"{roles_file}: no role for model(s) {sorted(without_role)}")
    if not_a_model:
        raise ConfigError(f"{roles_file}: role given for unknown model(s) {sorted(not_a_model)}")

    scheme_keys = set(hardware.schemes)
    models: dict[str, ModelSpec] = {}
    for name, m in raw["models"].items():
        w = f"{f}: models.{name}"
        m = _mapping(m, w, {"description", "weights", "expected_tiles", "layers"})
        totals = _mapping(m["expected_tiles"], f"{w}.expected_tiles", scheme_keys)
        layers = tuple(
            _load_layer(layer, f"{w}.layers[{i}]", scheme_keys)
            for i, layer in enumerate(_list(m["layers"], f"{w}.layers"))
        )
        names = [layer.name for layer in layers]
        if len(set(names)) != len(names):
            raise ConfigError(f"{w}.layers: duplicate layer names")
        role, reason = roles[name]
        models[name] = ModelSpec(
            name=name,
            description=_str(m["description"], f"{w}.description"),
            weights=_int(m["weights"], f"{w}.weights"),
            expected_tiles={k: _int(v, f"{w}.expected_tiles.{k}") for k, v in totals.items()},
            layers=layers,
            role=role,
            role_reason=reason,
        )
    return models


def _load_layer(raw: Any, w: str, scheme_keys: set[str]) -> LayerSpec:
    if not isinstance(raw, dict):
        raise ConfigError(f"{w}: expected a mapping, got {raw!r}")
    layer_type = raw.get("type", "dense")
    if layer_type not in LAYER_TYPES:
        raise ConfigError(f"{w}.type: {layer_type!r} is not one of {list(LAYER_TYPES)}")
    expected_keys = {f"expected_{k}" for k in scheme_keys}
    if layer_type == "depthwise":
        dims = {"channels", "rows_per_channel"}
        required = {"name", "positions"} | dims | expected_keys
        optional = {"type", "act"}
        expected_optional = {"channels_per_tile"}
    else:
        dims = {"n_in", "n_out"}
        required = {"name"} | dims | expected_keys
        if layer_type == "conv_im2col":
            required |= {"positions"}
        optional = {"type", "act", "positions"}
        expected_optional = {"r", "c"}
    raw = _mapping(raw, w, required, optional)
    act = raw.get("act")
    if act is not None and act not in ACTIVATIONS:
        raise ConfigError(f"{w}.act: {act!r} is not one of {list(ACTIVATIONS)}")
    expected = {}
    for key in sorted(scheme_keys):
        ew = f"{w}.expected_{key}"
        e = _mapping(raw[f"expected_{key}"], ew, {"tiles"}, expected_optional)
        expected[key] = ExpectedTiles(**{k: _int(v, f"{ew}.{k}") for k, v in e.items()})
    return LayerSpec(
        name=_str(raw["name"], f"{w}.name"),
        type=layer_type,
        act=act,
        positions=_int(raw.get("positions", 1), f"{w}.positions"),
        expected=expected,
        **{k: _int(raw[k], f"{w}.{k}") for k in sorted(dims)},
    )
