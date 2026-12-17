"""Declarative experiment configuration and machine profiles.

Two files describe a run, and the split between them is the point:

  a *site config*      what the experiment is - geometry, sources, model
                       settings, statistics. Portable, version-controlled,
                       identical on every machine.

  a *machine profile*  where things live on one particular computer -
                       hindcast directories, output root, parallelism. Never
                       committed as part of an experiment's definition.

The same site config therefore runs on a desktop and on an HPC cluster by
swapping ``--profile``. Nothing in a site config may be an absolute path.

Paths inside a site config are resolved relative to the directory containing
that config, so a site and its geometry files move as a unit.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field, asdict
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Sequence

import yaml

__all__ = [
    "ConfigError",
    "ReleasePoints",
    "Source",
    "Model",
    "Chunking",
    "StatsSpec",
    "StatsGrid",
    "SiteConfig",
    "HindcastSource",
    "MachineProfile",
]

# Headroom on the derived particle buffer (`model.particle_buffer_margin`). The
# estimate of the peak buffer occupancy is accurate to a few tenths of a percent,
# so this is slack for the Poisson scatter and for release schedules that do not
# divide evenly into the run.
_BUFFER_MARGIN = 1.05

# OceanTracker keeps dead particles in its buffer until they make up at least a
# quarter of it *and* number more than `min_dead_to_remove` (100,000 by default),
# then compacts it (ParticleGroupManager.remove_dead_particles_from_memory). So
# the buffer has to hold the live particles plus up to a third as many dead ones.
# A buffer sized on the live count alone is outgrown, and OceanTracker then
# reallocates it at twice the size, holding old and new at once while it copies.
_OT_DEAD_FRACTION_REMOVED = 0.25
_OT_MIN_DEAD_TO_REMOVE = 100_000

# Metres per degree of latitude, OceanTracker's own figure
# (util/cord_transforms.get_degrees_per_meter). A stats grid given in metres is
# converted to degrees with it, so that OceanTracker's cell_area for the grid
# comes back as the cell size that was asked for.
_M_PER_DEG_LAT = 111_000.0


class ConfigError(ValueError):
    """A configuration file is missing something, or says something impossible."""


# --------------------------------------------------------------------------
# small validation helpers - the error text is the user interface here
# --------------------------------------------------------------------------

def _require(mapping: dict, key: str, where: str) -> Any:
    if key not in mapping:
        known = ", ".join(sorted(mapping)) or "(nothing)"
        raise ConfigError(f"{where}: missing required key {key!r}. Got: {known}")
    return mapping[key]


def _check_unknown(mapping: dict, allowed: Sequence[str], where: str) -> None:
    extra = set(mapping) - set(allowed)
    if extra:
        raise ConfigError(
            f"{where}: unknown key(s) {', '.join(sorted(extra))}. "
            f"Allowed: {', '.join(sorted(allowed))}"
        )


def _pair(value: Any, where: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{where}: expected a two-element list, got {value!r}")
    return (float(value[0]), float(value[1]))


def _positive(value: Any, where: str) -> float:
    v = float(value)
    if v <= 0:
        raise ConfigError(f"{where}: must be > 0, got {v}")
    return v


def _opt_non_negative(value: Any, where: str) -> float | None:
    """`None` stays `None` (meaning: leave it to OceanTracker); anything else
    must be a number >= 0."""
    if value is None:
        return None
    v = float(value)
    if v < 0:
        raise ConfigError(f"{where}: must be >= 0, got {v}")
    return v


def _opt_bool(value: Any, where: str) -> bool | None:
    """`None` stays `None`; anything else must be a real YAML boolean, so that a
    quoted "false" is not silently read as true."""
    if value is None or isinstance(value, bool):
        return value
    raise ConfigError(f"{where}: must be true or false, got {value!r}")


# --------------------------------------------------------------------------
# site config sections
# --------------------------------------------------------------------------

def _domain_path(raw: Any, base: Path) -> Path:
    """The site's `domain:` - the model-area polygon, as a path beside the config.

    It is a bare path rather than a section because it is the only thing left in
    it: the mesh moved to the hindcast, and everything else about where sources
    may go (`depth_range`, `min_flooded_fraction`) belongs to `release_points`,
    which is what actually applies it.
    """
    if isinstance(raw, dict):
        if "grid" in raw:
            raise ConfigError(
                "domain.grid is no longer part of a site config. The mesh is a property "
                "of the hindcast, not of the experiment: it is derived from the hindcast "
                "by `edna mesh` and cached per machine. Delete the key - `hindcast:` "
                "already says which mesh applies."
            )
        inner = raw.get("polygon", "<polygon>.csv")
        raise ConfigError(
            f"domain: expected the polygon path directly, got a mapping. The section "
            f"held nothing else once the mesh moved to the hindcast, so it collapsed to "
            f"one line. Write:\n  domain: {inner}"
        )
    return _resolve(raw, base, "domain")


def _isotime(value: Any, where: str) -> str:
    """An ISO-8601 datetime, validated at parse time rather than by OceanTracker
    hours into a run. Returned as text, which is what the params want."""
    from datetime import datetime

    text = str(value)
    try:
        datetime.fromisoformat(text)
    except ValueError:
        raise ConfigError(
            f"{where}: expected an ISO-8601 datetime such as '2018-01-02T00:00:00', "
            f"got {text!r}"
        ) from None
    return text


def _hindcast_name(raw: Any) -> str:
    """The site config's `hindcast:` - a logical name the profile resolves."""
    if isinstance(raw, dict):
        raise ConfigError(
            "hindcast: expected a logical hindcast name, got a mapping. `file_mask` moved "
            "to the machine profile, because how a hindcast's files are named is a "
            "property of the copy on this machine rather than of the experiment. Write:\n"
            f"  hindcast: {raw.get('name', '<name>')}\n"
            "and put input_dir / file_mask under `hindcasts:` in your profile."
        )
    name = str(raw)
    if "/" in name or name.endswith(".nc"):
        raise ConfigError(
            f"hindcast: expected a logical name the machine profile resolves "
            f"(e.g. `hauraki_gulf`), not a path - got {name!r}."
        )
    return name


@dataclass(frozen=True)
class ReleasePoints:
    """How the eDNA source locations are chosen (Lloyd relaxation)."""

    n: int
    depth_range: tuple[float, float]
    seed: int = 42
    min_flooded_fraction: float | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "ReleasePoints":
        where = "release_points"
        _check_unknown(d, ["n", "depth_range", "seed", "min_flooded_fraction"], where)
        n = int(_require(d, "n", where))
        if n < 1:
            raise ConfigError(f"{where}.n: must be >= 1, got {n}")
        lo, hi = _pair(_require(d, "depth_range", where), f"{where}.depth_range")
        if lo >= hi:
            raise ConfigError(f"{where}.depth_range: need min < max, got [{lo}, {hi}]")
        mff = d.get("min_flooded_fraction")
        if mff is not None and not 0.0 < float(mff) <= 1.0:
            raise ConfigError(
                f"{where}.min_flooded_fraction: must be in (0, 1], got {mff}. "
                "1.0 keeps only cells that are never dry."
            )
        return cls(n=n, depth_range=(lo, hi), seed=int(d.get("seed", 42)),
                   min_flooded_fraction=None if mff is None else float(mff))


@dataclass(frozen=True)
class Source:
    """What one eDNA source is: shedding rate and how it is discretised."""

    shedding_rate_per_hour: float
    copies_per_particle: float
    release_at_bottom: bool = True
    release_offset_from_surface_or_bottom: float = 1.0
    max_cycles_to_find_release_points: int = 10

    @classmethod
    def from_dict(cls, d: dict) -> "Source":
        where = "source"
        allowed = ["shedding_rate_per_hour", "copies_per_particle", "release_at_bottom",
                   "release_offset_from_surface_or_bottom", "max_cycles_to_find_release_points"]
        _check_unknown(d, allowed, where)
        return cls(
            shedding_rate_per_hour=_positive(_require(d, "shedding_rate_per_hour", where),
                                             f"{where}.shedding_rate_per_hour"),
            copies_per_particle=_positive(_require(d, "copies_per_particle", where),
                                          f"{where}.copies_per_particle"),
            release_at_bottom=bool(d.get("release_at_bottom", True)),
            release_offset_from_surface_or_bottom=float(
                d.get("release_offset_from_surface_or_bottom", 1.0)),
            max_cycles_to_find_release_points=int(d.get("max_cycles_to_find_release_points", 10)),
        )

    def particles_per_release(self, time_step: float) -> int:
        """Particles released per pulse, one pulse every `time_step` seconds.

        A particle stands for `copies_per_particle` eDNA copies, so the pulse
        size is the shedding rate expressed in particles over one time step.
        Raises if that rounds below one particle, which would silently model a
        source that sheds nothing.
        """
        per_second = (self.shedding_rate_per_hour / 3600.0) / self.copies_per_particle
        per_release = per_second * time_step
        if per_release < 1:
            raise ConfigError(
                f"source: particles_per_release = {per_release:.4g} < 1. "
                f"Lower copies_per_particle (now {self.copies_per_particle:g}), raise "
                f"shedding_rate_per_hour (now {self.shedding_rate_per_hour:g}), or raise "
                f"model.time_step (now {time_step:g} s)."
            )
        return int(per_release)


@dataclass(frozen=True)
class Model:
    """OceanTracker run settings that are not about statistics.

    How many threads a run uses is not here: it depends on the machine, not on
    the experiment, and does not change the result, so it is the machine
    profile's `processors`.
    """

    time_step: float
    duration_hours: float
    critical_friction_velocity: float
    # The eDNA decay, given as exactly one of a half-life or a rate (see
    # `decay_rate`). Whichever is unset is None and stays out of the fingerprint.
    edna_half_life_hours: float | None = None
    decay_rate_per_hour: float | None = None
    # How eDNA decays (see `DECAY_MODES`). Always part of the fingerprint: the
    # two modes compute different things from the same inputs.
    decay_mode: str = "copies"
    # when the releases begin; unset means the start of the hindcast files
    start: str | None = None
    output_time_interval: float = 3600.0
    particle_buffer_per_release_group: int | None = None
    # headroom on the derived particle buffer; None means _BUFFER_MARGIN
    particle_buffer_margin: float | None = None
    time_buffer_size: int = 25
    screen_output_time_interval: float = 3600.0
    write_tracks: bool = False
    tracks_writer_skip_properties: tuple[str, ...] = ()
    # Keep OceanTracker's grid file (grid000.nc, ~27 MB for the Hauraki Gulf) in
    # every chunk directory. Off, a finished chunk's copy is replaced by a link to
    # one shared copy in the run directory (see pipeline.share_grid_file).
    grid_file_per_chunk: bool = False
    # total water depth (m) below which a node counts as dry. None leaves it to
    # OceanTracker (0.25 m). It is used where a hindcast has no wet/dry flag of
    # its own (e.g. SHYFEM), both by the model and by the release-point
    # flooded-fraction mask, so the two agree on what "dry" means.
    minimum_total_water_depth: float | None = None
    # Dispersion (OceanTracker's random walk). Each is passed on only when set,
    # so unset means OceanTracker's own default, never zero.
    #   A_H: horizontal eddy diffusivity, m^2/s (OceanTracker: 0.1).
    #   A_V: constant vertical eddy diffusivity, m^2/s (OceanTracker: 0.01). Used
    #        for vertical dispersion unless use_A_Z_profile is on, and *always*
    #        for the resuspension jump height.
    #   use_A_Z_profile: use the hindcast's vertical diffusivity profile (SCHISM
    #        `diffusivity`) for vertical dispersion (OceanTracker: false). If the
    #        hindcast has no such variable OceanTracker falls back to A_V.
    A_H: float | None = None
    A_V: float | None = None
    use_A_Z_profile: bool | None = None
    # Runge-Kutta order of the advection solver, 1, 2 or 4. Unset is
    # OceanTracker's default, which changed from 4 to 2 in 0.5.3.12, so set it
    # in any config whose results must not depend on the installed version.
    RK_order: int | None = None

    RK_ORDERS: ClassVar[tuple[int, ...]] = (1, 2, 4)
    #: "copies": each particle carries `copies_per_particle` DNA copies, each
    #:     copy decays independently (OceanTracker's `BinomialDecay`), and the
    #:     particle dies with its last copy. The statistics sum the copies.
    #: "particles": a particle is one indivisible packet of copies that decays
    #:     as a whole (`CullRate`). The statistics count particles. This is what
    #:     the legacy paper runs did. At copies_per_particle = 1 the two are the
    #:     same process.
    DECAY_MODES: ClassVar[tuple[str, ...]] = ("copies", "particles")
    #: optional settings that are left out of the fingerprint while unset (None),
    #: so adding one does not change the identity of existing experiments
    UNSET_NOT_FINGERPRINTED: ClassVar[tuple[str, ...]] = (
        "edna_half_life_hours", "decay_rate_per_hour",
        "minimum_total_water_depth", "A_H", "A_V", "use_A_Z_profile", "RK_order")
    #: settings that never enter the fingerprint: they change how much memory or
    #: disk a run takes, or what it writes besides the statistics, not what it
    #: computes
    NOT_FINGERPRINTED: ClassVar[tuple[str, ...]] = (
        "particle_buffer_per_release_group", "particle_buffer_margin", "time_buffer_size",
        "screen_output_time_interval", "write_tracks", "tracks_writer_skip_properties",
        "grid_file_per_chunk")
    #: keys that used to be valid here, with where they went
    RETIRED: ClassVar[dict[str, str]] = {
        "processors": "threads per run depend on the machine rather than the experiment, "
                      "and do not change the result, so they moved to the machine "
                      "profile as `processors:` (beside `local.n_parallel_jobs`)",
    }

    @classmethod
    def from_dict(cls, d: dict) -> "Model":
        where = "model"
        retired = [k for k in cls.RETIRED if k in d]
        if retired:
            detail = "; ".join(f"`{k}`: {cls.RETIRED[k]}" for k in retired)
            raise ConfigError(f"{where}: {', '.join(map(repr, retired))} no longer "
                              f"belong(s) in a site config. {detail}. Delete it here.")
        allowed = ["time_step", "duration_hours", "edna_half_life_hours",
                   "decay_rate_per_hour", "decay_mode", "start",
                   "critical_friction_velocity", "output_time_interval",
                   "particle_buffer_per_release_group", "particle_buffer_margin",
                   "time_buffer_size", "screen_output_time_interval", "write_tracks",
                   "tracks_writer_skip_properties", "grid_file_per_chunk",
                   "minimum_total_water_depth", "A_H", "A_V", "use_A_Z_profile", "RK_order"]
        _check_unknown(d, allowed, where)
        rk = d.get("RK_order")
        if rk is not None and (isinstance(rk, bool) or rk not in cls.RK_ORDERS):
            raise ConfigError(f"{where}.RK_order: must be one of "
                              f"{', '.join(map(str, cls.RK_ORDERS))}, got {rk!r}")
        decay_mode = str(d.get("decay_mode", "copies"))
        if decay_mode not in cls.DECAY_MODES:
            raise ConfigError(f"{where}.decay_mode: must be one of "
                              f"{', '.join(cls.DECAY_MODES)}, got {decay_mode!r}")
        half_life, rate = d.get("edna_half_life_hours"), d.get("decay_rate_per_hour")
        if (half_life is None) == (rate is None):
            raise ConfigError(
                f"{where}: set exactly one of edna_half_life_hours and decay_rate_per_hour "
                f"(rate = ln(2) / half-life), got "
                + ("neither" if half_life is None else "both"))
        margin = d.get("particle_buffer_margin")
        if margin is not None and float(margin) < 1:
            raise ConfigError(f"{where}.particle_buffer_margin: must be >= 1, got {margin}. "
                              "It multiplies the expected peak number of particles in "
                              "the buffer.")
        return cls(
            time_step=_positive(_require(d, "time_step", where), f"{where}.time_step"),
            duration_hours=_positive(_require(d, "duration_hours", where), f"{where}.duration_hours"),
            edna_half_life_hours=(None if half_life is None else
                                  _positive(half_life, f"{where}.edna_half_life_hours")),
            decay_rate_per_hour=(None if rate is None else
                                 _positive(rate, f"{where}.decay_rate_per_hour")),
            decay_mode=decay_mode,
            start=(None if d.get("start") is None
                   else _isotime(d["start"], f"{where}.start")),
            critical_friction_velocity=float(_require(d, "critical_friction_velocity", where)),
            output_time_interval=float(d.get("output_time_interval", 3600.0)),
            particle_buffer_per_release_group=(
                None if d.get("particle_buffer_per_release_group") is None
                else _positive(d["particle_buffer_per_release_group"],
                               "model.particle_buffer_per_release_group")),
            particle_buffer_margin=None if margin is None else float(margin),
            time_buffer_size=int(d.get("time_buffer_size", 25)),
            screen_output_time_interval=float(d.get("screen_output_time_interval", 3600.0)),
            write_tracks=bool(d.get("write_tracks", False)),
            tracks_writer_skip_properties=tuple(d.get("tracks_writer_skip_properties", ()) or ()),
            grid_file_per_chunk=bool(_opt_bool(d.get("grid_file_per_chunk"),
                                               f"{where}.grid_file_per_chunk")),
            minimum_total_water_depth=_opt_non_negative(
                d.get("minimum_total_water_depth"), f"{where}.minimum_total_water_depth"),
            A_H=_opt_non_negative(d.get("A_H"), f"{where}.A_H"),
            A_V=_opt_non_negative(d.get("A_V"), f"{where}.A_V"),
            use_A_Z_profile=_opt_bool(d.get("use_A_Z_profile"), f"{where}.use_A_Z_profile"),
            RK_order=None if rk is None else int(rk),
        )

    @property
    def decay_rate(self) -> float:
        """The eDNA decay rate in 1/s, from whichever of half-life or rate is set."""
        if self.decay_rate_per_hour is not None:
            return self.decay_rate_per_hour / 3600.0
        return math.log(2.0) / (self.edna_half_life_hours * 3600.0)

    @property
    def half_life_hours(self) -> float:
        """The eDNA half-life in hours, from whichever of half-life or rate is set."""
        return math.log(2.0) / (self.decay_rate * 3600.0)


@dataclass(frozen=True)
class Chunking:
    """How the release points are split across jobs."""

    release_groups_per_chunk: int = 1

    @classmethod
    def from_dict(cls, d: dict) -> "Chunking":
        where = "chunking"
        _check_unknown(d, ["release_groups_per_chunk"], where)
        n = int(d.get("release_groups_per_chunk", 1))
        if n < 1:
            raise ConfigError(f"{where}.release_groups_per_chunk: must be >= 1, got {n}")
        return cls(release_groups_per_chunk=n)


def _looks_geographic(x_min: float, y_min: float, x_max: float, y_max: float) -> bool:
    """Whether coordinates are lon/lat rather than metres. The same test
    OceanTracker applies to a hindcast, in spirit: a metre grid of a real model
    domain does not fit inside [-180, 360] x [-90, 90]."""
    return -180.0 <= x_min and x_max <= 360.0 and -90.0 <= y_min and y_max <= 90.0


@dataclass(frozen=True)
class StatsGrid:
    """The horizontal grid of one statistic, as OceanTracker is told it.

    `center` and `span` are in the hindcast's own coordinates: degrees for a
    lon/lat hindcast, metres otherwise. OceanTracker splits `span` into `cols` x
    `rows` equal cells around `center`.
    """

    center: tuple[float, float]
    rows: int
    cols: int
    span: tuple[float, float]
    geographic: bool

    @property
    def cell_size_m(self) -> tuple[float, float]:
        """Cell width and height in metres, at the grid's centre latitude for a
        lon/lat grid (OceanTracker's own conversion, so this is what its
        `cell_area` reports there)."""
        dx, dy = self.span[0] / self.cols, self.span[1] / self.rows
        if not self.geographic:
            return dx, dy
        return (dx * _M_PER_DEG_LAT * math.cos(math.radians(self.center[1])),
                dy * _M_PER_DEG_LAT)


@dataclass(frozen=True)
class StatsSpec:
    """One gridded-statistics product.

    `kind` is "gridded_2d" or "gridded_3d". The vertical settings are only
    meaningful for 3D; the particle filters (`near_seasurface`, `near_seabed`,
    `z_min`/`z_max`) are only accepted for 2D, which is how a 2D stat expresses
    a tow window - see docs/2d-stats-assessment.md.

    The horizontal grid is given one of two ways:

    * in the hindcast's own units (degrees for a lon/lat hindcast):
      `grid_center`, `rows`, `cols` and `span`;
    * in metres: `cell_size_m` square cells covering `extent` (the site's
      domain polygon, or an explicit [x_min, y_min, x_max, y_max]) widened by
      `extent_buffer_m` on every side. See `grid`.

    The fields of the form not used are None, and stay out of the fingerprint.

    `extra` is an escape hatch passed straight through to OceanTracker for
    parameters this schema does not model.
    """

    name: str
    kind: str
    grid_center: tuple[float, float] | None = None
    rows: int | None = None
    cols: int | None = None
    span: tuple[float, float] | None = None
    cell_size_m: float | None = None
    extent: str | tuple[float, float, float, float] | None = None
    extent_buffer_m: float | None = None
    start: str | None = None
    end: str | None = None
    status_list: tuple[str, ...] = ("moving",)
    water_depth_min: float | None = None
    water_depth_max: float | None = None
    write_connectivity: bool = False
    release_group_centered_grids: bool = False
    # 3D only
    layers: int | None = None
    z_min: float | None = None
    z_max: float | None = None
    vertical_range_measured_relative_to: str | None = None
    # 2D only - tow windows
    near_seasurface: float | None = None
    near_seabed: float | None = None
    z_range: tuple[float, float] | None = None
    extra: dict = field(default_factory=dict)

    KINDS = ("gridded_2d", "gridded_3d")
    VERTICAL_MODES = ("geoid", "surface", "bottom")
    NATIVE_GRID_KEYS: ClassVar[tuple[str, ...]] = ("grid_center", "rows", "cols", "span")
    METRIC_GRID_KEYS: ClassVar[tuple[str, ...]] = ("cell_size_m", "extent", "extent_buffer_m")
    #: dropped from the fingerprint while None: whichever grid form is not used
    UNSET_NOT_FINGERPRINTED: ClassVar[tuple[str, ...]] = NATIVE_GRID_KEYS + METRIC_GRID_KEYS

    @classmethod
    def from_dict(cls, d: dict, index: int) -> "StatsSpec":
        where = f"stats[{index}]"
        allowed = ["name", "kind", *cls.NATIVE_GRID_KEYS, *cls.METRIC_GRID_KEYS,
                   "start", "end",
                   "status_list", "water_depth_min", "water_depth_max", "write_connectivity",
                   "release_group_centered_grids", "layers", "z_min", "z_max",
                   "vertical_range_measured_relative_to", "near_seasurface", "near_seabed",
                   "z_range", "extra"]
        _check_unknown(d, allowed, where)

        name = str(_require(d, "name", where))
        kind = str(_require(d, "kind", where))
        if kind not in cls.KINDS:
            raise ConfigError(f"{where}.kind: must be one of {', '.join(cls.KINDS)}, got {kind!r}")
        grid = cls._grid_from_dict(d, where)

        three_d_only = ["layers", "z_min", "z_max", "vertical_range_measured_relative_to"]
        two_d_only = ["near_seasurface", "near_seabed", "z_range"]
        wrong = [k for k in (two_d_only if kind == "gridded_3d" else three_d_only) if d.get(k) is not None]
        if wrong:
            other = "gridded_2d" if kind == "gridded_3d" else "gridded_3d"
            raise ConfigError(
                f"{where}: {', '.join(wrong)} only apply to {other}, but kind is {kind!r}."
            )

        if kind == "gridded_3d":
            for k in ("layers", "z_min", "z_max"):
                _require(d, k, where)
            mode = d.get("vertical_range_measured_relative_to")
            if mode is None:
                raise ConfigError(
                    f"{where}: gridded_3d must state vertical_range_measured_relative_to "
                    f"({', '.join(cls.VERTICAL_MODES)}). oceantracker changed this default "
                    "from 'surface' to 'geoid' after v0.5.3.6, so relying on the default "
                    "silently changes what the vertical bins mean."
                )
            if mode not in cls.VERTICAL_MODES:
                raise ConfigError(
                    f"{where}.vertical_range_measured_relative_to: must be one of "
                    f"{', '.join(cls.VERTICAL_MODES)}, got {mode!r}"
                )
            if float(d["z_min"]) >= float(d["z_max"]):
                raise ConfigError(f"{where}: need z_min < z_max, got {d['z_min']}, {d['z_max']}")
            if mode != "geoid" and float(d["z_min"]) < 0:
                raise ConfigError(
                    f"{where}: with vertical_range_measured_relative_to={mode!r}, z_min is a "
                    f"distance from the {'surface' if mode == 'surface' else 'sea bed'} and must "
                    f"be >= 0, got {d['z_min']}"
                )
        else:
            if d.get("near_seasurface") is not None and d.get("near_seabed") is not None:
                raise ConfigError(
                    f"{where}: set at most one of near_seasurface / near_seabed; they are "
                    "different tow references. Use two stats entries to compare them."
                )
            if d.get("z_range") is not None and (
                    d.get("near_seasurface") is not None or d.get("near_seabed") is not None):
                raise ConfigError(
                    f"{where}: z_range cannot be combined with near_seasurface / near_seabed "
                    "(oceantracker rejects fixed-z together with a surface/bed reference)."
                )

        zr = d.get("z_range")
        return cls(
            name=name,
            kind=kind,
            **grid,
            start=d.get("start"),
            end=d.get("end"),
            status_list=tuple(d.get("status_list", ("moving",))),
            water_depth_min=_opt_float(d.get("water_depth_min")),
            water_depth_max=_opt_float(d.get("water_depth_max")),
            write_connectivity=bool(d.get("write_connectivity", False)),
            release_group_centered_grids=bool(d.get("release_group_centered_grids", False)),
            layers=None if d.get("layers") is None else int(d["layers"]),
            z_min=_opt_float(d.get("z_min")),
            z_max=_opt_float(d.get("z_max")),
            vertical_range_measured_relative_to=d.get("vertical_range_measured_relative_to"),
            near_seasurface=_opt_float(d.get("near_seasurface")),
            near_seabed=_opt_float(d.get("near_seabed")),
            z_range=None if zr is None else _pair(zr, f"{where}.z_range"),
            extra=dict(d.get("extra", {}) or {}),
        )

    @classmethod
    def _grid_from_dict(cls, d: dict, where: str) -> dict:
        """The grid fields of either form, validated; the other form's are None."""
        native = [k for k in cls.NATIVE_GRID_KEYS if d.get(k) is not None]
        metric = [k for k in cls.METRIC_GRID_KEYS if d.get(k) is not None]
        if native and metric:
            raise ConfigError(
                f"{where}: give the grid either as grid_center/rows/cols/span (in the "
                f"hindcast's units) or as cell_size_m with an extent (in metres), not "
                f"both. Got {', '.join(native + metric)}.")
        if metric:
            if "cell_size_m" not in metric:
                raise ConfigError(f"{where}: extent / extent_buffer_m need cell_size_m.")
            extent = d.get("extent", "domain")
            if isinstance(extent, (list, tuple)):
                if len(extent) != 4:
                    raise ConfigError(
                        f"{where}.extent: expected 'domain' or [x_min, y_min, x_max, y_max], "
                        f"got {extent!r}")
                extent = tuple(float(v) for v in extent)
                if extent[0] >= extent[2] or extent[1] >= extent[3]:
                    raise ConfigError(
                        f"{where}.extent: need x_min < x_max and y_min < y_max, got "
                        f"{list(extent)}")
            elif extent != "domain":
                raise ConfigError(
                    f"{where}.extent: expected 'domain' (the site's polygon) or "
                    f"[x_min, y_min, x_max, y_max], got {extent!r}")
            buffer = float(d.get("extent_buffer_m", 0.0))
            if buffer < 0:
                raise ConfigError(f"{where}.extent_buffer_m: must be >= 0, got {buffer}")
            return {"cell_size_m": _positive(d["cell_size_m"], f"{where}.cell_size_m"),
                    "extent": extent, "extent_buffer_m": buffer}
        for k in cls.NATIVE_GRID_KEYS:
            if k not in native:
                raise ConfigError(
                    f"{where}: missing {k!r}. Give the grid as grid_center, rows, cols and "
                    f"span, or as cell_size_m (metres) with an optional extent.")
        rows, cols = int(d["rows"]), int(d["cols"])
        if rows < 1 or cols < 1:
            raise ConfigError(f"{where}: rows and cols must be >= 1, got {rows} x {cols}")
        return {"grid_center": _pair(d["grid_center"], f"{where}.grid_center"),
                "rows": rows, "cols": cols, "span": _pair(d["span"], f"{where}.span")}

    def grid(self, domain: Path | None = None) -> StatsGrid:
        """The horizontal grid OceanTracker is given for this statistic.

        A grid in the hindcast's units is returned as configured. A metric one is
        laid over the extent's bounding box widened by `extent_buffer_m`, rounded
        up to whole cells, and centred on the box. For a lon/lat hindcast the
        cell size is converted to degrees the way OceanTracker converts back
        (111 km per degree of latitude, times cos(latitude) for longitude, taken
        at the grid's centre), so OceanTracker's `cell_area` is `cell_size_m`^2
        at the centre row. Over a few km of latitude it varies by well under 1 %.

        `domain` is the site's polygon file, needed for `extent: domain`.
        """
        if self.cell_size_m is None:
            c = self.grid_center
            return StatsGrid(center=c, rows=self.rows, cols=self.cols, span=self.span,
                             geographic=_looks_geographic(c[0], c[1], c[0], c[1]))

        if self.extent == "domain":
            import numpy as np
            if domain is None or not Path(domain).is_file():
                raise ConfigError(
                    f"statistic {self.name!r}: extent 'domain' needs the site's polygon, "
                    f"which was not found: {domain}")
            poly = np.loadtxt(domain, delimiter=",", ndmin=2)
            x_min, y_min = poly[:, 0].min(), poly[:, 1].min()
            x_max, y_max = poly[:, 0].max(), poly[:, 1].max()
        else:
            x_min, y_min, x_max, y_max = self.extent
        geographic = _looks_geographic(x_min, y_min, x_max, y_max)
        center = (float(x_min + x_max) / 2.0, float(y_min + y_max) / 2.0)
        if geographic:
            m_per_x = _M_PER_DEG_LAT * math.cos(math.radians(center[1]))
            m_per_y = _M_PER_DEG_LAT
        else:
            m_per_x = m_per_y = 1.0
        buffer, cell = self.extent_buffer_m, self.cell_size_m
        # whole cells, rounding up; the tolerance stops an exact fit gaining a cell
        cols = max(1, math.ceil(((x_max - x_min) * m_per_x + 2 * buffer) / cell - 1e-9))
        rows = max(1, math.ceil(((y_max - y_min) * m_per_y + 2 * buffer) / cell - 1e-9))
        return StatsGrid(center=center, rows=rows, cols=cols,
                         span=(cols * cell / m_per_x, rows * cell / m_per_y),
                         geographic=geographic)


def _drop_unfingerprinted(section: dict, cls) -> None:
    """Remove from one section of `asdict(site)` what the fingerprint ignores."""
    for key in getattr(cls, "NOT_FINGERPRINTED", ()):
        section.pop(key, None)
    for key in getattr(cls, "UNSET_NOT_FINGERPRINTED", ()):
        if section.get(key) is None:
            section.pop(key, None)


def _opt_float(v: Any) -> float | None:
    return None if v is None else float(v)


def _resolve(value: Any, base: Path, where: str) -> Path:
    p = Path(str(value))
    if p.is_absolute():
        raise ConfigError(
            f"{where}: absolute path {str(p)!r} is not allowed in a site config - it would "
            "bind the experiment to one machine. Use a path relative to the config file, or "
            "put the location in a machine profile."
        )
    return (base / p).resolve()


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Detection:
    """When a sample counts as a detection.

    A sample detects a source when the eDNA concentration at the sampling cell,
    multiplied by the volume actually filtered, reaches `threshold_copies`:

        concentration [copies/m^3] * filtered_volume [m^3]  >=  threshold_copies

    `comparison` is ">=" (reaching the threshold is a detection) or ">" (it has
    to be exceeded). The two differ only where a cell holds exactly the threshold,
    which happens when the model resolves few copies per cell.

    `filtered_volume` is `individuals_per_source * sample_volume_m3`: the
    modelled concentration is for one individual, and scales linearly with the
    number of individuals at a source. See `SiteConfig.filtered_volume`.
    """

    threshold_copies: float = 10.0
    sample_volume_m3: float = 1.0
    individuals_per_source: float = 1.0
    comparison: str = ">="

    COMPARISONS: ClassVar[tuple[str, ...]] = (">=", ">")

    @classmethod
    def from_dict(cls, d: dict) -> "Detection":
        where = "analysis.detection"
        allowed = ["threshold_copies", "sample_volume_m3", "individuals_per_source",
                   "comparison"]
        _check_unknown(d, allowed, where)
        comparison = d.get("comparison", ">=")
        if comparison not in cls.COMPARISONS:
            raise ConfigError(
                f"{where}.comparison: must be \">=\" or \">\" (quoted - unquoted, YAML "
                f"reads a leading > as the start of a block of text), got {comparison!r}")
        return cls(
            threshold_copies=_positive(d.get("threshold_copies", 10.0),
                                       f"{where}.threshold_copies"),
            sample_volume_m3=_positive(d.get("sample_volume_m3", 1.0),
                                       f"{where}.sample_volume_m3"),
            individuals_per_source=_positive(d.get("individuals_per_source", 1.0),
                                             f"{where}.individuals_per_source"),
            comparison=comparison,
        )


@dataclass(frozen=True)
class Genetic:
    """Search budget of the genetic-algorithm optimiser (`kind: genetic`).

    Roughly `population_size * n_generations` coverage evaluations per
    optimisation, and the coverage curve runs one optimisation per station count.
    """

    population_size: int = 200
    n_generations: int = 400

    @classmethod
    def from_dict(cls, d: dict) -> "Genetic":
        where = "analysis.optimizer.genetic"
        _check_unknown(d, ["population_size", "n_generations"], where)
        pop = int(d.get("population_size", 200))
        gens = int(d.get("n_generations", 400))
        if pop < 2:
            raise ConfigError(f"{where}.population_size: must be at least 2, got {pop}")
        if gens < 1:
            raise ConfigError(f"{where}.n_generations: must be at least 1, got {gens}")
        return cls(population_size=pop, n_generations=gens)


@dataclass(frozen=True)
class Optimizer:
    """Which optimiser chooses the stations, and how many to choose."""

    kind: str = "greedy"
    n_stations: int = 3
    random_seed: int = 0
    genetic: Genetic = field(default_factory=Genetic)

    KINDS = ("greedy", "greedy_reference", "simulated_annealing", "genetic")

    @classmethod
    def from_dict(cls, d: dict) -> "Optimizer":
        where = "analysis.optimizer"
        _check_unknown(d, ["kind", "n_stations", "random_seed", "genetic"], where)
        kind = str(d.get("kind", "greedy"))
        if kind not in cls.KINDS:
            raise ConfigError(
                f"{where}.kind: must be one of {', '.join(cls.KINDS)}, got {kind!r}")
        n = int(d.get("n_stations", 3))
        if n < 1:
            raise ConfigError(f"{where}.n_stations: must be at least 1, got {n}")
        return cls(kind=kind, n_stations=n, random_seed=int(d.get("random_seed", 0)),
                   genetic=Genetic.from_dict(d.get("genetic", {}) or {}))

    @property
    def options(self) -> dict:
        """Keyword arguments for `detection.optimize_stations` beyond the method
        and seed: the search budget, for the optimisers that have one."""
        if self.kind == "genetic":
            return {"population_size": self.genetic.population_size,
                    "n_generations": self.genetic.n_generations}
        return {}


@dataclass(frozen=True)
class Sweeps:
    """Ranges the diagnostic figures sweep over.

    `volume_exponents_m3` is (start, stop, step) of log10 sample volume, so the
    default sweeps 1e-3 to 1e2 m^3 in quarter decades.
    """

    coverage_levels: tuple[float, ...] = (0.125, 0.25, 0.5, 0.75)
    n_stations_max: int = 10
    volume_exponents_m3: tuple[float, float, float] = (-3.0, 2.0, 0.25)
    n_naive_draws: int = 100

    @classmethod
    def from_dict(cls, d: dict) -> "Sweeps":
        where = "analysis.sweeps"
        _check_unknown(d, ["coverage_levels", "n_stations_max", "volume_exponents_m3",
                           "n_naive_draws"], where)
        levels = tuple(float(v) for v in d.get("coverage_levels", (0.125, 0.25, 0.5, 0.75)))
        if not levels or any(not 0 < v <= 1 for v in levels):
            raise ConfigError(
                f"{where}.coverage_levels: expected fractions in (0, 1], got {list(levels)}")
        exps = tuple(float(v) for v in d.get("volume_exponents_m3", (-3.0, 2.0, 0.25)))
        if len(exps) != 3:
            raise ConfigError(
                f"{where}.volume_exponents_m3: expected [start, stop, step], got {list(exps)}")
        if exps[2] <= 0 or exps[1] <= exps[0]:
            raise ConfigError(
                f"{where}.volume_exponents_m3: need stop > start and step > 0, got {list(exps)}")
        return cls(
            coverage_levels=levels,
            n_stations_max=int(d.get("n_stations_max", 10)),
            volume_exponents_m3=exps,  # type: ignore[arg-type]
            n_naive_draws=int(d.get("n_naive_draws", 100)),
        )

    def volumes_m3(self):
        """The swept sample volumes, in m^3."""
        import numpy as np
        start, stop, step = self.volume_exponents_m3
        return 10.0 ** np.arange(start, stop + step / 2, step)


@dataclass(frozen=True)
class Analysis:
    """How a run's output is condensed and turned into figures.

    Every field has a default, so `analysis:` is optional. It is deliberately
    **excluded from the fingerprint**: these parameters do not change what the
    model computes, so re-deciding a detection threshold must not invalidate a
    finished 400-chunk run.

    `drop_last_layers` leaves the highest-index layers of a `gridded_3d`
    statistic out of the tow window when condensing - with the layers measured
    from the surface, the deepest ones, where a layer straddling the bed holds
    part water and part seabed. 0 (the default) keeps every layer.

    `tide_aware` makes `condense` divide by the volume of water at each output
    time, with the free surface read from the hindcast (`water_level`), rather
    than by the still-water volume. The whole column is then H + eta thick
    instead of H. It needs the hindcast where `condense` runs, and a SCHISM or
    SHYFEM one.
    """

    statistic: str | None = None
    drop_last_layers: int = 0
    tide_aware: bool = True
    detection: Detection = field(default_factory=Detection)
    optimizer: Optimizer = field(default_factory=Optimizer)
    sweeps: Sweeps = field(default_factory=Sweeps)

    @classmethod
    def from_dict(cls, d: dict) -> "Analysis":
        where = "analysis"
        _check_unknown(d, ["statistic", "drop_last_layers", "tide_aware", "detection",
                           "optimizer", "sweeps"], where)
        statistic = d.get("statistic")
        drop = d.get("drop_last_layers", 0)
        if isinstance(drop, bool) or not isinstance(drop, int) or drop < 0:
            raise ConfigError(f"{where}.drop_last_layers: must be a whole number >= 0, "
                              f"got {drop!r}")
        tide_aware = d.get("tide_aware", True)
        if not isinstance(tide_aware, bool):
            raise ConfigError(f"{where}.tide_aware: must be true or false, got {tide_aware!r}")
        return cls(
            statistic=None if statistic is None else str(statistic),
            drop_last_layers=drop,
            tide_aware=tide_aware,
            detection=Detection.from_dict(d.get("detection", {}) or {}),
            optimizer=Optimizer.from_dict(d.get("optimizer", {}) or {}),
            sweeps=Sweeps.from_dict(d.get("sweeps", {}) or {}),
        )


@dataclass(frozen=True)
class SiteConfig:
    """A complete experiment definition, independent of any machine."""

    name: str
    version: str
    domain: Path
    hindcast: str
    release_points: ReleasePoints
    source: Source
    model: Model
    stats: tuple[StatsSpec, ...]
    chunking: Chunking = field(default_factory=Chunking)
    analysis: Analysis = field(default_factory=Analysis)
    source_path: Path | None = None

    SECTIONS = ["name", "version", "domain", "hindcast", "release_points",
                "source", "model", "stats", "chunking", "analysis"]

    @property
    def run_name(self) -> str:
        """Version-prefixed run identifier, e.g. 'v33_cape_rodney'.

        This keys the output directory and the release-point cache, so bumping
        `version` forks both rather than silently reusing an older run's points.
        """
        return f"{self.version}_{self.name}"

    @property
    def particles_alive_at_end(self) -> float:
        """Expected particles alive per release group when the run finishes.

        With `decay_mode: particles` each particle dies at rate `alpha`
        (`model.decay_rate`, ln(2) / half-life), so a release group's particle
        count obeys

            dN/dt = R - alpha*N     ->     N(t) = (R/alpha) * (1 - exp(-alpha*t))

        where `R` is the release rate in particles per second. N rises
        monotonically toward the equilibrium `R/alpha`, so the largest value over
        a run is the one at its end. Checked against a real run: this predicts
        86,096 for the 47 h v33 cape_rodney configuration, which logged 86,114
        alive at its peak.

        With `decay_mode: copies` a particle carrying C copies lives until its
        last copy decays, so a particle released k steps ago is alive with
        probability 1 - (1 - p^k)^C, where p = exp(-alpha*dt) is the survival
        probability of one copy per step and k >= 1 because decay is applied on
        the release step too. Summed over the pulses released so far. At C = 1
        this is the discrete form of the expression above, smaller by about
        R*dt/2; at large C particles outlive the copies' half-life by far (at
        C = 1000 the median particle lives ~7.3 e-folding times), so far more
        particles are alive than in `particles` mode.
        """
        per_release = self.source.particles_per_release(self.model.time_step)
        dt = self.model.time_step
        duration = self.model.duration_hours * 3600.0
        alpha = self.model.decay_rate

        if self.model.decay_mode == "particles":
            rate = per_release / dt                                # particles / s
            return (rate / alpha) * (1.0 - math.exp(-alpha * duration))

        import numpy as np
        copies = self.source.copies_per_particle
        k = np.arange(1, int(round(duration / dt)) + 1, dtype=float)
        copy_survival = np.exp(-alpha * dt * k)
        # 1 - (1 - q)^C, computed without cancellation for small q and large C
        alive = -np.expm1(copies * np.log1p(-copy_survival))
        return float(per_release * alive.sum())

    @property
    def particles_in_buffer_at_peak(self) -> float:
        """Expected peak number of particles in OceanTracker's buffer, per chunk.

        More than are alive: OceanTracker leaves dead particles in the buffer
        until they are at least a quarter of it and more than
        `min_dead_to_remove` (100,000), then compacts it. With N alive that peaks
        at max(N / 0.75, N + 100,000), plus about two pulses because the dead
        count it acts on is a step old. Checked against a real run: the 48 h v03
        cape_rodney chunk (100 copies per particle, `particles` mode, 860,868
        alive at the end) held at most 1,155,376 particles; this predicts
        1,156,199.
        """
        groups = self.chunking.release_groups_per_chunk
        alive = self.particles_alive_at_end * groups
        pulse = self.source.particles_per_release(self.model.time_step) * groups
        return (max(alive / (1.0 - _OT_DEAD_FRACTION_REMOVED),
                    alive + _OT_MIN_DEAD_TO_REMOVE)
                + 2 * pulse)

    @property
    def particle_buffer_margin(self) -> float:
        m = self.model.particle_buffer_margin
        return _BUFFER_MARGIN if m is None else m

    @property
    def particle_buffer_size(self) -> int:
        """Particles to allocate for one chunk (OceanTracker's
        `particle_buffer_initial_size`).

        `model.particle_buffer_per_release_group` times the release groups per
        chunk when set; otherwise `particles_in_buffer_at_peak` times
        `model.particle_buffer_margin` (default 1.05).

        Deriving it matters both ways. OceanTracker's own forecast ignores decay:
        it sizes the buffer from the *cumulative number released*, which for
        these configurations is about 5.6x the number ever simultaneously alive,
        then takes `min(forecast, this setting)`, so a smaller honest value binds.
        Too small is expensive too: a full buffer is reallocated at the next
        multiple of this size, i.e. doubled, while the old one is still held, so
        memory briefly reaches 3x this value and stays at 2x. Sizing on the live
        count alone did exactly that, because of the dead particles OceanTracker
        keeps (see `particles_in_buffer_at_peak`).

        The margin covers the Poisson scatter about the expectation (sd is
        sqrt(N), i.e. ~0.1% here) with room to spare.
        """
        if self.model.particle_buffer_per_release_group is not None:
            return int(self.model.particle_buffer_per_release_group
                       * self.chunking.release_groups_per_chunk)
        return int(math.ceil(self.particles_in_buffer_at_peak * self.particle_buffer_margin))

    @cached_property
    def stats_grids(self) -> dict[str, StatsGrid]:
        """Each statistic's horizontal grid, by statistic name (see
        `StatsSpec.grid`). Reads the domain polygon if a grid is laid over it."""
        return {s.name: s.grid(self.domain) for s in self.stats}

    @property
    def filtered_volume(self) -> float:
        """Volume of eDNA-bearing water one sample effectively filters, in m^3.

        `individuals_per_source * sample_volume_m3`. It no longer includes
        `copies_per_particle`: the condensed concentration is in copies per m^3
        in both decay modes (summed copies in `copies` mode, particle counts
        times `copies_per_particle` in `particles` mode), so the model's
        discretisation is accounted for once, in `condense`.
        """
        d = self.analysis.detection
        return d.individuals_per_source * d.sample_volume_m3

    def statistic(self, name: str | None = None) -> StatsSpec:
        """The statistic called `name`, or by default the one the analysis reads.

        With one statistic defined, that one. With several, `analysis.statistic`
        must name which - guessing would silently analyse the wrong field, and
        auckland v3 deliberately carries a 2D and a 3D statistic at once.
        """
        wanted = name if name is not None else self.analysis.statistic
        if wanted is not None:
            for spec in self.stats:
                if spec.name == wanted:
                    return spec
            known = ", ".join(s.name for s in self.stats)
            where = "statistic" if name is not None else "analysis.statistic"
            raise ConfigError(
                f"{where}: {wanted!r} is not defined by this config. "
                f"Known statistics: {known}")
        if len(self.stats) == 1:
            return self.stats[0]
        known = ", ".join(s.name for s in self.stats)
        raise ConfigError(
            f"this config defines {len(self.stats)} statistics ({known}), so "
            f"`analysis.statistic:` must say which one the analysis reads.")

    @property
    def n_chunks(self) -> int:
        per = self.chunking.release_groups_per_chunk
        return (self.release_points.n + per - 1) // per

    @classmethod
    def load(cls, path: str | Path) -> "SiteConfig":
        path = Path(path).resolve()
        if not path.is_file():
            raise ConfigError(f"site config not found: {path}")
        try:
            raw = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path}: invalid YAML - {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: expected a mapping at the top level")
        return cls.from_dict(raw, base=path.parent, source_path=path)

    @classmethod
    def from_dict(cls, raw: dict, base: Path, source_path: Path | None = None) -> "SiteConfig":
        where = "site config"
        _check_unknown(raw, cls.SECTIONS, where)
        stats_raw = _require(raw, "stats", where)
        if not isinstance(stats_raw, list) or not stats_raw:
            raise ConfigError(f"{where}.stats: expected a non-empty list of statistics")
        stats = tuple(StatsSpec.from_dict(s, i) for i, s in enumerate(stats_raw))
        names = [s.name for s in stats]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ConfigError(f"{where}.stats: duplicate name(s) {', '.join(sorted(dupes))}")

        cfg = cls(
            name=str(_require(raw, "name", where)),
            version=str(_require(raw, "version", where)),
            domain=_domain_path(_require(raw, "domain", where), base),
            hindcast=_hindcast_name(_require(raw, "hindcast", where)),
            release_points=ReleasePoints.from_dict(_require(raw, "release_points", where)),
            source=Source.from_dict(_require(raw, "source", where)),
            model=Model.from_dict(_require(raw, "model", where)),
            stats=stats,
            chunking=Chunking.from_dict(raw.get("chunking", {}) or {}),
            analysis=Analysis.from_dict(raw.get("analysis", {}) or {}),
            source_path=source_path,
        )
        # fail early rather than inside a scheduled job
        cfg.source.particles_per_release(cfg.model.time_step)
        cpp = cfg.source.copies_per_particle
        if cfg.model.decay_mode == "copies" and cpp != int(cpp):
            raise ConfigError(
                f"source.copies_per_particle: must be a whole number with "
                f"model.decay_mode 'copies', where each particle carries an integer "
                f"count of copies; got {cpp:g}")
        return cfg

    def validate_inputs(self, profile: "MachineProfile | None" = None) -> None:
        """Check that the geometry this config points at actually exists.

        Kept out of `load` on purpose: parsing a config should work anywhere,
        including on a machine that has not fetched the site data yet. Call this
        at the point of use, where a missing file is genuinely an error.

        The polygon is a path beside the config and is always checked. The
        hindcast is a logical name, so it can only be checked once a profile is
        known - pass one, and its directory is resolved and checked too.

        The mesh is deliberately *not* checked: it is derived from the hindcast
        by `edna mesh` and is legitimately absent until then.
        """
        missing = []
        if not self.domain.is_file():
            missing.append(("domain", self.domain))
        if profile is not None:
            entry = profile.hindcast(self.hindcast)
            if not entry.input_dir.is_dir():
                missing.append((f"hindcast {self.hindcast!r}", entry.input_dir))
            if entry.grd_file_name is not None and not entry.grd_file_name.is_file():
                missing.append((f"hindcast {self.hindcast!r} grd_file_name",
                                entry.grd_file_name))
        if missing:
            lines = "\n".join(f"  {label}: {path}" for label, path in missing)
            raise ConfigError(f"{self.run_name}: input(s) not found:\n{lines}")

    def fingerprint(self) -> str:
        """Stable short hash of the experiment definition, for provenance.

        Covers everything that changes what is computed. Deliberately excludes
        `source_path` and the resolved absolute paths, so the same experiment
        fingerprints identically on a desktop and on a cluster.

        Also excludes `analysis`: those parameters describe how finished output is
        turned into figures, not what the model computes. Including them would
        mean re-deciding a detection threshold invalidates a 400-chunk run and
        trips the mid-run drift check in manifest.py for no reason. For the same
        reason a section's `NOT_FINGERPRINTED` settings (memory and disk use) are
        left out, and its `UNSET_NOT_FINGERPRINTED` ones while they are unset, so
        that adding an optional setting does not change the fingerprint of every
        existing experiment.
        """
        payload = asdict(self)
        payload.pop("source_path", None)
        payload.pop("analysis", None)
        _drop_unfingerprinted(payload["model"], Model)
        for spec in payload["stats"]:
            _drop_unfingerprinted(spec, StatsSpec)
        # the polygon is an absolute path once resolved; only its name is portable
        payload["domain"] = Path(payload["domain"]).name
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------
# machine profile
# --------------------------------------------------------------------------

def _machine_path(value: Any) -> Path:
    """A path in a profile. `~` is expanded - a profile is a per-user file, and a
    literal `~` directory is never what someone writing `~/edna` meant."""
    return Path(str(value)).expanduser()


@dataclass(frozen=True)
class HindcastSource:
    """One hindcast as this machine holds it.

    `input_dir` and `file_mask` are handed straight to OceanTracker's reader,
    which detects the format from the files themselves - SCHISM, ROMS, FVCOM,
    DELFT3D-FM - so nothing here is specific to any one of them.

    `mesh` is optional and is an *override*: the node/triangle/water-depth mesh
    is derivable from the hindcast (that is what `edna mesh` does) and is cached
    per machine, so it only needs naming when you already have one you would
    rather use.

    `grd_file_name` is for SHYFEM hindcasts whose files carry no element
    connectivity (e.g. the EMERGE Adriatic/Venice ones): the SHYFEM `.grd` grid
    file, passed to OceanTracker's reader, which rebuilds the triangles from it.

    `reader_type` (`schism` or `shyfem`) is read by the two steps that read the
    files directly instead of through OceanTracker: the release-point
    `min_flooded_fraction` mask (wet/dry state) and the tide-aware volumes in
    `condense` (water level). Unset, the format is detected from the variables
    in the first file. OceanTracker itself always detects the format on its own.
    """

    name: str
    input_dir: Path
    file_mask: str = "*.nc"
    grd_file_name: Path | None = None
    mesh: Path | None = None
    reader_type: str | None = None

    KEYS = ["input_dir", "file_mask", "grd_file_name", "mesh", "reader_type"]
    READER_TYPES: ClassVar[tuple[str, ...]] = ("schism", "shyfem")

    @classmethod
    def from_entry(cls, name: str, raw: Any, where: str, base: Path | None) -> "HindcastSource":
        # the shorthand: `name: /path/to/files` when the defaults will do
        if not isinstance(raw, dict):
            return cls(name=name, input_dir=_machine_path(raw))
        spot = f"{where}.hindcasts.{name}"
        _check_unknown(raw, cls.KEYS, spot)
        grd = raw.get("grd_file_name")
        mesh = raw.get("mesh")
        reader_type = raw.get("reader_type")
        if reader_type is not None and reader_type not in cls.READER_TYPES:
            raise ConfigError(
                f"{spot}.reader_type: must be one of {', '.join(cls.READER_TYPES)} "
                f"or unset (detect from the files), got {reader_type!r}"
            )
        return cls(
            name=name,
            input_dir=_machine_path(_require(raw, "input_dir", spot)),
            file_mask=str(raw.get("file_mask", "*.nc")),
            grd_file_name=None if grd is None else _relative_to(_machine_path(grd), base),
            mesh=None if mesh is None else _relative_to(_machine_path(mesh), base),
            reader_type=reader_type,
        )


def _relative_to(p: Path, base: Path | None) -> Path:
    """Resolve a profile-relative path against the profile's own directory, so a
    profile can ship a file beside it without hard-coding anyone's home."""
    if not p.is_absolute() and base is not None:
        return (base / p).resolve()
    return p


@dataclass(frozen=True)
class MachineProfile:
    """Where things live on one machine, and how jobs are launched there.

    Parallelism is two numbers, both here because both depend on the machine
    and neither changes a result: `processors`, the threads one chunk's
    OceanTracker run uses (unset: OceanTracker's default, every physical core),
    and `local.n_parallel_jobs`, how many chunks `edna submit` runs at once.
    """

    name: str
    hindcasts: dict[str, HindcastSource]
    output_root: Path
    scratch: Path | None = None
    processors: int | None = None
    local: dict = field(default_factory=dict)
    python: str | None = None
    source_path: Path | None = None

    KEYS = ["hindcasts", "output_root", "scratch", "processors", "local", "python"]
    LOCAL_KEYS = ["n_parallel_jobs"]
    RETIRED = {
        "scheduler": "there is only one way to launch chunks now: `edna submit` runs them "
                     "locally, and a cluster wraps `edna run --chunk N` itself",
        "slurm": "this package no longer generates sbatch scripts",
        "grids": "the mesh belongs to the hindcast it came from, so it moved under "
                 "`hindcasts:`. Either drop it and let `edna mesh` derive one, or name "
                 "the file you have as `mesh:` inside the hindcast's own entry",
    }

    @classmethod
    def load(cls, path: str | Path) -> "MachineProfile":
        path = Path(path).resolve()
        if not path.is_file():
            raise ConfigError(f"machine profile not found: {path}")
        try:
            raw = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path}: invalid YAML - {exc}") from exc
        where = f"profile {path.name}"
        retired = [k for k in cls.RETIRED if k in raw]
        if retired:
            detail = "; ".join(f"`{k}`: {cls.RETIRED[k]}" for k in retired)
            keys = ", ".join(repr(k) for k in retired)
            verb = "is" if len(retired) == 1 else "are"
            noun = "key" if len(retired) == 1 else "keys"
            raise ConfigError(f"{where}: {keys} {verb} no longer supported. {detail}. "
                              f"Delete the {noun}.")
        _check_unknown(raw, cls.KEYS, where)

        hindcasts = _require(raw, "hindcasts", where)
        if not isinstance(hindcasts, dict) or not hindcasts:
            raise ConfigError(
                f"{where}.hindcasts: expected a non-empty mapping of logical name -> "
                f"either a directory or a block with input_dir / file_mask / mesh")

        local = dict(raw.get("local", {}) or {})
        # every other section rejects unknown keys; without this a typo'd
        # `n_parallel_job:` is silently ignored and the run is serial
        _check_unknown(local, cls.LOCAL_KEYS, f"{where}.local")

        n_jobs = local.get("n_parallel_jobs")
        if n_jobs is not None and (isinstance(n_jobs, bool) or not isinstance(n_jobs, int)
                                   or n_jobs < 1):
            raise ConfigError(f"{where}.local.n_parallel_jobs: must be a whole number >= 1, "
                              f"got {n_jobs!r}")
        processors = raw.get("processors")
        if processors is not None and (isinstance(processors, bool)
                                       or not isinstance(processors, int) or processors < 1):
            raise ConfigError(f"{where}.processors: must be a whole number >= 1 (threads per "
                              f"chunk), or unset for OceanTracker's default; got {processors!r}")

        scratch = raw.get("scratch")
        return cls(
            name=path.stem,
            hindcasts={str(k): HindcastSource.from_entry(str(k), v, where, path.parent)
                       for k, v in hindcasts.items()},
            output_root=_machine_path(_require(raw, "output_root", where)),
            scratch=None if scratch is None else _machine_path(scratch),
            processors=processors,
            local=local,
            python=None if raw.get("python") is None else str(raw["python"]),
            source_path=path,
        )

    #: Extra directories to look up profile names in, separated like PATH.
    SEARCH_ENV: ClassVar[str] = "EDNA_PROFILES"

    @classmethod
    def search_dirs(cls) -> list[Path]:
        """Where a profile *name* is looked up, in order: ./profiles/, then each
        directory in $EDNA_PROFILES (separated by os.pathsep, like PATH)."""
        extra = os.environ.get(cls.SEARCH_ENV, "")
        dirs = [Path.cwd() / "profiles"]
        dirs += [Path(d).expanduser() for d in extra.split(os.pathsep) if d.strip()]
        return dirs

    @classmethod
    def find(cls, value: str | Path) -> "MachineProfile":
        """Load a profile given as a path, or as a name looked up in `search_dirs`.

        There is deliberately no fallback relative to the installed package: an
        installed copy has no profiles next to it, and a checkout's profiles are
        one user's machines. Point $EDNA_PROFILES at the directory instead.
        """
        candidate = Path(value).expanduser()
        if candidate.is_file():
            return cls.load(candidate)
        dirs = cls.search_dirs()
        for d in dirs:
            p = d / f"{value}.yaml"
            if p.is_file():
                return cls.load(p)
        known = sorted({p.stem for d in dirs if d.is_dir() for p in d.glob("*.yaml")})
        searched = "\n".join(f"    {d}" + ("" if d.is_dir() else "  (does not exist)")
                             for d in dirs)
        raise ConfigError(
            f"no machine profile {value!r}. Looked for {value}.yaml in:\n{searched}\n"
            f"  Known there: {', '.join(known) or '(none)'}.\n"
            f"  Pass a path, add profiles/<name>.yaml here, or list a directory of "
            f"profiles in ${cls.SEARCH_ENV}."
        )

    def hindcast(self, name: str) -> HindcastSource:
        """Resolve a logical hindcast name to what this machine holds."""
        if name not in self.hindcasts:
            known = ", ".join(sorted(self.hindcasts)) or "(none)"
            raise ConfigError(
                f"profile {self.name!r} defines no hindcast {name!r}. Known: {known}. "
                f"Add it under `hindcasts:` in the profile."
            )
        return self.hindcasts[name]

    @property
    def n_parallel_jobs(self) -> int:
        """How many chunks `edna submit` runs at once (default 1)."""
        return int(self.local.get("n_parallel_jobs", 1))

    @property
    def intermediate_root(self) -> Path:
        """Where derived products that are not a run's output belong - the mesh
        cache. `scratch` when the profile names one, else beside the output."""
        return self.scratch if self.scratch is not None else self.output_root

    def mesh_path(self, hindcast_name: str) -> Path:
        """The mesh file for a hindcast: the profile's override, or the cache
        location `edna mesh` writes and `edna points` reads."""
        entry = self.hindcast(hindcast_name)
        if entry.mesh is not None:
            return entry.mesh
        return self.intermediate_root / "meshes" / f"{hindcast_name}.nc"
