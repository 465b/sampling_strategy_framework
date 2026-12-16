"""Chunked model output -> one portable analysis product per statistic.

A production run leaves 400 chunk directories and ~6-150 GB behind, on the machine
that has the hindcast. The analysis wants a single file it can open with plain
`xarray` on a laptop. This is the stage in between, and it is the desktop/HPC
boundary: everything upstream needs the modelling stack, everything downstream
does not.

What it writes
--------------
One file per statistic, `<run_name>_<statistic>_condensed.nc`, holding
`conc_vert_avg(time, release_group, y, x)` - the eDNA concentration averaged over
the water the statistic counted in, which is the only sizeable quantity the
analysis reads - plus the effective volumes it was divided by, the grid geometry,
each group's source index and provenance. A run with a full-column and a
near-seabed statistic therefore gives two products on their own grids.

The field is ~99% zeros (each source's plume touches ~1% of the grid), so it is
stored zlib-compressed. It is written one release group at a time, in netCDF
chunks of one (time, release group) slab, so memory stays at a few grids however
many sources there are, and a chunk of the model run may hold several sources.

2D and 3D condense to the *same* quantity
-----------------------------------------
A `gridded_2d` statistic already counts particles in its vertical window. A
`gridded_3d` one is summed over the window's layers first. Both are then divided
by the volume of water in that window (`VerticalWindow`), so a 3D and a 2D run
of the same experiment produce directly comparable products.

The volume follows the tide
---------------------------
With `analysis.tide_aware` (the default) the free surface at each output time is
read from the hindcast (`water_level`), so the whole column is H + eta thick
rather than H, and a window that reaches the surface or the bed is cut off where
the water ends. Without it, the still-water depth is used at every time.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from edna_sampling.config import ConfigError, MachineProfile, SiteConfig

FORMAT_VERSION = 3
"""Bumped whenever the layout changes incompatibly. `open_condensed` refuses a
version it does not know, rather than failing obscurely three functions later.

v2: `conc_vert_avg` is in copies per m^3 in both decay modes. v1 held particles
per m^3 under a "copies m-3" label, and the analysis multiplied by
`copies_per_particle` afterwards.

v3: one product per statistic; `effective_volume` is (time, y, x) and may follow
the tide; the vertical window is described by `window_*` attributes instead of
`tow_depth_m`; `source_index` gives each group's release-point index; and with
`tide_aware` the cell-centre `water_level` is included."""

_ZLIB = {"zlib": True, "complevel": 4}


# --------------------------------------------------------------------------
# the vertical window
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class VerticalWindow:
    """The slice of the water column a statistic counts particles in.

    `reference` says what `lo` and `hi` are measured from:

    * `column` - no selection, the whole column (`lo`, `hi` unused);
    * `surface` - distances below the instantaneous surface, positive down;
    * `bed` - heights above the bed, positive up;
    * `geoid` - elevations relative to mean water level, negative at depth.

    These are OceanTracker's own selections: `near_seasurface: d` is
    `surface [0, d]`, `near_seabed: d` is `bed [0, d]`, and `z_range` is `geoid`.
    """

    reference: str
    lo: float = 0.0
    hi: float = math.inf

    REFERENCES = ("column", "surface", "bed", "geoid")

    def __post_init__(self):
        if self.reference not in self.REFERENCES:
            raise ConfigError(f"unknown vertical window reference {self.reference!r}")
        if self.reference != "column" and not self.lo < self.hi:
            raise ConfigError(f"vertical window needs lo < hi, got {self.lo}, {self.hi}")

    @property
    def full_thickness(self) -> float:
        """Thickness where the water is deep enough to hold all of the window:
        `inf` for the whole column."""
        return math.inf if self.reference == "column" else self.hi - self.lo

    def thickness(self, depth, water_level=0.0):
        """Thickness of water inside the window, for still-water depth `depth`
        (positive down) and surface elevation `water_level`.

        With the bed at -H and the surface at eta, the water spans [-H, eta]:

            column   H + eta
            surface  clip(H + eta - lo, 0, hi - lo)
            bed      clip(H + eta - lo, 0, hi - lo)
            geoid    clip(min(hi, eta) - max(lo, -H), 0, inf)

        Never negative; NaN where `depth` or `water_level` is NaN.
        """
        depth = np.asarray(depth, dtype=float)
        eta = np.asarray(water_level, dtype=float)
        total = np.maximum(depth + eta, 0.0)
        if self.reference == "column":
            return total
        if self.reference in ("surface", "bed"):
            return np.clip(total - self.lo, 0.0, self.hi - self.lo)
        return np.maximum(np.minimum(self.hi, eta) - np.maximum(self.lo, -depth), 0.0)

    def describe(self) -> str:
        if self.reference == "column":
            return "whole column"
        if self.reference == "surface":
            return f"{self.lo:g}-{self.hi:g} m below the surface"
        if self.reference == "bed":
            return f"{self.lo:g}-{self.hi:g} m above the bed"
        return f"z {self.lo:g} to {self.hi:g} m"


def _analysed_layers(spec, drop_last_layers: int = 0) -> int:
    """How many of a `gridded_3d` statistic's layers form the tow window: all of
    them less `drop_last_layers` (`analysis.drop_last_layers`)."""
    n = int(spec.layers) - int(drop_last_layers)
    if n < 1:
        raise ConfigError(
            f"analysis.drop_last_layers = {drop_last_layers} leaves no layer of statistic "
            f"{spec.name!r}, which has {spec.layers}.")
    return n


def vertical_window(spec, drop_last_layers: int = 0) -> VerticalWindow:
    """The water a statistic counts in, for either kind of statistic.

    A `gridded_2d` statistic's window is its particle filter. A `gridded_3d`
    one's is its kept layers: OceanTracker numbers them from `z_min` in the
    statistic's own frame (from the surface down, from the bed up, or from
    `z_min` upwards in z), so keeping the first n of them keeps
    [z_min, z_min + n dz] in that frame.
    """
    if spec.kind == "gridded_2d":
        if spec.near_seasurface is not None:
            return VerticalWindow("surface", 0.0, float(spec.near_seasurface))
        if spec.near_seabed is not None:
            return VerticalWindow("bed", 0.0, float(spec.near_seabed))
        if spec.z_range is not None:
            return VerticalWindow("geoid", float(spec.z_range[0]), float(spec.z_range[1]))
        return VerticalWindow("column")
    if spec.z_max is None or spec.z_min is None or not spec.layers:
        raise ConfigError(
            f"statistic {spec.name!r}: gridded_3d needs layers, z_min and z_max.")
    dz = (float(spec.z_max) - float(spec.z_min)) / int(spec.layers)
    hi = float(spec.z_min) + dz * _analysed_layers(spec, drop_last_layers)
    reference = {"surface": "surface", "bottom": "bed", "geoid": "geoid"}[
        spec.vertical_range_measured_relative_to]
    return VerticalWindow(reference, float(spec.z_min), hi)


def _as_window(window) -> VerticalWindow:
    """A window, or a plain tow depth below the surface (`inf`: whole column)."""
    if isinstance(window, VerticalWindow):
        return window
    depth = float(window)
    return VerticalWindow("column") if math.isinf(depth) else VerticalWindow("surface", 0.0, depth)


# --------------------------------------------------------------------------
# effective volume
# --------------------------------------------------------------------------

def effective_volume(x_stats, y_stats, cell_area, x_grid, y_grid, triangles,
                     water_depth, window, *, water_level=None, subsample=5,
                     policy="weight"):
    """Water volume inside the vertical window in each stats cell, in m^3.

    The bathymetry (and the water level, if given) is sampled at `subsample` x
    `subsample` points inside each cell and the window's wet thickness averaged,
    so a sloping cell gets its true mean thickness and a part-land cell is
    down-weighted rather than kept whole:

        V_eff = A_cell * mean_over_subpoints( window.thickness(H, eta) )

    Each sub-point is located on the model's own triangles and the fields
    interpolated linearly there (`mesh.TriangleLocator`), so a sub-point is wet
    exactly where the model has water. That also keeps working on a mesh with
    overlapping triangles, which matplotlib's trifinder rejects outright.

    `window` is a `VerticalWindow`, or a tow depth below the surface in metres
    (`inf` for the whole column). `water_level` is None for still water, giving a
    (y, x) volume, or a (time, node) array of surface elevations, giving a
    (time, y, x) one.

    `policy="drop"` instead zeroes any cell the window does not fill completely
    (at that time), which is the conservative variant worth a sensitivity check;
    `"weight"` is the default because dropping discards real coastal detections
    and makes the footprint boundary depend on grid alignment. With the whole
    column as the window nothing is ever "incomplete", so `drop` equals `weight`.

    Returns (volume, in_domain); `in_domain` is (y, x).
    """
    from edna_sampling.mesh import TriangleLocator

    if policy not in ("weight", "drop"):
        raise ConfigError(f"partial-cell policy must be 'weight' or 'drop', got {policy!r}")
    if subsample < 1:
        raise ConfigError(f"subsample must be at least 1, got {subsample}")
    window = _as_window(window)

    x_stats = np.asarray(x_stats, dtype=float)
    y_stats = np.asarray(y_stats, dtype=float)
    dx = float(np.diff(x_stats)[0]) if x_stats.size > 1 else 0.0
    dy = float(np.diff(y_stats)[0]) if y_stats.size > 1 else 0.0

    # sub-point offsets at cell centres of an s x s division
    frac = (np.arange(subsample) + 0.5) / subsample - 0.5
    ox, oy = np.meshgrid(frac * dx, frac * dy, indexing="xy")

    locator = TriangleLocator(x_grid, y_grid, triangles)
    X, Y = np.meshgrid(x_stats, y_stats, indexing="xy")

    eta = None if water_level is None else np.atleast_2d(np.asarray(water_level, dtype=float))
    n_time = 1 if eta is None else eta.shape[0]
    thickness = np.zeros((n_time,) + X.shape, dtype=float)
    in_domain = np.zeros(X.shape, dtype=bool)

    for k in range(ox.size):
        tri, weights = locator.locate(X + ox.flat[k], Y + oy.flat[k])
        in_domain |= tri != -1
        depth = locator.interpolate(water_depth, tri, weights)
        for t in range(n_time):
            level = 0.0 if eta is None else locator.interpolate(eta[t], tri, weights)
            wet = window.thickness(depth, level)
            thickness[t] += np.where(np.isnan(wet), 0.0, wet)
    thickness /= ox.size

    full = window.full_thickness
    if policy == "drop" and math.isfinite(full):
        thickness = np.where(np.isclose(thickness, full), thickness, 0.0)

    volume = np.asarray(cell_area, dtype=float) * thickness
    return (volume[0] if eta is None else volume), in_domain


# --------------------------------------------------------------------------
# reading chunks
# --------------------------------------------------------------------------

def _open_stats(path: Path, variable: str):
    """A chunk's statistics file, opened lazily, after checking it holds
    `variable`. Times are left as OceanTracker wrote them (seconds since 1970)."""
    import xarray as xr

    ds = xr.open_dataset(path, decode_times=False)
    if variable not in ds:
        found = ", ".join(map(str, ds.data_vars))
        ds.close()
        raise ConfigError(
            f"{path}: no {variable!r} variable. Was this chunk run with another "
            f"model.decay_mode? Found: {found}")
    return ds


def _read_group(ds, spec, variable: str, group: int, copies_per_particle: float = 1.0,
                drop_last_layers: int = 0) -> np.ndarray:
    """One release group of an open statistics file, as DNA copies per cell,
    shape (time, y, x).

    `variable` is `sum_dna_copies` (already copies) or `count` (particles,
    scaled by `copies_per_particle`); see `params.stats_variable`. A 3D
    statistic is summed over its layers less the last `drop_last_layers`.
    Only this group's slab is read from disk.
    """
    counts = np.asarray(ds[variable][:, group].values, dtype=np.float64)
    if variable == "count":
        counts = counts * float(copies_per_particle)
    if spec.kind == "gridded_3d":
        counts = counts[..., :_analysed_layers(spec, drop_last_layers)].sum(axis=-1)
    return counts


def _read_chunk(path: Path, spec, variable: str = "count", copies_per_particle: float = 1.0,
                drop_last_layers: int = 0) -> np.ndarray:
    """Every release group of one statistics file: (time, release_group, y, x).
    For tests and interactive use; `condense` reads one group at a time."""
    ds = _open_stats(path, variable)
    try:
        return np.stack([_read_group(ds, spec, variable, g, copies_per_particle,
                                     drop_last_layers)
                         for g in range(ds[variable].shape[1])], axis=1)
    finally:
        ds.close()


@dataclass
class _ChunkEntry:
    number: int
    path: Path
    names: list[str]
    first_source: int


def _survey_chunks(site: SiteConfig, profile: MachineProfile, spec, variable: str,
                   done: list[int]):
    """Each complete chunk's statistics file and release groups, and the output
    times, which every chunk must share. Reads headers only."""
    from edna_sampling.backends import chunk_dir, stats_file
    from edna_sampling.params import chunk_slice

    entries, times = [], None
    for n in done:
        path = stats_file(chunk_dir(site, profile, n), spec.name)
        if path is None:
            raise ConfigError(f"chunk {n}: no statistics file for {spec.name!r}")
        ds = _open_stats(path, variable)
        try:
            n_groups = int(ds[variable].shape[1])
            t = np.asarray(ds["time"].values, dtype=np.float64)
            names = ([str(v) for v in ds["release_group_names"].values]
                     if "release_group_names" in ds else None)
        finally:
            ds.close()
        sl = chunk_slice(site, n)
        if n_groups != sl.stop - sl.start:
            raise ConfigError(
                f"chunk {n} has {n_groups} release group(s), but this config puts "
                f"{sl.stop - sl.start} in it. Was it run with another "
                f"chunking.release_groups_per_chunk?")
        if names is None:
            names = [f"node_{sl.start + g:04d}" for g in range(n_groups)]
        if times is None:
            times = t
        elif t.shape != times.shape or not np.allclose(t, times):
            raise ConfigError(
                f"chunk {n} has other output times than chunk {done[0]} "
                f"({t.size} against {times.size}); these are not one run.")
        entries.append(_ChunkEntry(n, path, names, sl.start))
    return entries, times


# --------------------------------------------------------------------------
# condensing a run
# --------------------------------------------------------------------------

def condensed_path(site: SiteConfig, profile: MachineProfile,
                   statistic: str | None = None) -> Path:
    """Where `condense` writes one statistic's product: by default the one the
    analysis reads (`analysis.statistic`)."""
    from edna_sampling.params import root_output_dir
    spec = site.statistic(statistic)
    return root_output_dir(site, profile) / f"{site.run_name}_{spec.name}_condensed.nc"


def _grid_file(site, profile, first_chunk: Path) -> Path:
    from edna_sampling.params import root_output_dir
    from edna_sampling.pipeline import GRID_FILE

    shared = root_output_dir(site, profile) / GRID_FILE
    if shared.is_file():
        return shared
    if (first_chunk / GRID_FILE).is_file():
        return first_chunk / GRID_FILE          # a chunk's own copy, if it kept one
    raise ConfigError(
        f"no grid file: neither {shared} nor {first_chunk / GRID_FILE} exists. If the "
        f"chunks were copied from another machine, copy the run directory's "
        f"{GRID_FILE} too.")


def _water_level(site, profile, times, x_grid, y_grid, cache=None):
    """Surface elevation at the grid's nodes at `times`, from the hindcast."""
    from edna_sampling.pipeline import hindcast_files
    from edna_sampling.water_level import water_level_at

    key = tuple(np.round(times).astype(np.int64))
    if cache is not None and key in cache:
        return cache[key]
    eta = water_level_at(hindcast_files(site, profile), times, x_grid, y_grid,
                         reader_type=profile.hindcast(site.hindcast).reader_type)
    if cache is not None:
        cache[key] = eta
    return eta


def condense(site: SiteConfig, profile: MachineProfile, statistic: str | None = None, *,
             out: Path | None = None, subsample: int = 5, policy: str = "weight",
             tide_aware: bool | None = None, echo=print, _water_level_cache=None) -> Path:
    """Stitch one statistic of a run's chunks into one self-describing netCDF file.

    `statistic` names it; by default the one the analysis reads. `tide_aware`
    overrides `analysis.tide_aware`.

    Reads `grid000.nc` once rather than once per chunk: re-reading it is most of
    the hour the notebook's loader spent. It is the run directory's shared copy
    (see `pipeline.share_grid_file`) when there is one, else the first complete
    chunk's own.

    The product is written to `<out>.partial` and renamed when complete, so an
    interrupted condense never leaves a file that looks finished.
    """
    import netCDF4
    import xarray as xr

    from edna_sampling.backends import COMPLETE, chunk_dir, run_status
    from edna_sampling.mesh import TriangleLocator
    from edna_sampling.params import stats_variable

    spec = site.statistic(statistic)
    tide_aware = site.analysis.tide_aware if tide_aware is None else bool(tide_aware)
    drop = site.analysis.drop_last_layers if spec.kind == "gridded_3d" else 0
    variable = stats_variable(site)
    done = sorted(run_status(site, profile)[COMPLETE])
    if not done:
        raise ConfigError(
            f"{site.run_name}: no complete chunks to condense. Run the model first, "
            f"and check `edna status`.")
    if len(done) < site.n_chunks and echo:
        echo(f"  warning: condensing {len(done)} of {site.n_chunks} chunks; "
             f"missing {site.n_chunks - len(done)}")

    with xr.open_dataset(_grid_file(site, profile, chunk_dir(site, profile, done[0]))) as g:
        x_grid = g["x"].values[:, 0]
        y_grid = g["x"].values[:, 1]
        triangles = g["triangles"].values
        water_depth = g["water_depth"].values

    entries, times = _survey_chunks(site, profile, spec, variable, done)
    with xr.open_dataset(entries[0].path, decode_times=False) as ds:
        x_stats = ds["x"].values[0]
        y_stats = ds["y"].values[0]
        cell_area = ds["cell_area"].values[0]
    n_groups = sum(len(e.names) for e in entries)

    window = vertical_window(spec, drop)
    eta = None
    if tide_aware:
        eta = _water_level(site, profile, times, x_grid, y_grid, _water_level_cache)
    if echo:
        echo(f"  {spec.name}: {window.describe()}, "
             f"{'tide-aware' if tide_aware else 'still-water'} volume at "
             f"{subsample}x{subsample} sub-points, policy {policy}; "
             f"{n_groups} release group(s) in {len(entries)} chunk(s)")
    volume, in_domain = effective_volume(
        x_stats, y_stats, cell_area, x_grid, y_grid, triangles, water_depth, window,
        water_level=eta, subsample=subsample, policy=policy)
    if eta is None:
        volume = np.broadcast_to(volume, (times.size,) + volume.shape)

    # Mean bathymetric depth of each stats cell, carried so that a depth filter can
    # be applied - and re-applied differently - in post-processing. Filtering in
    # the model (`water_depth_min` on the statistic) bakes the choice into 400
    # chunks of output and cannot be undone without re-running.
    locator = TriangleLocator(x_grid, y_grid, triangles)
    _X, _Y = np.meshgrid(np.asarray(x_stats, float), np.asarray(y_stats, float), indexing="xy")
    centre = locator.locate(_X, _Y)
    cell_depth = locator.interpolate(water_depth, *centre)

    names = [name for e in entries for name in e.names]
    source_index = [e.first_source + g for e in entries for g in range(len(e.names))]
    data_vars = {
        "effective_volume": (("time", "y", "x"), np.asarray(volume, dtype=np.float32),
                             {"units": "m3", "long_name":
                              "water volume inside the statistic's vertical window per "
                              "stats cell"}),
        "cell_area": (("y", "x"), np.asarray(cell_area, dtype=np.float32), {"units": "m2"}),
        "in_domain": (("y", "x"), in_domain,
                      {"long_name": "stats cell intersects the model mesh"}),
        "cell_depth": (("y", "x"), cell_depth.astype(np.float32),
                       {"units": "m", "long_name":
                        "still-water bathymetric depth at the stats cell centre, "
                        "nan off the mesh"}),
        "source_index": (("release_group",), np.asarray(source_index, dtype=np.int32),
                         {"long_name": "index of the group's source in the run's "
                                       "release points"}),
    }
    encoding = {"effective_volume": _ZLIB}
    if eta is not None:
        level = np.stack([locator.interpolate(e, *centre) for e in eta]).astype(np.float32)
        data_vars["water_level"] = (("time", "y", "x"), level,
                                    {"units": "m", "long_name":
                                     "surface elevation above mean water level at the "
                                     "stats cell centre, from the hindcast"})
        encoding["water_level"] = _ZLIB

    time_coord = np.round(times).astype(np.int64).astype("datetime64[s]")
    ds = xr.Dataset(
        data_vars=data_vars,
        coords={"time": time_coord, "release_group": np.array(names, dtype=object),
                "x": x_stats, "y": y_stats},
        attrs={
            "format": "edna-condensed",
            "format_version": FORMAT_VERSION,
            "run_name": site.run_name,
            "config_fingerprint": site.fingerprint(),
            "statistic": spec.name,
            "statistic_kind": spec.kind,
            "window_reference": window.reference,
            "window_lo_m": window.lo,
            "window_hi_m": window.hi,
            "window_thickness_m": window.full_thickness,
            "tide_aware": int(tide_aware),
            "layers_dropped": drop,
            "partial_cell_policy": policy,
            "volume_subsample": subsample,
            "decay_mode": site.model.decay_mode,
            "statistics_variable": variable,
            "copies_per_particle": site.source.copies_per_particle,
            "n_chunks_condensed": len(done),
            "n_chunks_total": site.n_chunks,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
    )

    target = Path(out) if out is not None else condensed_path(site, profile, spec.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    ds.to_netcdf(partial, encoding=encoding)

    # The big field, one release group at a time, each (time, group) slab its own
    # compressed netCDF chunk: written per group here, read per time step by the
    # analysis, and never held whole in memory by either.
    vol = np.asarray(volume, dtype=np.float64)
    ny, nx = vol.shape[1:]
    j = 0
    with netCDF4.Dataset(partial, "a") as nc:
        conc_var = nc.createVariable(
            "conc_vert_avg", "f4", ("time", "release_group", "y", "x"),
            zlib=True, complevel=_ZLIB["complevel"], chunksizes=(1, 1, ny, nx),
            fill_value=False)
        conc_var.units = "copies m-3"
        conc_var.long_name = "eDNA concentration averaged over the statistic's vertical window"
        for e in entries:
            stats = _open_stats(e.path, variable)
            try:
                for g in range(len(e.names)):
                    counts = _read_group(stats, spec, variable, g,
                                         site.source.copies_per_particle, drop)
                    if counts.shape != vol.shape:
                        raise ConfigError(
                            f"chunk {e.number}: statistic {spec.name!r} has shape "
                            f"{counts.shape}, chunk {entries[0].number} {vol.shape}; "
                            f"these are not one run.")
                    with np.errstate(divide="ignore", invalid="ignore"):
                        c = np.where(vol > 0, counts / vol, 0.0)
                    conc_var[:, j, :, :] = np.nan_to_num(
                        c, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                    j += 1
                    if echo and j % 50 == 0:
                        echo(f"  {j}/{n_groups} release groups")
            finally:
                stats.close()
    os.replace(partial, target)
    return target


def condense_all(site: SiteConfig, profile: MachineProfile, statistics=None, *,
                 out_dir: Path | None = None, echo=print, **kwargs) -> list[Path]:
    """`condense` every statistic of a run (or those named in `statistics`), one
    product each. `out_dir` replaces the run's output directory; the file names
    stay the same. The water level is read from the hindcast once for all."""
    names = [s.name for s in site.stats] if statistics is None else list(statistics)
    for name in names:
        site.statistic(name)                 # an unknown name fails before any work
    cache: dict = {}
    written = []
    for name in names:
        out = None
        if out_dir is not None:
            out = Path(out_dir) / condensed_path(site, profile, name).name
        written.append(condense(site, profile, name, out=out, echo=echo,
                                _water_level_cache=cache, **kwargs))
    return written


def open_condensed(path):
    """Open a condensed product, refusing a format version this code cannot read."""
    import xarray as xr

    ds = xr.open_dataset(path)
    if ds.attrs.get("format") != "edna-condensed":
        ds.close()
        raise ConfigError(f"{path}: not an edna condensed product")
    version = int(ds.attrs.get("format_version", -1))
    if version != FORMAT_VERSION:
        ds.close()
        raise ConfigError(
            f"{path}: condensed format v{version}, but this code reads v{FORMAT_VERSION}. "
            f"Re-run `edna condense`.")
    return ds
