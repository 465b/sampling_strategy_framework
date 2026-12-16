"""The hindcast's water level at given times, for tide-aware volumes.

`condense` divides each cell's DNA count by the volume of water the statistic
counted in. With the free surface at elevation eta and the bed at -H, that volume
depends on the tide: the whole column is H + eta thick, not H. This module reads
eta at the nodes of the hindcast's mesh, at the statistics' output times.

Like the release-point flooded-fraction mask, this reads the hindcast directly
rather than through OceanTracker, so it is format-specific. SCHISM (`elev`) and
SHYFEM (`water_level`) are supported; any other format fails with a message that
names the switch which turns tide-awareness off (`analysis.tide_aware: false`).

Times follow OceanTracker's convention, so they line up with the statistics: the
reference date in the time variable's units is read as is, and any time zone
suffix is ignored - as OceanTracker's readers ignore it. A SCHISM file whose time
units say "seconds since 2018-01-01 00:00:00 +1200" therefore starts at
2018-01-01T00:00 in both, although `xarray` would decode it to 2017-12-31T12:00.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from edna_sampling.config import ConfigError

__all__ = ["decode_time", "detect_water_level_format", "water_level_at"]

#: water-level variable of each supported format
_VARIABLE = {"schism": "elev", "shyfem": "water_level"}

#: what OceanTracker's SHYFEM reader substitutes for a NaN (dry) water level:
#: the bed plus this much, in m (see release_points)
_SHYFEM_DRY_WATER_LEVEL_ABOVE_BED = 0.05

#: how close a requested time has to be to a record to count as on it, in s
_TIME_TOLERANCE = 1.0


def decode_time(time) -> np.ndarray:
    """A hindcast time variable as seconds since 1970-01-01, OceanTracker's way.

    `time` is an undecoded xarray variable (opened with `decode_times=False`).
    The units must read "<unit> since <date>[ <time>][ <zone>]"; the zone is
    dropped. Old SCHISM files without such units carry a `base_date` attribute
    instead ("2018 1 1 0.00 -12.00": year, month, day, hour, zone), which is
    read the same way OceanTracker's SCHISM reader reads it.
    """
    values = np.asarray(time.values, dtype=np.float64)
    units = str(time.attrs.get("units", ""))
    if " since " in units:
        unit, date = units.split(" since ", 1)
        scale = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0,
                 "days": 86400.0}.get(unit.strip().lower())
        if scale is None:
            raise ConfigError(f"time units {units!r}: unknown unit {unit.strip()!r}")
        fields = date.split("+")[0].split()
        stamp = fields[0]
        if len(fields) > 1 and fields[1][:1].isdigit():
            stamp = f"{fields[0]}T{fields[1]}"
        try:
            d0 = np.datetime64(stamp, "s").astype(np.float64)
        except ValueError as exc:
            raise ConfigError(f"time units {units!r}: cannot read the date") from exc
        return d0 + values * scale
    if "base_date" in time.attrs:
        s = str(time.attrs["base_date"]).split()
        d0 = np.datetime64(f"{int(s[0])}-{int(s[1]):02d}-{int(s[2]):02d}", "s")
        return d0.astype(np.float64) + float(s[3]) * 3600.0 + values
    raise ConfigError(f"time variable has neither 'units' with 'since' nor 'base_date'")


def detect_water_level_format(path, reader_type=None) -> str:
    """`schism` or `shyfem`: the profile's `reader_type` if set, else whichever
    format's water-level variables the file has."""
    import xarray as xr

    if reader_type is not None:
        return reader_type
    with xr.open_dataset(path, decode_times=False) as ds:
        if "water_level" in ds and "total_depth" in ds:
            return "shyfem"
        if "elev" in ds:
            return "schism"
        found = ", ".join(map(str, ds.data_vars))
    raise ConfigError(
        f"{path} has no water level this package can read (SCHISM `elev`, or SHYFEM "
        f"`water_level` with `total_depth`). Found: {found}.\n"
        f"  Tide-aware volumes read the water level from the hindcast directly. Set "
        f"`analysis.tide_aware: false` to use the still-water depth instead.")


def _check_nodes(ds, path, fmt, node_x, node_y):
    """The water level is matched to the mesh by node index, so the hindcast's
    nodes must be the mesh's, in the same order. Checked on the coordinates
    where the file has them."""
    var = ds[_VARIABLE[fmt]]
    n = var.shape[-1]
    if n != len(node_x):
        raise ConfigError(
            f"{path} has {n} nodes but the model's grid has {len(node_x)}. The water "
            f"level must come from the hindcast the model ran on.")
    names = {"schism": ("SCHISM_hgrid_node_x", "SCHISM_hgrid_node_y"),
             "shyfem": ("longitude", "latitude")}[fmt]
    if all(v in ds for v in names):
        fx, fy = (np.asarray(ds[v].values, dtype=float).ravel() for v in names)
        scale = max(np.ptp(node_x), np.ptp(node_y), 1e-12)
        off = max(np.abs(fx - node_x).max(), np.abs(fy - node_y).max())
        if off > 1e-6 * scale:
            raise ConfigError(
                f"the nodes of {path} are not the model grid's (largest offset "
                f"{off:.3g}). The water level must come from the hindcast the model "
                f"ran on, read in the same node order.")


def _bed(ds):
    """SHYFEM bed elevation per node (negative down), from the first record."""
    depth = np.asarray(ds["total_depth"].values, dtype=float)
    return -(depth[0] if depth.ndim == 2 else depth)


def water_level_at(paths, times, node_x, node_y, *, reader_type=None) -> np.ndarray:
    """Water level (m above mean water level) at every node, at each of `times`.

    `paths` are the hindcast files in time order (`pipeline.hindcast_files`),
    `times` seconds since 1970 as the statistics write them, and `node_x`,
    `node_y` the model grid's nodes (grid000.nc), whose order the files must
    share. Returns a (len(times), n_nodes) array.

    A time between two records is interpolated linearly; a time outside the
    record is an error, not an extrapolation. Only the records needed are read.
    """
    import xarray as xr

    paths = [str(p) for p in paths]
    if not paths:
        raise ConfigError("no hindcast files to read the water level from")
    times = np.atleast_1d(np.asarray(times, dtype=np.float64))
    node_x = np.asarray(node_x, dtype=float).ravel()
    node_y = np.asarray(node_y, dtype=float).ravel()
    fmt = detect_water_level_format(paths[0], reader_type)
    if fmt not in _VARIABLE:
        raise ConfigError(f"unknown water-level format {fmt!r}; expected schism or shyfem")

    # the record's time axis, file by file
    rec_file, rec_index, rec_time = [], [], []
    for i, p in enumerate(paths):
        with xr.open_dataset(p, decode_times=False) as ds:
            if i == 0:
                _check_nodes(ds, p, fmt, node_x, node_y)
            t = decode_time(ds["time"])
        rec_file += [i] * t.size
        rec_index += list(range(t.size))
        rec_time.append(t)
    rec_time = np.concatenate(rec_time)
    order = np.argsort(rec_time, kind="stable")
    rec_time = rec_time[order]
    rec_file = np.asarray(rec_file)[order]
    rec_index = np.asarray(rec_index)[order]

    lo_t, hi_t = rec_time[0], rec_time[-1]
    outside = (times < lo_t - _TIME_TOLERANCE) | (times > hi_t + _TIME_TOLERANCE)
    if outside.any():
        fmt_t = lambda s: str(np.datetime64(int(round(s)), "s"))     # noqa: E731
        raise ConfigError(
            f"the statistics have output times ({fmt_t(times[outside][0])}) outside the "
            f"hindcast's record ({fmt_t(lo_t)} to {fmt_t(hi_t)}), so the water level "
            f"there is unknown. Check the profile's hindcast entry.")

    # each requested time as a weighted pair of records
    hi = np.clip(np.searchsorted(rec_time, times, side="left"), 0, rec_time.size - 1)
    lo = np.clip(hi - 1, 0, rec_time.size - 1)
    exact_hi = np.abs(rec_time[hi] - times) <= _TIME_TOLERANCE
    lo = np.where(exact_hi, hi, lo)
    span = rec_time[hi] - rec_time[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        w_hi = np.where(span > 0, (times - rec_time[lo]) / span, 1.0)
    w_hi = np.clip(w_hi, 0.0, 1.0)

    needed = np.unique(np.concatenate([lo, hi]))
    by_file = defaultdict(list)
    for r in needed:
        by_file[int(rec_file[r])].append(int(r))
    records = {}
    for f, recs in by_file.items():
        with xr.open_dataset(paths[f], decode_times=False) as ds:
            level = np.asarray(ds[_VARIABLE[fmt]].isel(time=[int(rec_index[r]) for r in recs])
                               .values, dtype=np.float64)
            if fmt == "shyfem":
                bed = _bed(ds)
                level = np.where(np.isnan(level),
                                 bed[np.newaxis, :] + _SHYFEM_DRY_WATER_LEVEL_ABOVE_BED, level)
        for r, row in zip(recs, level.reshape(len(recs), -1)):
            records[r] = row

    out = np.empty((times.size, node_x.size), dtype=np.float64)
    for k in range(times.size):
        out[k] = (1.0 - w_hi[k]) * records[int(lo[k])] + w_hi[k] * records[int(hi[k])]
    return out
