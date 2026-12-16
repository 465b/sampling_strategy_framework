# Changelog

## Unreleased

### Condense

- **One product per statistic.** `edna condense` writes
  `<run>_<stat>_condensed.nc` for every statistic, each on its own grid.
  `--statistic NAME` (repeatable) picks which, and `--out-dir` replaces `--out`.
  `edna all` condenses all of them (`--condensed-dir` replaces `--condensed-out`)
  and makes figures for `analysis.statistic`. `edna figures --statistic NAME`
  analyses another one. Figures go to `figures/<stat>/`.
- **Tide-aware volumes.** `analysis.tide_aware` is on by default;
  `edna condense --tide on|off` overrides it. The new `water_level.py` reads
  SCHISM `elev` or SHYFEM `water_level` at the stats output times. It decodes
  time the way OceanTracker does (any time-zone suffix is ignored) and checks
  node order against `grid000.nc`. Condense now needs the hindcast on the
  machine where it runs.
- **Exact vertical windows.** `VerticalWindow` (whole column, below the
  surface, above the bed, or a fixed z range) gives each statistic's water
  thickness for depth H and water level η.
- **Low memory.** `conc_vert_avg` is written one release group at a time into
  netCDF chunks of (1, 1, ny, nx), so memory stays at a few grids. The file is
  written as `.partial` and renamed once complete.
- **Several sources per chunk.** A chunk may hold any number of release
  groups. A chunk whose count disagrees with
  `chunking.release_groups_per_chunk` is refused.

### Fixes

- `z_range` statistics were divided by the whole water column, not by their
  z range.
- 3D `geoid` windows were treated as if measured from the surface, and
  `z_min > 0` was ignored.
- Statistics files are matched by exact name (`backends.stats_file`). The old
  `stats_*<name>.nc` glob also matched e.g. `near_full` for `full`.

### Breaking

- Condensed format v3. `effective_volume` is now (time, y, x), there are new
  `source_index` and `water_level` variables, and `window_*` attributes replace
  `tow_depth_m`. v2 products must be re-condensed.
- CLI options renamed: `condense --out` → `--out-dir`, and
  `all --condensed-out` → `--condensed-dir`.
