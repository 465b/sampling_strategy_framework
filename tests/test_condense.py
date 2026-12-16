"""The condense stage: effective volume, and the format contract.

Geometry is checked on hand-built meshes where the right answer is known by
inspection, rather than on model output.
"""

import math

import numpy as np
import pytest

from edna_sampling.condense import (FORMAT_VERSION, VerticalWindow, _read_chunk,
                                    effective_volume, vertical_window)
from edna_sampling.config import ConfigError, StatsSpec


def _flat_mesh(depth, half=10.0, n=6):
    """A square mesh spanning [-half, half]^2 with a constant or callable depth."""
    g = np.linspace(-half, half, n)
    X, Y = np.meshgrid(g, g, indexing="xy")
    x, y = X.ravel(), Y.ravel()
    tris = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1
            tris += [[a, b, d], [a, d, c]]
    wd = np.full(x.shape, float(depth)) if not callable(depth) else depth(x, y)
    return x, y, np.array(tris), wd


def _one_cell(x_grid, y_grid, tris, wd, tow, **kw):
    """Effective volume of a single 2x2-unit stats cell at the origin."""
    area = np.array([[4.0]])
    vol, inside = effective_volume([0.0], [0.0], area, x_grid, y_grid, tris, wd, tow, **kw)
    return float(vol[0, 0]), bool(inside[0, 0])


def test_deep_water_gives_area_times_tow_depth():
    """Where the water is deeper than the tow window the answer is exact and the
    old staircase was already right."""
    x, y, tris, wd = _flat_mesh(100.0)
    vol, inside = _one_cell(x, y, tris, wd, tow=19.0)
    assert inside
    assert vol == pytest.approx(4.0 * 19.0, rel=1e-6)


def test_water_shallower_than_the_tow_window_limits_the_volume():
    x, y, tris, wd = _flat_mesh(5.0)
    vol, _ = _one_cell(x, y, tris, wd, tow=19.0)
    assert vol == pytest.approx(4.0 * 5.0, rel=1e-6)


def test_a_sloping_cell_gets_its_mean_thickness_not_a_staircase():
    """Depth ramps 0..20 m across the domain, so a cell centred at the origin
    averages the true wet thickness rather than snapping to whole metres."""
    x, y, tris, wd = _flat_mesh(lambda x, y: np.clip(10.0 + x, 0.0, None), half=10.0, n=21)
    vol, _ = _one_cell(x, y, tris, wd, tow=19.0, subsample=9)
    assert vol == pytest.approx(4.0 * 10.0, rel=0.02)   # mean depth at x=0 is 10 m


def test_drop_policy_zeroes_a_cell_that_is_not_fully_covered():
    """The conservative sensitivity check: anything not full-thickness is dropped."""
    x, y, tris, wd = _flat_mesh(5.0)
    weighted, _ = _one_cell(x, y, tris, wd, tow=19.0, policy="weight")
    dropped, _ = _one_cell(x, y, tris, wd, tow=19.0, policy="drop")
    assert weighted > 0
    assert dropped == 0.0


def test_drop_policy_keeps_a_fully_covered_cell():
    x, y, tris, wd = _flat_mesh(100.0)
    dropped, _ = _one_cell(x, y, tris, wd, tow=19.0, policy="drop")
    assert dropped == pytest.approx(4.0 * 19.0, rel=1e-6)


def test_cells_outside_the_mesh_get_no_volume():
    x, y, tris, wd = _flat_mesh(100.0, half=1.0)
    area = np.array([[4.0]])
    vol, inside = effective_volume([50.0], [50.0], area, x, y, tris, wd, 19.0)
    assert vol[0, 0] == 0.0
    assert not inside[0, 0]


def test_a_mesh_with_overlapping_triangles_still_gives_a_volume(folded_mesh):
    """The SHYFEM Venice grid has one element folded over its neighbours, which
    made matplotlib's trifinder refuse the whole mesh and stopped `condense`.
    These are those four elements, scaled, with the stats cell in the overlap."""
    x, y, tris = folded_mesh
    wd = np.full(6, 10.0)
    vol, inside = effective_volume([9.75], [-2.36], np.array([[1.0]]), x, y, tris, wd, 19.0)
    assert inside[0, 0]
    assert vol[0, 0] == pytest.approx(10.0)


@pytest.mark.parametrize("policy,match", [("nearest", "weight"), ("", "weight")])
def test_unknown_partial_cell_policy_is_rejected(policy, match):
    x, y, tris, wd = _flat_mesh(100.0)
    with pytest.raises(ConfigError, match=match):
        _one_cell(x, y, tris, wd, tow=19.0, policy=policy)


# --- the vertical window is read from whichever statistic kind is configured --

def _spec(**kw):
    base = dict(name="s", kind="gridded_2d", grid_center=(0.0, 0.0), rows=2, cols=2,
                span=(1.0, 1.0))
    base.update(kw)
    return StatsSpec(**base)


def _spec_3d(mode="surface", z_min=0.0, z_max=20.0, layers=20):
    return _spec(kind="gridded_3d", layers=layers, z_min=z_min, z_max=z_max,
                 vertical_range_measured_relative_to=mode)


def test_window_of_a_2d_statistic_is_its_near_seasurface():
    assert vertical_window(_spec(near_seasurface=19.0)) == VerticalWindow("surface", 0, 19)


def test_window_of_a_2d_statistic_is_its_near_seabed():
    assert vertical_window(_spec(near_seabed=4.0)) == VerticalWindow("bed", 0, 4)


def test_window_of_a_2d_statistic_is_its_z_range():
    """This used to fall through to the whole column, so a z_range statistic was
    divided by the full depth rather than by the slice it counted in."""
    assert vertical_window(_spec(z_range=(-10.0, -2.0))) == VerticalWindow("geoid", -10, -2)


def test_a_2d_statistic_with_no_vertical_selection_is_a_whole_column_tow():
    """A gridded_2d with no near_seasurface/near_seabed/z_range counts every
    particle in the column, so the window is the full column depth."""
    w = vertical_window(_spec())
    assert w.reference == "column"
    assert w.full_thickness == math.inf


def test_window_of_a_3d_statistic_is_all_its_layers_by_default():
    assert vertical_window(_spec_3d()).full_thickness == 20.0


def test_window_of_a_3d_statistic_leaves_out_the_dropped_layers():
    """20 layers over 0-20 m, the last one dropped (`analysis.drop_last_layers:
    1`) -> layers 0..18 -> 19 m, matching a 2D statistic with a 19 m window.
    This equality is what lets a 3D run and its 2D twin be compared."""
    assert vertical_window(_spec_3d(), drop_last_layers=1) == VerticalWindow("surface", 0, 19)
    with pytest.raises(ConfigError, match="leaves no layer"):
        vertical_window(_spec_3d(), drop_last_layers=20)


@pytest.mark.parametrize("mode,reference,expected", [
    ("surface", "surface", (2.0, 7.0)),     # 2-7 m below the surface
    ("bottom", "bed", (2.0, 7.0)),          # 2-7 m above the bed
    ("geoid", "geoid", (-8.0, -3.0)),       # z -8 to -3
])
def test_window_of_a_3d_statistic_is_in_its_own_frame(mode, reference, expected):
    """Layer 0 sits at z_min in every frame, so the kept layers start there."""
    z_min, z_max = (2.0, 12.0) if mode != "geoid" else (-8.0, 2.0)
    w = vertical_window(_spec_3d(mode, z_min, z_max, layers=10), drop_last_layers=5)
    assert (w.reference, w.lo, w.hi) == (reference, *expected)


# --- the thickness of water in a window, with and without tide ---------------

def test_whole_column_follows_the_tide():
    w = VerticalWindow("column")
    assert w.thickness(10.0, 1.5) == pytest.approx(11.5)
    assert w.thickness(10.0, -1.5) == pytest.approx(8.5)
    assert w.thickness(1.0, -2.0) == 0.0            # dry: never negative


@pytest.mark.parametrize("reference", ["surface", "bed"])
def test_a_window_from_the_surface_or_bed_is_cut_off_where_the_water_ends(reference):
    """The near-seabed check: a 2 m layer is 2 m wherever the water is deeper, and
    only as thick as the water where it is not - at low tide that is less."""
    w = VerticalWindow(reference, 0.0, 2.0)
    assert w.thickness(10.0, 0.0) == pytest.approx(2.0)
    assert w.thickness(1.5, 0.3) == pytest.approx(1.8)
    assert w.thickness(1.5, -0.3) == pytest.approx(1.2)
    # a band starting below the surface / above the bed
    assert VerticalWindow(reference, 1.0, 3.0).thickness(2.5, 0.0) == pytest.approx(1.5)


def test_a_fixed_z_window_is_the_overlap_with_the_water():
    w = VerticalWindow("geoid", -10.0, -2.0)
    assert w.thickness(20.0, 0.5) == pytest.approx(8.0)     # whole slice submerged
    assert w.thickness(5.0, 0.0) == pytest.approx(3.0)      # bed at -5 cuts it
    assert w.thickness(20.0, -3.0) == pytest.approx(7.0)    # surface at -3 cuts it
    assert w.thickness(1.0, 0.0) == 0.0                     # bed above the slice


def test_a_float_window_is_a_tow_below_the_surface():
    x, y, tris, wd = _flat_mesh(100.0)
    assert _one_cell(x, y, tris, wd, tow=19.0)[0] == pytest.approx(
        _one_cell(x, y, tris, wd, tow=VerticalWindow("surface", 0.0, 19.0))[0])


def test_a_water_level_gives_a_volume_per_time():
    x, y, tris, wd = _flat_mesh(12.0)
    eta = np.array([np.full(x.size, 0.5), np.full(x.size, -1.0)])
    vol, inside = effective_volume([0.0], [0.0], np.array([[4.0]]), x, y, tris, wd,
                                   VerticalWindow("column"), water_level=eta)
    assert vol.shape == (2, 1, 1)
    assert vol[:, 0, 0] == pytest.approx([4.0 * 12.5, 4.0 * 11.0])
    near_bed, _ = effective_volume([0.0], [0.0], np.array([[4.0]]), x, y, tris, wd,
                                   VerticalWindow("bed", 0.0, 2.0), water_level=eta)
    assert near_bed[:, 0, 0] == pytest.approx([8.0, 8.0])


def test_a_varying_water_level_is_averaged_over_the_cell():
    """The surface is interpolated at the same sub-points as the bathymetry, so a
    cell gets its mean water level, not the one at its centre. Here the surface
    has a kink at the centre of the cell at x = 1, where it is 0."""
    x, y, tris, wd = _flat_mesh(12.0, half=10.0, n=21)
    eta = (0.5 * np.abs(x - 1.0))[np.newaxis, :]
    vol, _ = effective_volume([-1.0, 1.0], [0.0], np.array([[4.0, 4.0]]), x, y, tris, wd,
                              VerticalWindow("column"), water_level=eta, subsample=9)
    offsets = 2.0 * ((np.arange(9) + 0.5) / 9 - 0.5)
    mean_eta = 0.5 * np.abs(offsets).mean()
    assert vol[0, 0, 1] == pytest.approx(4.0 * (12.0 + mean_eta), rel=1e-9)
    assert mean_eta > 0.2                           # the centre value would be 0


def test_drop_policy_follows_the_tide():
    """A 2 m near-bed window in 2.5 m of water is full at high water and not at
    low water, so `drop` keeps the cell at one time only."""
    x, y, tris, wd = _flat_mesh(2.5)
    eta = np.array([np.full(x.size, 0.0), np.full(x.size, -1.0)])
    vol, _ = effective_volume([0.0], [0.0], np.array([[4.0]]), x, y, tris, wd,
                              VerticalWindow("bed", 0.0, 2.0), water_level=eta,
                              policy="drop")
    assert vol[:, 0, 0] == pytest.approx([8.0, 0.0])


def test_an_unbounded_window_gives_the_full_column_volume():
    x, y, tris, wd = _flat_mesh(12.0)
    vol, inside = _one_cell(x, y, tris, wd, tow=math.inf)
    assert inside
    assert vol == pytest.approx(4.0 * 12.0, rel=1e-6)


def test_drop_policy_keeps_everything_when_the_window_is_unbounded():
    """`drop` zeroes cells the window does not fully cover. Nothing fails that
    test when the window is the whole column, so it must not zero the grid -
    np.isclose(x, inf) is False for every finite x."""
    x, y, tris, wd = _flat_mesh(12.0)
    weighted, _ = _one_cell(x, y, tris, wd, tow=math.inf, policy="weight")
    dropped, _ = _one_cell(x, y, tris, wd, tow=math.inf, policy="drop")
    assert dropped == weighted == pytest.approx(4.0 * 12.0, rel=1e-6)


def test_format_version_is_checked_on_read(tmp_path):
    """A stale product should say so, not fail three functions later."""
    import xarray as xr
    from edna_sampling.condense import open_condensed

    p = tmp_path / "old.nc"
    xr.Dataset({"a": ("x", [1.0])},
               attrs={"format": "edna-condensed",
                      "format_version": FORMAT_VERSION + 1}).to_netcdf(p)
    with pytest.raises(ConfigError, match="Re-run `edna condense`"):
        open_condensed(p)


def test_a_foreign_netcdf_is_rejected(tmp_path):
    import xarray as xr
    from edna_sampling.condense import open_condensed

    p = tmp_path / "other.nc"
    xr.Dataset({"a": ("x", [1.0])}).to_netcdf(p)
    with pytest.raises(ConfigError, match="not an edna condensed product"):
        open_condensed(p)


# --- reading a chunk: copies either way --------------------------------------

def _stats_file(path, count, copies=None):
    import xarray as xr
    dims = ("time_dim", "release_group_dim", "row_y_dim", "col_x_dim")
    data = {"count": (dims, count), "time": (("time_dim",), np.arange(count.shape[0]))}
    if copies is not None:
        data["sum_dna_copies"] = (dims, copies)
    xr.Dataset(data).to_netcdf(path)
    return path


def _spec_2d():
    return StatsSpec.from_dict({"name": "s", "kind": "gridded_2d", "grid_center": [0, 0],
                                "rows": 2, "cols": 2, "span": [1, 1]}, 0)


def test_copies_mode_reads_the_summed_copies(tmp_path):
    count = np.ones((2, 1, 2, 2))
    copies = np.full((2, 1, 2, 2), 937.0)       # particles have lost copies
    p = _stats_file(tmp_path / "s.nc", count, copies)
    counts = _read_chunk(p, _spec_2d(), "sum_dna_copies", copies_per_particle=1000)
    assert counts.shape == (2, 1, 2, 2)
    assert np.all(counts == 937.0)


def test_particles_mode_scales_counts_to_copies(tmp_path):
    p = _stats_file(tmp_path / "s.nc", np.full((2, 1, 2, 2), 3.0))
    counts = _read_chunk(p, _spec_2d(), "count", copies_per_particle=1000)
    assert np.all(counts == 3000.0)


def test_a_chunk_from_the_other_decay_mode_is_named(tmp_path):
    p = _stats_file(tmp_path / "s.nc", np.ones((2, 1, 2, 2)))
    with pytest.raises(ConfigError, match="decay_mode"):
        _read_chunk(p, _spec_2d(), "sum_dna_copies")


def test_a_3d_chunk_is_summed_over_the_layers_not_dropped(tmp_path):
    """Layer k holds 10**k particles, so the sum shows exactly which were kept."""
    import xarray as xr
    count = np.broadcast_to(10.0 ** np.arange(4), (2, 1, 2, 2, 4)).copy()
    dims = ("time_dim", "release_group_dim", "row_y_dim", "col_x_dim", "z_dim")
    p = tmp_path / "s.nc"
    xr.Dataset({"count": (dims, count),
                "time": (("time_dim",), np.arange(2))}).to_netcdf(p)
    spec = StatsSpec.from_dict({"name": "s", "kind": "gridded_3d", "grid_center": [0, 0],
                                "rows": 2, "cols": 2, "span": [1, 1], "layers": 4,
                                "z_min": 0, "z_max": 4,
                                "vertical_range_measured_relative_to": "surface"}, 0)
    assert np.all(_read_chunk(p, spec, "count") == 1111.0)
    assert np.all(_read_chunk(p, spec, "count", drop_last_layers=1) == 111.0)


def test_a_chunk_with_several_groups_keeps_them_apart(tmp_path):
    count = np.stack([np.full((2, 2, 2), 1.0), np.full((2, 2, 2), 5.0)], axis=1)
    p = _stats_file(tmp_path / "s.nc", count)
    counts = _read_chunk(p, _spec_2d(), "count", copies_per_particle=10)
    assert counts.shape == (2, 2, 2, 2)
    assert np.all(counts[:, 0] == 10.0) and np.all(counts[:, 1] == 50.0)
