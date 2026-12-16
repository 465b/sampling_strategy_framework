"""The always-flooded mask behind `release_points.min_flooded_fraction`.

It is the one step that reads wet/dry state from hindcast files directly, once
per format (SCHISM's `wetdry_node`, SHYFEM's water level and total depth). Both
formats must apply the same rule, the one OceanTracker uses for dry cells: a
triangle is wet at a time step only if all three of its nodes are.

Everything here runs on a 3 x 3 node synthetic mesh written to tiny NetCDF
files, so no hindcast is needed.
"""

import numpy as np
import pytest
import xarray as xr
from shapely.geometry import Polygon, box

from edna_sampling.mesh import Mesh
from edna_sampling.release_points import (_flooded_fraction_polygon,
                                          detect_flooded_fraction_reader)

# 3 x 3 nodes on the unit square, numbered row by row from the bottom left:
#
#   6 - 7 - 8
#   | / | / |
#   3 - 4 - 5
#   | / | / |
#   0 - 1 - 2
#
# Eight triangles of area 1/8 each. Corner node 2 is in one triangle, (1, 2, 5);
# corner node 0 in two; centre node 4 in six.
_X = np.array([0.0, 0.5, 1.0] * 3)
_Y = np.repeat([0.0, 0.5, 1.0], 3)
_TRIS = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
                  [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7]])
_DEPTH = np.full(9, 5.0)
_BBOX = box(-1, -1, 2, 2)
_TRI_AREA = 1 / 8


@pytest.fixture
def mesh():
    return Mesh(node_x=_X.copy(), node_y=_Y.copy(), triangles=_TRIS.copy(),
                water_depth=_DEPTH.copy())


def _write_shyfem(path, water_level, depth=_DEPTH, x=_X, y=_Y):
    """A SHYFEM-like file: nodal water level over time, static total depth."""
    xr.Dataset(
        {"water_level": (("time", "node"), np.asarray(water_level, dtype=float)),
         "total_depth": (("node",), np.asarray(depth, dtype=float)),
         "longitude": (("node",), x),
         "latitude": (("node",), y)},
    ).to_netcdf(path)
    return str(path)


def _write_schism(path, node_wet):
    """A SCHISM-like file: `wetdry_node` is 1 where dry, 0 where wet; faces are
    1-based and padded to four columns, as SCHISM writes them."""
    faces = np.column_stack([_TRIS + 1, np.full(len(_TRIS), -1)])
    xr.Dataset(
        {"SCHISM_hgrid_node_x": (("node",), _X),
         "SCHISM_hgrid_node_y": (("node",), _Y),
         "SCHISM_hgrid_face_nodes": (("face", "four"), faces),
         "wetdry_node": (("time", "node"), (~np.asarray(node_wet)).astype(np.int8))},
    ).to_netcdf(path)
    return str(path)


def _level_with_node_dry(n_time, node, dry_steps):
    """Water level 0 everywhere, except `node` falls dry at `dry_steps`."""
    wl = np.zeros((n_time, 9))
    wl[dry_steps, node] = -_DEPTH[node]          # total depth 0 < 0.25 m
    return wl


def _shyfem_region(mesh, paths, mff, **kw):
    return _flooded_fraction_polygon("shyfem", paths, mff, _BBOX, mesh=mesh, **kw)


# --- SHYFEM ------------------------------------------------------------------

def test_shyfem_all_wet_keeps_the_whole_mesh(mesh, tmp_path):
    p = _write_shyfem(tmp_path / "a.nc", np.zeros((4, 9)))
    assert _shyfem_region(mesh, [p], 1.0).area == pytest.approx(1.0)


def test_shyfem_a_dry_corner_node_removes_only_its_triangle(mesh, tmp_path):
    p = _write_shyfem(tmp_path / "a.nc", _level_with_node_dry(4, node=2, dry_steps=[2]))
    assert _shyfem_region(mesh, [p], 1.0).area == pytest.approx(1 - _TRI_AREA)


def test_shyfem_flooded_fraction_is_counted_per_time_step(mesh, tmp_path):
    """Node 4 dry at 1 of 4 steps: its six triangles are wet 75 % of the time."""
    p = _write_shyfem(tmp_path / "a.nc", _level_with_node_dry(4, node=4, dry_steps=[1]))
    assert _shyfem_region(mesh, [p], 1.0).area == pytest.approx(2 * _TRI_AREA)
    assert _shyfem_region(mesh, [p], 0.75).area == pytest.approx(1.0)


def test_shyfem_a_triangle_is_dry_when_any_node_is(mesh, tmp_path):
    """Nodes 0 and 4 each dry half the time, never together: each node is wet
    50 % of the time, but the two triangles holding both, (0, 1, 4) and
    (0, 4, 3), are never wet. This is where a per-node rule (which keeps the
    whole mesh here) and OceanTracker's per-cell rule disagree."""
    wl = np.zeros((4, 9))
    wl[[0, 1], 0] = -_DEPTH[0]
    wl[[2, 3], 4] = -_DEPTH[4]
    p = _write_shyfem(tmp_path / "a.nc", wl)
    region = _shyfem_region(mesh, [p], 0.5)
    # the other six triangles touch node 4 alone, so are wet half the time
    assert region.area == pytest.approx(1 - 2 * _TRI_AREA)
    for i in (0, 1):
        assert not region.contains(Polygon(_np_tri(i)).centroid)


def test_shyfem_counts_time_steps_across_files(mesh, tmp_path):
    a = _write_shyfem(tmp_path / "a.nc", np.zeros((3, 9)))
    b = _write_shyfem(tmp_path / "b.nc", _level_with_node_dry(1, node=4, dry_steps=[0]))
    # node 4 dry at 1 of 4 steps overall
    assert _shyfem_region(mesh, [a, b], 0.75).area == pytest.approx(1.0)
    assert _shyfem_region(mesh, [a, b], 0.8).area == pytest.approx(2 * _TRI_AREA)


def test_shyfem_nan_water_level_is_dry(mesh, tmp_path):
    """OceanTracker sets a NaN water level to bed + 0.05 m, below the 0.25 m
    minimum, so a NaN node is dry."""
    wl = np.zeros((2, 9))
    wl[0, 2] = np.nan
    p = _write_shyfem(tmp_path / "a.nc", wl)
    assert _shyfem_region(mesh, [p], 1.0).area == pytest.approx(1 - _TRI_AREA)


def test_shyfem_minimum_total_water_depth_is_honoured(mesh, tmp_path):
    """Node 2 has 0.5 m of water: wet at OceanTracker's default 0.25 m, dry at 1 m."""
    wl = np.zeros((2, 9))
    wl[:, 2] = -_DEPTH[2] + 0.5
    p = _write_shyfem(tmp_path / "a.nc", wl)
    assert _shyfem_region(mesh, [p], 1.0).area == pytest.approx(1.0)
    assert _shyfem_region(mesh, [p], 1.0, minimum_total_water_depth=1.0).area \
        == pytest.approx(1 - _TRI_AREA)


def test_shyfem_mesh_in_a_different_node_order_is_rejected(mesh, tmp_path):
    """The triangles index the files' nodes, so a mesh whose nodes are in
    another order would silently mask the wrong cells."""
    order = np.random.default_rng(0).permutation(9)
    p = _write_shyfem(tmp_path / "a.nc", np.zeros((2, 9)), x=_X[order], y=_Y[order])
    with pytest.raises(ValueError, match="not in the order"):
        _shyfem_region(mesh, [p], 1.0)


def test_shyfem_mesh_with_a_different_node_count_is_rejected(tmp_path):
    small = Mesh(node_x=_X[:6], node_y=_Y[:6], triangles=_TRIS[:4],
                 water_depth=_DEPTH[:6])
    p = _write_shyfem(tmp_path / "a.nc", np.zeros((2, 9)))
    with pytest.raises(ValueError, match="9 nodes but the mesh has 6"):
        _shyfem_region(small, [p], 1.0)


def test_shyfem_missing_variables_are_named(mesh, tmp_path):
    p = tmp_path / "a.nc"
    xr.Dataset({"water_level": (("time", "node"), np.zeros((2, 9)))}).to_netcdf(p)
    with pytest.raises(ValueError, match="total_depth"):
        _shyfem_region(mesh, [str(p)], 1.0)


# --- SCHISM and SHYFEM agree -------------------------------------------------

@pytest.mark.parametrize("mff", [1.0, 0.75, 0.5])
def test_schism_and_shyfem_give_the_same_region_for_the_same_wet_state(mesh, tmp_path, mff):
    """Same mesh, same per-step node wet state, written once in each format."""
    rng = np.random.default_rng(1)
    node_wet = rng.random((8, 9)) > 0.15
    wl = np.where(node_wet, 0.0, -_DEPTH)
    shyfem = _shyfem_region(mesh, [_write_shyfem(tmp_path / "shy.nc", wl)], mff)
    schism = _flooded_fraction_polygon(
        "schism", [_write_schism(tmp_path / "sch.nc", node_wet)], mff, _BBOX)
    assert shyfem.symmetric_difference(schism).area == pytest.approx(0.0, abs=1e-12)


def test_schism_at_one_matches_the_per_node_rule(mesh, tmp_path):
    """At min_flooded_fraction = 1 the per-step rule equals the per-node rule the
    SCHISM mask used before, so existing release points do not move."""
    node_wet = np.ones((4, 9), dtype=bool)
    node_wet[1, 2] = False
    region = _flooded_fraction_polygon(
        "schism", [_write_schism(tmp_path / "sch.nc", node_wet)], 1.0, _BBOX)
    # node 2 touches one triangle, (1, 2, 5)
    assert region.area == pytest.approx(1 - _TRI_AREA)


# --- picking the reader -------------------------------------------------------

def test_reader_is_detected_from_the_variables(tmp_path):
    shy = _write_shyfem(tmp_path / "shy.nc", np.zeros((1, 9)))
    sch = _write_schism(tmp_path / "sch.nc", np.ones((1, 9), dtype=bool))
    assert detect_flooded_fraction_reader([shy]) == "shyfem"
    assert detect_flooded_fraction_reader([sch]) == "schism"


def test_an_explicit_reader_type_wins(tmp_path):
    sch = _write_schism(tmp_path / "sch.nc", np.ones((1, 9), dtype=bool))
    assert detect_flooded_fraction_reader([sch], "shyfem") == "shyfem"


def test_an_unknown_reader_type_is_rejected(mesh, tmp_path):
    p = _write_shyfem(tmp_path / "a.nc", np.zeros((1, 9)))
    with pytest.raises(ValueError, match="unknown flooded-fraction reader"):
        _flooded_fraction_polygon("roms", [p], 1.0, _BBOX, mesh=mesh)


def _np_tri(i):
    return np.column_stack([_X[_TRIS[i]], _Y[_TRIS[i]]])
