"""`condense` end to end, on a fabricated run.

A run of three sources at two per chunk (so one chunk holds two release groups
and the last holds one), with a full-column and a near-seabed statistic, a flat
12 m mesh, and a SCHISM-like hindcast whose water level is +0.5 m at the first
output and -1.0 m at the second. Every number the product holds is then known.
"""

import numpy as np
import pytest
import xarray as xr
import yaml

from edna_sampling.backends import chunk_dir
from edna_sampling.condense import (condense, condense_all, condensed_path,
                                    open_condensed)
from edna_sampling.config import ConfigError, MachineProfile, SiteConfig
from edna_sampling.params import root_output_dir

from test_water_level import T0, write_schism

DEPTH = 12.0
CELL = 10.0                       # stats cells are 10 x 10 m
ETA = {1: 0.5, 2: -1.0}           # water level at hindcast hour 1 and 2
N_SOURCES = 3


def _mesh():
    g = np.linspace(-20.0, 20.0, 5)
    X, Y = np.meshgrid(g, g, indexing="xy")
    tris = []
    for j in range(4):
        for i in range(4):
            a, b, c, d = j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i, (j + 1) * 5 + i + 1
            tris += [[a, b, d], [a, d, c]]
    return X.ravel(), Y.ravel(), np.array(tris)


def _stats_file(path, groups, names):
    """Statistics with `count` = 10*(source+1) + time in cell (0, 0) only."""
    x = np.array([-5.0, 5.0])
    y = np.array([-5.0, 5.0])
    count = np.zeros((2, len(groups), 2, 2))
    for g, src in enumerate(groups):
        for t in range(2):
            count[t, g, 0, 0] = 10.0 * (src + 1) + t
    xr.Dataset({
        "release_group_names": (("release_group_dim",), np.array(names)),
        "time": (("time_dim",), T0 + 3600.0 * np.array([1.0, 2.0])),
        "x": (("release_group_dim", "col_x_dim"), np.tile(x, (len(groups), 1))),
        "y": (("release_group_dim", "row_y_dim"), np.tile(y, (len(groups), 1))),
        "cell_area": (("release_group_dim", "row_y_dim", "col_x_dim"),
                      np.full((len(groups), 2, 2), CELL * CELL)),
        "count": (("time_dim", "release_group_dim", "row_y_dim", "col_x_dim"), count),
    }).to_netcdf(path)


@pytest.fixture
def run(tmp_path):
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "poly.csv").write_text("-20,-20\n20,-20\n20,20\n-20,20\n")
    grid = {"grid_center": [0.0, 0.0], "rows": 2, "cols": 2, "span": [20.0, 20.0]}
    cfg = {
        "name": "fake", "version": "v1", "domain": "poly.csv", "hindcast": "hc",
        "release_points": {"n": N_SOURCES, "depth_range": [5, 30]},
        "source": {"shedding_rate_per_hour": 1.0e7, "copies_per_particle": 1000},
        "model": {"time_step": 120, "duration_hours": 3, "edna_half_life_hours": 6,
                  "decay_mode": "particles", "critical_friction_velocity": 0.0},
        "stats": [{"name": "full", "kind": "gridded_2d", **grid},
                  {"name": "near_full", "kind": "gridded_2d", "near_seabed": 2.0, **grid}],
        "chunking": {"release_groups_per_chunk": 2},
        "analysis": {"statistic": "full"},
    }
    (site_dir / "config.yml").write_text(yaml.safe_dump(cfg))
    hindcast = tmp_path / "hindcast"
    hindcast.mkdir()
    prof = tmp_path / "p.yaml"
    prof.write_text(yaml.safe_dump({
        "hindcasts": {"hc": {"input_dir": str(hindcast), "file_mask": "schout_*.nc"}},
        "output_root": str(tmp_path / "out")}))
    site = SiteConfig.load(site_dir / "config.yml")
    profile = MachineProfile.load(prof)

    x, y, tris = _mesh()
    write_schism(hindcast / "schout_1.nc", [0, 1, 2, 3], lambda h, n: ETA.get(h, 0.0),
                 node_x=x, node_y=y)
    root = root_output_dir(site, profile)
    root.mkdir(parents=True)
    xr.Dataset({"x": (("node", "two"), np.column_stack([x, y])),
                "triangles": (("tri", "three"), tris),
                "water_depth": (("node",), np.full(x.size, DEPTH))}
               ).to_netcdf(root / "grid000.nc")

    for n, groups in ((1, [0, 1]), (2, [2])):
        d = chunk_dir(site, profile, n)
        d.mkdir()
        (d / "caseInfo.json").write_text("{}")
        names = [f"node_{g:04d}" for g in groups]
        for i, stat in enumerate(("full", "near_full")):
            _stats_file(d / f"stats_gridded_time_2D_{i:03d}_{stat}.nc", groups, names)
    return site, profile


def _quiet(*a):
    pass


def test_every_statistic_gets_its_own_product(run):
    site, profile = run
    paths = condense_all(site, profile, echo=_quiet)
    assert [p.name for p in paths] == ["v1_fake_full_condensed.nc",
                                       "v1_fake_near_full_condensed.nc"]
    assert condensed_path(site, profile) == paths[0]
    for p, stat in zip(paths, ("full", "near_full")):
        with open_condensed(p) as ds:
            assert ds.attrs["statistic"] == stat
    assert not list(paths[0].parent.glob("*.partial"))


def test_several_groups_per_chunk_land_in_source_order(run):
    site, profile = run
    with open_condensed(condense(site, profile, echo=_quiet)) as ds:
        assert list(ds["release_group"].values) == ["node_0000", "node_0001", "node_0002"]
        assert list(ds["source_index"].values) == [0, 1, 2]
        assert ds["conc_vert_avg"].shape == (2, 3, 2, 2)


def test_the_full_column_is_divided_by_the_tidal_volume(run):
    site, profile = run
    with open_condensed(condense(site, profile, echo=_quiet)) as ds:
        vol = ds["effective_volume"].values[:, 0, 0]
        np.testing.assert_allclose(vol, [CELL**2 * (DEPTH + 0.5), CELL**2 * (DEPTH - 1.0)],
                                   rtol=1e-6)
        conc = ds["conc_vert_avg"].values[:, :, 0, 0]
        counts = np.array([[10.0 * (s + 1) + t for s in range(N_SOURCES)] for t in range(2)])
        np.testing.assert_allclose(conc, counts * 1000 / vol[:, None], rtol=1e-6)
        assert np.all(ds["conc_vert_avg"].values[:, :, 1:, :] == 0)
        np.testing.assert_allclose(ds["water_level"].values[:, 1, 1], [0.5, -1.0], rtol=1e-6)
        assert ds.attrs["tide_aware"] == 1
        assert ds.attrs["window_reference"] == "column"


def test_the_near_seabed_layer_is_divided_by_its_own_thickness(run):
    site, profile = run
    with open_condensed(condense(site, profile, "near_full", echo=_quiet)) as ds:
        np.testing.assert_allclose(ds["effective_volume"].values[:, 0, 0],
                                   [CELL**2 * 2.0] * 2, rtol=1e-6)
        assert ds.attrs["window_reference"] == "bed"
        assert ds.attrs["window_thickness_m"] == 2.0


def test_still_water_when_tide_awareness_is_off(run):
    site, profile = run
    with open_condensed(condense(site, profile, tide_aware=False, echo=_quiet)) as ds:
        np.testing.assert_allclose(ds["effective_volume"].values[:, 0, 0],
                                   [CELL**2 * DEPTH] * 2, rtol=1e-6)
        assert "water_level" not in ds
        assert ds.attrs["tide_aware"] == 0


def test_the_field_is_stored_one_slab_per_netcdf_chunk(run):
    """What keeps both writing (per group) and reading (per time) out of RAM."""
    import netCDF4

    site, profile = run
    with netCDF4.Dataset(condense(site, profile, echo=_quiet)) as nc:
        assert nc["conc_vert_avg"].chunking() == [1, 1, 2, 2]


def test_a_chunk_run_with_other_chunking_is_refused(run):
    site, profile = run
    d = chunk_dir(site, profile, 2)
    for i, stat in enumerate(("full", "near_full")):
        _stats_file(d / f"stats_gridded_time_2D_{i:03d}_{stat}.nc", [2, 3],
                    ["node_0002", "node_0003"])
    with pytest.raises(ConfigError, match="release_groups_per_chunk"):
        condense(site, profile, echo=_quiet)


def test_an_unknown_statistic_fails_before_any_work(run):
    site, profile = run
    with pytest.raises(ConfigError, match="not defined"):
        condense_all(site, profile, ["full", "nope"], echo=_quiet)
    assert not list(root_output_dir(site, profile).glob("*_condensed.nc*"))
