"""Reading the hindcast's water level at the statistics' output times.

On small synthetic SCHISM and SHYFEM files, where the right answer is known.
"""

import numpy as np
import pytest
import xarray as xr

from edna_sampling.config import ConfigError
from edna_sampling.water_level import decode_time, detect_water_level_format, water_level_at

T0 = float(np.datetime64("2018-01-01T00:00:00", "s").astype(np.int64))   # OT's epoch seconds
NODE_X = np.array([0.0, 1.0, 0.0, 1.0])
NODE_Y = np.array([0.0, 0.0, 1.0, 1.0])


def write_schism(path, hours, level, *, units="seconds since 2018-01-01 00:00:00 +1200",
                 node_x=NODE_X, node_y=NODE_Y):
    """A SCHISM-like file: `elev(time, node)` with `level(hour, node)`."""
    hours = np.asarray(hours, dtype=float)
    elev = np.array([[level(h, n) for n in range(len(node_x))] for h in hours])
    xr.Dataset(
        {"elev": (("time", "nSCHISM_hgrid_node"), elev),
         "SCHISM_hgrid_node_x": (("nSCHISM_hgrid_node",), node_x),
         "SCHISM_hgrid_node_y": (("nSCHISM_hgrid_node",), node_y)},
        coords={"time": ("time", hours * 3600.0, {"units": units})},
    ).to_netcdf(path)
    return path


def test_the_time_zone_is_ignored_as_oceantracker_ignores_it():
    """xarray would put this file's first record at 2017-12-31T13:00; OceanTracker,
    and so the statistics, put it at 2018-01-01T01:00."""
    t = xr.Variable(("time",), [3600.0],
                    {"units": "seconds since 2018-01-01 00:00:00 +1200"})
    assert decode_time(t)[0] == T0 + 3600.0


@pytest.mark.parametrize("units,scale", [
    ("hours since 2018-01-01", 3600.0),
    ("days since 2018-01-01 00:00:00 UTC", 86400.0),
    ("seconds since 2018-01-01T00:00:00", 1.0),
])
def test_time_units(units, scale):
    t = xr.Variable(("time",), [2.0], {"units": units})
    assert decode_time(t)[0] == T0 + 2.0 * scale


def test_schism_base_date_without_units():
    t = xr.Variable(("time",), [60.0], {"base_date": " 2018  1  1   0.00   -12.00"})
    assert decode_time(t)[0] == T0 + 60.0


def test_a_record_time_is_read_and_a_time_between_records_interpolated(tmp_path):
    f1 = write_schism(tmp_path / "schout_1.nc", [1, 2], lambda h, n: h + 10 * n)
    f2 = write_schism(tmp_path / "schout_2.nc", [3, 4], lambda h, n: h + 10 * n)
    times = T0 + 3600.0 * np.array([2.0, 2.5, 4.0])
    eta = water_level_at([f1, f2], times, NODE_X, NODE_Y)
    assert eta.shape == (3, 4)
    np.testing.assert_allclose(eta[:, 0], [2.0, 2.5, 4.0])     # across the file boundary
    np.testing.assert_allclose(eta[:, 3], [32.0, 32.5, 34.0])


def test_a_time_outside_the_record_is_an_error(tmp_path):
    f = write_schism(tmp_path / "schout_1.nc", [1, 2], lambda h, n: 0.0)
    with pytest.raises(ConfigError, match="outside the hindcast's record"):
        water_level_at([f], [T0 + 3 * 3600.0], NODE_X, NODE_Y)


def test_another_mesh_is_refused(tmp_path):
    f = write_schism(tmp_path / "schout_1.nc", [1], lambda h, n: 0.0)
    with pytest.raises(ConfigError, match="nodes"):
        water_level_at([f], [T0 + 3600.0], NODE_X[:3], NODE_Y[:3])
    with pytest.raises(ConfigError, match="not the model grid's"):
        water_level_at([f], [T0 + 3600.0], NODE_X[::-1], NODE_Y)


def test_shyfem_dry_nodes_sit_just_above_the_bed(tmp_path):
    p = tmp_path / "shy.nc"
    level = np.array([[0.3, np.nan, 0.1, 0.2]])
    xr.Dataset(
        {"water_level": (("time", "node"), level),
         "total_depth": (("node",), np.array([5.0, 2.0, 5.0, 5.0]))},
        coords={"time": ("time", [3600.0], {"units": "seconds since 2018-01-01 00:00:00 UTC"})},
    ).to_netcdf(p)
    assert detect_water_level_format(p) == "shyfem"
    eta = water_level_at([p], [T0 + 3600.0], NODE_X, NODE_Y)
    np.testing.assert_allclose(eta[0], [0.3, -2.0 + 0.05, 0.1, 0.2])


def test_a_format_without_water_level_names_the_switch(tmp_path):
    p = tmp_path / "other.nc"
    xr.Dataset({"zeta": (("time", "node"), np.zeros((1, 4)))}).to_netcdf(p)
    with pytest.raises(ConfigError, match="tide_aware: false"):
        detect_water_level_format(p)
