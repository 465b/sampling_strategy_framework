"""What `build_params` hands OceanTracker, for the settings that are passed on
only when set."""

import numpy as np
import pytest
import yaml

from edna_sampling.config import MachineProfile, SiteConfig
from edna_sampling.params import build_params


def _build(site_dict, profile_dict, tmp_path):
    (tmp_path / "site.yaml").write_text(yaml.safe_dump(site_dict))
    (tmp_path / "prof.yaml").write_text(yaml.safe_dump(profile_dict))
    site = SiteConfig.load(tmp_path / "site.yaml")
    profile = MachineProfile.load(tmp_path / "prof.yaml")
    points = np.zeros((site.release_points.n, 2))
    return build_params(site, profile, chunk_number=1, release_points=points)


def test_reader_gets_only_input_dir_and_file_mask_by_default(site_dict, profile_dict, tmp_path):
    params = _build(site_dict, profile_dict, tmp_path)
    assert set(params["reader"]) == {"input_dir", "file_mask"}
    assert "minimum_total_water_depth" not in params


def test_grd_file_is_passed_to_the_reader(site_dict, profile_dict, tmp_path):
    profile_dict["hindcasts"]["some_hindcast"]["grd_file_name"] = "venlag.grd"
    params = _build(site_dict, profile_dict, tmp_path)
    assert params["reader"]["grd_file_name"] == str((tmp_path / "venlag.grd").resolve())


def test_minimum_total_water_depth_is_passed_when_set(site_dict, profile_dict, tmp_path):
    site_dict["model"]["minimum_total_water_depth"] = 0.1
    assert _build(site_dict, profile_dict, tmp_path)["minimum_total_water_depth"] == 0.1


# --- chunking (moved from the retired legacy-equivalence test) ---------------

def _site(site_dict, tmp_path):
    (tmp_path / "site.yaml").write_text(yaml.safe_dump(site_dict))
    return SiteConfig.load(tmp_path / "site.yaml")


def test_output_directory_is_the_run_name_then_the_chunk(site_dict, profile_dict, tmp_path):
    """Every run is chunked, so the run directory does not say so; each chunk
    gets its own directory inside it."""
    params = _build(site_dict, profile_dict, tmp_path)
    assert params["run_output_dir"] == str(tmp_path / "out" / "v1_testsite" / "v1_testsite_chunk_001")
    assert "root_output_dir" not in params and "output_file_base" not in params


def test_chunking_covers_every_release_point_exactly_once(site_dict, tmp_path):
    """Chunk n always maps to points [(n-1)k, nk) - a property of the config,
    not of the order jobs happened to start."""
    from edna_sampling.params import chunk_slice

    site_dict["release_points"]["n"] = 7                # a short last chunk
    site = _site(site_dict, tmp_path)
    seen = []
    for chunk in range(1, site.n_chunks + 1):
        sl = chunk_slice(site, chunk)
        seen.extend(range(sl.start, sl.stop))
    assert seen == list(range(site.release_points.n))


def test_chunk_number_is_one_based_and_bounded(site_dict, tmp_path):
    from edna_sampling.config import ConfigError
    from edna_sampling.params import chunk_run_name, chunk_slice

    site = _site(site_dict, tmp_path)
    assert chunk_run_name(site, 1) == f"{site.run_name}_chunk_001"
    assert chunk_slice(site, 1).start == 0
    for bad in (0, site.n_chunks + 1):
        with pytest.raises(ConfigError, match="out of range"):
            chunk_slice(site, bad)


def test_stale_release_point_cache_is_rejected(site_dict, profile_dict, tmp_path):
    site = _site(site_dict, tmp_path)
    (tmp_path / "prof.yaml").write_text(yaml.safe_dump(profile_dict))
    profile = MachineProfile.load(tmp_path / "prof.yaml")
    with pytest.raises(Exception, match="stale"):
        build_params(site, profile, chunk_number=1,
                     release_points=np.zeros((site.release_points.n - 1, 2)))
