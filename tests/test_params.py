"""What `build_params` hands OceanTracker, for the settings that are passed on
only when set."""

import numpy as np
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
