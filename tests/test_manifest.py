"""Run provenance, and the guard against a config changing mid-run.

A run is hundreds of jobs over hours. Editing the site config while they are in
flight leaves early and late chunks belonging to different experiments, and the
stitched arrays are then quietly inconsistent.
"""


import pytest
import yaml

from edna_sampling.config import ConfigError, MachineProfile, SiteConfig
from edna_sampling.manifest import (check_manifest, manifest_path, read_manifest,
                                    write_manifest)


@pytest.fixture
def setup(tmp_path, site_dict, profile_dict):
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "poly.csv").write_text("")
    cfg_path = site_dir / "v1.yaml"
    cfg_path.write_text(yaml.safe_dump(site_dict))

    prof_path = tmp_path / "p.yaml"
    prof_path.write_text(yaml.safe_dump(profile_dict))

    points = site_dir / "v1_testsite_lloyd_points.csv"
    points.write_text("\n".join(f"{i}.0,{i}.5" for i in range(8)) + "\n")
    return SiteConfig.load(cfg_path), MachineProfile.load(prof_path), points, cfg_path, site_dict


def test_manifest_records_provenance(setup):
    site, profile, points, *_ = setup
    path = write_manifest(site, profile, points)
    assert path == manifest_path(site, profile)

    m = read_manifest(site, profile)
    assert m["run_name"] == site.run_name
    assert m["fingerprint"] == site.fingerprint()
    assert m["n_chunks"] == site.n_chunks
    assert m["release_points"]["n"] == site.release_points.n
    assert len(m["release_points"]["sha256"]) == 64
    assert m["versions"]["edna_sampling"]
    assert m["config"]["name"] == "testsite"


def test_absent_manifest_is_not_an_error(setup):
    """Runs predating the manifest, and the first chunk of a new run, have none."""
    site, profile, points, *_ = setup
    assert read_manifest(site, profile) is None
    check_manifest(site, profile, points)


def test_unchanged_config_passes(setup):
    site, profile, points, *_ = setup
    write_manifest(site, profile, points)
    check_manifest(site, profile, points)


def test_changed_config_is_caught(setup):
    site, profile, points, cfg_path, site_dict = setup
    write_manifest(site, profile, points)

    site_dict["model"]["edna_half_life_hours"] = 12      # different experiment
    cfg_path.write_text(yaml.safe_dump(site_dict))
    changed = SiteConfig.load(cfg_path)

    with pytest.raises(ConfigError, match="config has changed"):
        check_manifest(changed, profile, points)


def test_changed_release_points_are_caught(setup):
    """Same config, different sources: chunks already written used other locations."""
    site, profile, points, *_ = setup
    write_manifest(site, profile, points)
    points.write_text("\n".join(f"{i}.0,{i}.9" for i in range(8)) + "\n")
    with pytest.raises(ConfigError, match="release points have changed"):
        check_manifest(site, profile, points)


def test_error_names_the_way_out(setup):
    site, profile, points, cfg_path, site_dict = setup
    write_manifest(site, profile, points)
    site_dict["model"]["edna_half_life_hours"] = 12
    cfg_path.write_text(yaml.safe_dump(site_dict))
    with pytest.raises(ConfigError) as exc:
        check_manifest(SiteConfig.load(cfg_path), profile, points)
    message = str(exc.value)
    assert "Bump `version`" in message
    assert "--ignore-manifest" in message


def test_corrupt_manifest_is_reported(setup):
    site, profile, points, *_ = setup
    write_manifest(site, profile, points)
    manifest_path(site, profile).write_text("{not json")
    with pytest.raises(ConfigError, match="not valid JSON"):
        read_manifest(site, profile)


def test_a_local_oceantracker_install_records_its_commit(setup, monkeypatch, tmp_path):
    """Until 0.5.3.12 is released runs use a local checkout, whose version
    string does not say which commit it was."""
    import json
    import subprocess
    import importlib.metadata as md

    repo = tmp_path / "oceantracker"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()

    class _Dist:
        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps({"url": repo.as_uri(), "dir_info": {"editable": True}})

    monkeypatch.setattr(md, "distribution", lambda name: _Dist())
    site, profile, points, *_ = setup
    write_manifest(site, profile, points)
    src = read_manifest(site, profile)["versions"]["oceantracker_source"]
    assert src == {"path": str(repo), "editable": True, "commit": head, "dirty": False}


def test_an_index_install_records_no_source(setup, monkeypatch):
    import importlib.metadata as md

    class _Dist:
        def read_text(self, name):
            return None                     # wheels from PyPI have no direct_url.json

    monkeypatch.setattr(md, "distribution", lambda name: _Dist())
    site, profile, points, *_ = setup
    write_manifest(site, profile, points)
    assert read_manifest(site, profile)["versions"]["oceantracker_source"] is None
