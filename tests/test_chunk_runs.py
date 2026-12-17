"""Running a run's chunks: completion, failure, locking, selection, draining,
provenance, and checking chunks that were moved.

What has to hold, however a user spreads the chunks over machines or jobs: a
chunk counts as finished only when `edna run` got all the way to the end; a
failed OceanTracker run is a failed chunk; one chunk never runs twice at once;
a submit can be drained; and a finished chunk can be checked, wherever it ended
up, for being whole and part of this experiment.

No OceanTracker here: a stand-in writes what a finished run leaves behind.
"""

import json
import os
import socket
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from edna_sampling.backends import (COMPLETE, MISSING, PARTIAL, chunk_dir, chunk_state,
                                    run_status, select_chunks, stop_path, submit_local)
from edna_sampling.chunks import (RECORD_NAME, ChunkFailed, ChunkLock, ChunkLocked,
                                  lock_path, read_record, verify_chunk)
from edna_sampling.cli import main
from edna_sampling.config import ConfigError, MachineProfile, SiteConfig
from edna_sampling.manifest import (environment, file_sha256, read_manifest,
                                    write_manifest)
from edna_sampling.pipeline import release_points_path, run_chunk


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clean_framework(monkeypatch):
    """A committed framework checkout, whatever state this one is in while the
    tests run, so recorded environments are predictable."""
    import edna_sampling.manifest as manifest
    monkeypatch.setattr(manifest, "_git_state",
                        lambda repo=None: {"commit": "c" * 40, "dirty": False})


@pytest.fixture
def site(tmp_path, site_dict):
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "poly.csv").write_text("174.7,-36.4\n174.9,-36.4\n174.9,-36.2\n")
    site_dict["domain"] = "poly.csv"
    site_dict["release_points"]["n"] = 6
    site_dict["chunking"]["release_groups_per_chunk"] = 2       # -> 3 chunks
    cfg = site_dir / "v1.yaml"
    cfg.write_text(yaml.safe_dump(site_dict))
    s = SiteConfig.load(cfg)
    release_points_path(s).write_text(
        "".join(f"{174.80 + 0.001 * i},{-36.30 - 0.001 * i}\n" for i in range(6)))
    return s


def _profile(tmp_path, name, profile_dict):
    (tmp_path / "hindcast").mkdir(exist_ok=True)
    d = dict(profile_dict, output_root=str(tmp_path / name))
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(d))
    return MachineProfile.load(p)


@pytest.fixture
def prof(tmp_path, profile_dict):
    """This machine: where the run lives and chunks are merged into."""
    return _profile(tmp_path, "home", profile_dict)


def _grid(path, x=(0.0, 1.0, 2.0)):
    import numpy as np
    import xarray as xr
    xr.Dataset({"x": (("node",), np.asarray(x))}).to_netcdf(path)


def _ot_output(site, out: Path, *, grid_x=(0.0, 1.0, 2.0)) -> Path:
    """What a finished OceanTracker run leaves in its output directory."""
    import shutil
    if out.exists():
        shutil.rmtree(out)               # OceanTracker starts from a clean directory
    out.mkdir(parents=True)
    for spec in site.stats:
        (out / f"stats_gridded_time_3D_000_{spec.name}.nc").write_bytes(b"s" * 100)
    _grid(out / "grid000.nc", grid_x)
    case = out / "caseInfo.json"
    case.write_text("{}")
    return case


@pytest.fixture
def fake_ot(monkeypatch):
    """Install a stand-in `oceantracker.main.run`. `state['fail']` makes it
    behave like OceanTracker after an error: log, and return None."""
    state = {"fail": False, "calls": 0, "seen_record": None, "site": None}

    def run(params):
        state["calls"] += 1
        out = Path(params["run_output_dir"])
        state["seen_record"] = (out / RECORD_NAME).exists()
        if state["fail"]:
            out.mkdir(parents=True, exist_ok=True)
            (out / "x_caseLog.err").write_text("boom")
            return None
        return str(_ot_output(state["site"], out))

    pkg = types.ModuleType("oceantracker")
    pkg.main = types.SimpleNamespace(run=run)
    monkeypatch.setitem(sys.modules, "oceantracker", pkg)
    monkeypatch.setitem(sys.modules, "oceantracker.main", pkg.main)
    return state


def _run(site, profile, n, fake_ot):
    fake_ot["site"] = site
    return run_chunk(site, profile, n, echo=None)


# --------------------------------------------------------------------------
# edna run
# --------------------------------------------------------------------------

def test_a_failed_oceantracker_run_is_a_failed_chunk(site, prof, fake_ot):
    """OceanTracker catches its own exceptions and returns None; that used to
    exit 0 and be reported as done."""
    fake_ot["fail"] = True
    with pytest.raises(ChunkFailed, match="OceanTracker reported an error"):
        _run(site, prof, 1, fake_ot)
    assert read_record(chunk_dir(site, prof, 1)) is None
    assert not lock_path(site, prof, 1).exists(), "lock must be released on failure"


def test_edna_run_exits_nonzero_when_oceantracker_fails(site, prof, fake_ot, capsys):
    fake_ot["fail"] = True
    fake_ot["site"] = site
    rc = main(["run", str(site.source_path), "--profile", str(prof.source_path),
               "--chunk", "1"])
    assert rc == 1
    assert "x_caseLog.err" in capsys.readouterr().err


def test_a_finished_chunk_gets_its_record_last(site, prof, fake_ot):
    out = _run(site, prof, 2, fake_ot)
    rec = read_record(out)
    assert rec["chunk"] == 2 and rec["run_name"] == site.run_name
    assert rec["host"] == socket.gethostname()
    assert rec["fingerprint"] == site.fingerprint()
    assert rec["release_points_sha256"] == file_sha256(release_points_path(site))
    assert rec["n_release_groups"] == 2
    assert rec["peak_rss_gb"] > 0
    assert set(rec["environment"]) >= {"edna_sampling", "oceantracker", "packages_sha256"}
    # the grid was shared before the record was written, so the record lists
    # the link, and every other file with its size
    assert rec["files"]["grid000.nc"] == "-> ../grid000.nc"
    assert rec["files"]["caseInfo.json"] == 2
    assert not any(k.startswith(".") for k in rec["files"])


def test_a_rerun_is_unfinished_until_it_ends(site, prof, fake_ot):
    """A previous run's record must not make a rerun in progress look done,
    e.g. to a pull that copies every chunk with a record."""
    _run(site, prof, 1, fake_ot)
    _run(site, prof, 1, fake_ot)
    assert fake_ot["seen_record"] is False


# --------------------------------------------------------------------------
# what counts as complete
# --------------------------------------------------------------------------

def test_complete_needs_the_record_in_a_run_that_writes_them(site, prof, fake_ot):
    write_manifest(site, prof, release_points_path(site), chunks=[1])
    d = chunk_dir(site, prof, 1)
    _ot_output(site, d)                              # killed before the record
    assert chunk_state(site, prof, 1) == PARTIAL
    _run(site, prof, 1, fake_ot)
    assert chunk_state(site, prof, 1) == COMPLETE


def test_a_run_started_before_records_keeps_the_old_rule(site, prof):
    """Resuming such a run must not rerun every chunk it already has."""
    path = write_manifest(site, prof, release_points_path(site))
    m = json.loads(path.read_text())
    del m["chunk_records"]
    path.write_text(json.dumps(m))
    _ot_output(site, chunk_dir(site, prof, 1))
    assert chunk_state(site, prof, 1) == COMPLETE
    # and later submits do not switch the run over
    write_manifest(site, prof, release_points_path(site))
    assert read_manifest(site, prof)["chunk_records"] is False
    assert chunk_state(site, prof, 1) == COMPLETE


# --------------------------------------------------------------------------
# lock
# --------------------------------------------------------------------------

def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _write_lock(path, **held):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(held))


def test_a_chunk_cannot_be_locked_twice(tmp_path):
    lock = ChunkLock(tmp_path / "locks" / "chunk_001.lock").acquire(echo=None)
    with pytest.raises(ChunkLocked, match="already running"):
        ChunkLock(lock.path).acquire(echo=None)
    lock.release()
    ChunkLock(lock.path).acquire(echo=None).release()
    assert not lock.path.exists()


def test_a_lock_left_by_a_dead_process_is_taken_over(tmp_path):
    from edna_sampling.chunks import _boot_id
    path = tmp_path / "chunk_001.lock"
    _write_lock(path, host=socket.gethostname(), pid=_dead_pid(), boot_id=_boot_id())
    said = []
    ChunkLock(path).acquire(echo=said.append)
    assert json.loads(path.read_text())["pid"] == os.getpid()
    assert "stale" in said[0]


def test_a_lock_from_before_a_reboot_is_stale_even_if_the_pid_is_reused(tmp_path):
    path = tmp_path / "chunk_001.lock"
    _write_lock(path, host=socket.gethostname(), pid=os.getppid(), boot_id="another-boot")
    ChunkLock(path).acquire(echo=None)
    assert json.loads(path.read_text())["pid"] == os.getpid()


def test_a_lock_held_on_another_host_is_never_taken_over(tmp_path):
    path = tmp_path / "chunk_001.lock"
    _write_lock(path, host="elsewhere", pid=_dead_pid(), boot_id="x")
    with pytest.raises(ChunkLocked, match="elsewhere"):
        ChunkLock(path).acquire(echo=None)


def test_run_refuses_a_chunk_another_process_is_running(site, prof, fake_ot):
    from edna_sampling.chunks import _boot_id
    _write_lock(lock_path(site, prof, 1), host=socket.gethostname(), pid=os.getppid(),
                boot_id=_boot_id())
    with pytest.raises(ChunkLocked):
        _run(site, prof, 1, fake_ot)
    assert fake_ot["calls"] == 0


# --------------------------------------------------------------------------
# chunk selection, status, draining
# --------------------------------------------------------------------------

def test_resume_within_a_range_selects_the_unfinished_chunks_of_that_range(site, prof):
    """`--chunks` used to win silently over `--resume`."""
    write_manifest(site, prof, release_points_path(site))
    _ot_output(site, chunk_dir(site, prof, 2))
    (chunk_dir(site, prof, 2) / RECORD_NAME).write_text("{}")
    assert select_chunks(site, prof, [2, 3], resume=True) == [3]
    assert select_chunks(site, prof, [2, 3], resume=False) == [2, 3]
    assert select_chunks(site, prof, None, resume=True) == [1, 3]


def test_submit_with_chunks_and_resume_on_the_command_line(site, prof, capsys):
    write_manifest(site, prof, release_points_path(site))
    _ot_output(site, chunk_dir(site, prof, 2))
    (chunk_dir(site, prof, 2) / RECORD_NAME).write_text("{}")
    rc = main(["submit", str(site.source_path), "--profile", str(prof.source_path),
               "--chunks", "2-3", "--resume", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "1 chunk(s) locally [3]" in out
    assert "--chunk 3" in out and "--chunk 2" not in out


def test_status_counts_only_the_given_range(site, prof, capsys):
    write_manifest(site, prof, release_points_path(site))
    rc = main(["status", str(site.source_path), "--profile", str(prof.source_path),
               "--chunks", "2-3", "--format", "chunks", "--resume"])
    assert capsys.readouterr().out.strip() == "2-3"
    assert rc == 1
    assert run_status(site, prof, [2, 3]) == {COMPLETE: [], PARTIAL: [], MISSING: [2, 3]}


def _stand_in(monkeypatch, body: str):
    import edna_sampling.backends as backends
    monkeypatch.setattr(backends, "_run_command",
                        lambda site, profile, n: [sys.executable, "-c", body.format(n=n)])


def test_a_stop_file_drains_the_submit(site, prof, monkeypatch):
    """Running chunks finish; queued ones are not started and come back."""
    stop = stop_path(site, prof)
    _stand_in(monkeypatch, f"open({str(stop)!r}, 'w').close()")
    said = []
    result = submit_local(site, prof, [1, 2, 3], n_parallel=1, poll_seconds=0.02,
                          echo=said.append)
    assert result.launched == 1
    assert result.failed == []
    assert result.not_started == [2, 3]
    assert any("STOP found" in line for line in said)


def test_a_left_over_stop_file_is_an_error_not_an_instant_drain(site, prof):
    stop = stop_path(site, prof)
    stop.parent.mkdir(parents=True)
    stop.touch()
    with pytest.raises(ConfigError, match="Delete it"):
        submit_local(site, prof, [1], n_parallel=1)


def test_submit_output_is_timestamped_for_the_tee_log(site, prof, monkeypatch):
    _stand_in(monkeypatch, "pass")
    said = []
    submit_local(site, prof, [1], n_parallel=1, poll_seconds=0.02, echo=said.append)
    import re
    assert all(re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d  chunk 1", line) for line in said)


# --------------------------------------------------------------------------
# run manifest history
# --------------------------------------------------------------------------

def test_the_manifest_keeps_its_first_creation_and_every_submit(site, prof):
    cache = release_points_path(site)
    write_manifest(site, prof, cache, chunks=[1, 2])
    first = read_manifest(site, prof)
    write_manifest(site, prof, cache, chunks=[3], n_parallel=4)
    m = read_manifest(site, prof)
    assert m["created"] == first["created"]
    assert m["chunk_records"] is True
    assert [s["chunks"] for s in m["submits"]] == ["1-2", "3"]
    assert m["submits"][1]["profile"]["n_parallel_jobs"] == 4
    assert m["submits"][0]["host"] == socket.gethostname()
    assert m["packages"], "the full package list, to diff two machines by"


def test_a_git_url_install_of_oceantracker_records_its_commit(monkeypatch):
    """How the pinned run envs install it; the version string alone is shared
    by every dev commit."""
    import importlib.metadata as md

    class _Dist:
        def read_text(self, name):
            return json.dumps({"url": "https://github.com/oceantracker/oceantracker",
                               "vcs_info": {"vcs": "git", "commit_id": "a6f001b0" * 5,
                                            "requested_revision": "a6f001b0"}})

    monkeypatch.setattr(md, "distribution", lambda name: _Dist())
    ot = environment(packages=[])["oceantracker"]
    assert ot["commit"] == "a6f001b0" * 5
    assert ot["dirty"] is False


def test_a_git_url_install_of_the_framework_records_its_commit(monkeypatch):
    """A user can pin the framework by commit without a checkout, the same way
    as OceanTracker; the commit must still reach every chunk record."""
    import importlib.metadata as md
    import edna_sampling.manifest as manifest

    monkeypatch.setattr(manifest, "_git_state", lambda repo=None: {})   # no checkout

    class _Dist:
        def read_text(self, name):
            return json.dumps({"url": "https://github.com/465b/sampling_strategy_framework",
                               "vcs_info": {"vcs": "git", "commit_id": "b8252fa0" * 5}})

    monkeypatch.setattr(md, "distribution", lambda name: _Dist())
    fw = environment(packages=[])["edna_sampling"]
    assert fw == {"version": fw["version"], "commit": "b8252fa0" * 5, "dirty": False}


def test_the_environment_holds_nothing_machine_specific():
    """Two machines built the same way must produce equal environments."""
    env = environment()
    text = json.dumps(env)
    assert socket.gethostname() not in text
    assert str(Path.home()) not in text


# --------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------

def _edit_record(path_to_chunk, **changes):
    path = path_to_chunk / RECORD_NAME
    rec = json.loads(path.read_text())
    for key, value in changes.items():
        node = rec
        *parents, last = key.split(".")
        for p in parents:
            node = node[p]
        node[last] = value
    path.write_text(json.dumps(rec))


def _points_sha(site):
    return file_sha256(release_points_path(site))


def test_a_finished_chunk_verifies_wherever_it_was_moved(site, prof, fake_ot, tmp_path):
    out = _run(site, prof, 1, fake_ot)
    assert verify_chunk(site, out, release_points_sha256=_points_sha(site)) == []
    moved = tmp_path / "elsewhere" / out.name
    moved.parent.mkdir()
    out.rename(moved)
    assert verify_chunk(site, moved, release_points_sha256=_points_sha(site)) == []


def test_a_chunk_copied_only_partway_fails_verification(site, prof, fake_ot):
    out = _run(site, prof, 1, fake_ot)
    next(out.glob("stats_*.nc")).write_bytes(b"s" * 10)
    assert any("record says 100" in p for p in verify_chunk(site, out))
    next(out.glob("stats_*.nc")).unlink()
    found = verify_chunk(site, out)
    assert any("missing" in p for p in found)
    assert any("statistics file" in p for p in found)


@pytest.mark.parametrize("change,problem", [
    ({"fingerprint": "deadbeef"}, "fingerprint deadbeef"),
    ({"release_points_sha256": "0" * 64}, "release points differ"),
    ({"chunk": 3}, "chunk 3"),
])
def test_a_chunk_of_another_experiment_fails_verification(site, prof, fake_ot, change,
                                                          problem):
    out = _run(site, prof, 1, fake_ot)
    _edit_record(out, **change)
    found = verify_chunk(site, out, release_points_sha256=_points_sha(site))
    assert any(problem in p for p in found)


def test_an_unfinished_chunk_has_nothing_to_verify_against(site, prof):
    _ot_output(site, chunk_dir(site, prof, 1))
    assert "no edna_chunk.json" in verify_chunk(site, chunk_dir(site, prof, 1))[0]


def test_software_differences_are_reported_not_judged(site, prof, fake_ot, capsys):
    """Whether chunks run with different software may be combined is the
    user's call; `verify` lists the environments and only fails on request."""
    _run(site, prof, 1, fake_ot)
    _run(site, prof, 2, fake_ot)
    _edit_record(chunk_dir(site, prof, 2), **{"environment.oceantracker.commit": "e" * 40})
    args = ["verify", str(site.source_path), "--profile", str(prof.source_path)]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "2/3 chunk(s) verified [1-2]" in out
    assert "absent [3]" in out
    assert "software environments:" in out and "eeeeeeee" in out
    assert main(args + ["--same-environment"]) == 1


def test_verify_fails_on_a_broken_chunk(site, prof, fake_ot, capsys):
    _run(site, prof, 1, fake_ot)
    _edit_record(chunk_dir(site, prof, 1), fingerprint="deadbeef")
    rc = main(["verify", str(site.source_path), "--profile", str(prof.source_path),
               "--chunks", "1"])
    assert rc == 1
    assert "chunk 1: fingerprint deadbeef" in capsys.readouterr().out
