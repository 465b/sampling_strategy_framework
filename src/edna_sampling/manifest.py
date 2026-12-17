"""Per-run provenance, written next to the output.

A run is 400 jobs spread over hours. Nothing stops someone editing the site
config while they are in flight, at which point early and late chunks belong to
different experiments and the resulting arrays are quietly inconsistent.

The manifest records what the run was started as. `edna run` compares the config
it was handed against it and refuses to add a chunk that does not belong, which
turns a silent inconsistency into an error at the point it happens.

It doubles as the provenance record: config, versions, git commit, and a hash of
the release points the run is pinned to.

The manifest is written into the run directory and keeps a history: `created`
is the first submit, and every later submit is appended to `submits` (host,
time, chunks, profile and the software it ran with). The per-chunk record
(`chunks.py`) holds the same software snapshot for each finished chunk.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from edna_sampling import __version__
from edna_sampling.config import ConfigError, MachineProfile, SiteConfig
from edna_sampling.params import root_output_dir

__all__ = ["manifest_path", "write_manifest", "read_manifest", "check_manifest",
           "environment", "file_sha256"]

MANIFEST_NAME = "manifest.json"


def manifest_path(site: SiteConfig, profile: MachineProfile) -> Path:
    return root_output_dir(site, profile) / MANIFEST_NAME


def _git_state(repo: Path | None = None) -> dict:
    """Commit and dirtiness of a working tree (default: this package's own), if
    it is a git checkout."""
    if repo is None:
        repo = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10)
        status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {}
    if commit.returncode != 0:
        return {}
    return {"commit": commit.stdout.strip(),
            "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None}


def _oceantracker_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("oceantracker")
    except Exception:
        return None


def _install_source(dist_name: str) -> dict | None:
    """Where a distribution was installed from, if not from a package index.

    A PyPI release is identified by its version. Two other installs are not,
    because their version string is whatever the source's pyproject says (every
    development commit reports the same one):

    * a local directory, usually an editable install of a development checkout:
      record the checkout's path, commit and dirtiness;
    * a git URL (`pip install "<name> @ git+https://...@<commit>"`, the way to
      pin an exact commit without a checkout): record the URL and the commit
      pip resolved, from the `vcs_info` pip writes into direct_url.json.

    None for an install from an index.
    """
    try:
        from importlib.metadata import distribution
        raw = distribution(dist_name).read_text("direct_url.json")
    except Exception:
        return None
    if not raw:
        return None
    try:
        info = json.loads(raw)
    except json.JSONDecodeError:
        return None
    url = info.get("url", "")
    vcs = info.get("vcs_info")
    if vcs:
        return {"url": url, "vcs": vcs.get("vcs"),
                "requested_revision": vcs.get("requested_revision"),
                "commit": vcs.get("commit_id"), "dirty": False, "editable": False}
    if not url.startswith("file://"):
        return None
    from urllib.parse import unquote, urlparse
    path = Path(unquote(urlparse(url).path))
    return {"path": str(path),
            "editable": bool((info.get("dir_info") or {}).get("editable", False)),
            **_git_state(path)}


def _oceantracker_source() -> dict | None:
    return _install_source("oceantracker")


def _framework_state() -> dict:
    """Commit and dirtiness of this package: from its git checkout when it
    runs from one (an editable install), else from pip's record of a git-URL
    install. Empty for an index install."""
    state = _git_state()
    if state:
        return state
    src = _install_source("edna-sampling") or {}
    return {k: src[k] for k in ("commit", "dirty") if k in src}


def _oceantracker_identity() -> dict:
    """Version, commit and dirtiness of the installed OceanTracker, in one shape
    whatever it was installed from. `commit` is None for an index install,
    whose version alone identifies it."""
    src = _oceantracker_source() or {}
    return {"version": _oceantracker_version(),
            "commit": src.get("commit"),
            "dirty": src.get("dirty")}


def installed_packages() -> list[str]:
    """Every installed package, one sorted string each.

    In a conda env this is the `conda-meta` record names (name-version-build,
    which pins the exact binary, compiled libraries included) plus every Python
    distribution as name==version, which adds what pip installed on top.
    Outside conda, the Python distributions only.
    """
    from importlib.metadata import distributions

    out = set()
    meta = Path(sys.prefix) / "conda-meta"
    if meta.is_dir():
        out.update(f"conda:{p.stem}" for p in meta.glob("*.json"))
    for dist in distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if name:
            out.add(f"py:{name.lower().replace('_', '-')}=={dist.version}")
    return sorted(out)


def _sha256_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def environment(*, packages: list[str] | None = None) -> dict:
    """The software a chunk runs with, recorded in every chunk record.

    Holds no host-specific paths, so two installs of the same packages,
    OceanTracker commit and framework commit produce the same dict, and chunks
    run in different places can be compared by it.
    """
    if packages is None:
        packages = installed_packages()
    framework = _framework_state()
    return {
        "edna_sampling": {"version": __version__,
                          "commit": framework.get("commit"),
                          "dirty": framework.get("dirty")},
        "oceantracker": _oceantracker_identity(),
        "python": sys.version.split()[0],
        "packages_sha256": _sha256_lines(packages),
    }


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _submit_entry(profile: MachineProfile, chunks, n_parallel, env: dict,
                  fingerprint: str, action: str) -> dict:
    from edna_sampling.backends import compact
    return {
        "action": action,
        "host": socket.gethostname(),
        "user": os.environ.get("USER"),
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunks": compact(chunks) if chunks is not None else None,
        "profile": {"name": profile.name,
                    "path": str(profile.source_path) if profile.source_path else None,
                    "processors": profile.processors,
                    "n_parallel_jobs": (n_parallel if n_parallel is not None
                                        else profile.n_parallel_jobs)},
        "fingerprint": fingerprint,
        "environment": env,
    }


def write_manifest(site: SiteConfig, profile: MachineProfile,
                   release_points_file: Path, *, chunks=None,
                   n_parallel: int | None = None, action: str = "submit") -> Path:
    """Record what this run is, and append this submit to its history.

    The top-level fields describe the run as of this submit (as before). Two
    are kept from the first submit instead: `created`, and `chunk_records`,
    which says whether this run's chunks write `edna_chunk.json` (true for every
    run whose manifest was first written by this version). A run started
    without it keeps the older rule for what counts as a finished chunk, so
    resuming it does not rerun every chunk it already has.
    """
    packages = installed_packages()
    env = environment(packages=packages)
    fingerprint = site.fingerprint()
    path = manifest_path(site, profile)
    previous = read_manifest(site, profile)

    payload = {
        "run_name": site.run_name,
        "fingerprint": fingerprint,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunk_records": True,
        "n_chunks": site.n_chunks,
        "release_groups_per_chunk": site.chunking.release_groups_per_chunk,
        "config_path": str(site.source_path),
        "config": json.loads(json.dumps(asdict(site), default=str)),
        # how it was run, which is not part of the experiment: recorded, but not
        # checked by `check_manifest`, so chunks may run with other settings
        "profile": {"name": profile.name,
                    "path": str(profile.source_path) if profile.source_path else None,
                    "processors": profile.processors,
                    "n_parallel_jobs": profile.n_parallel_jobs},
        "release_points": {
            "path": str(release_points_file),
            "n": site.release_points.n,
            "sha256": file_sha256(release_points_file),
        },
        "versions": {
            "edna_sampling": __version__,
            "oceantracker": _oceantracker_version(),
            "oceantracker_source": _oceantracker_source(),
        },
        "git": _framework_state(),
        # the full list behind environment.packages_sha256, so two runs' (or
        # two machines') package sets can be diffed when their hashes differ
        "packages": packages,
        "submits": [],
    }
    if previous is not None:
        payload["created"] = previous.get("created", payload["created"])
        payload["chunk_records"] = bool(previous.get("chunk_records", False))
        payload["submits"] = list(previous.get("submits", []))
    payload["submits"].append(_submit_entry(profile, chunks, n_parallel, env,
                                            fingerprint, action))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path


def requires_chunk_records(site: SiteConfig, profile: MachineProfile) -> bool:
    """Whether a chunk of this run counts as finished only with its record.

    False for a run with no manifest, or one started before records existed.
    """
    recorded = read_manifest(site, profile)
    return bool(recorded and recorded.get("chunk_records"))


def read_manifest(site: SiteConfig, profile: MachineProfile) -> dict | None:
    path = manifest_path(site, profile)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: manifest is not valid JSON - {exc}") from exc


def check_manifest(site: SiteConfig, profile: MachineProfile,
                   release_points_file: Path) -> None:
    """Raise if this config no longer matches the run already in progress.

    Absent manifest is fine: runs started before this existed, and the first
    chunk of a new run, both legitimately have none.
    """
    recorded = read_manifest(site, profile)
    if recorded is None:
        return

    current = site.fingerprint()
    if recorded.get("fingerprint") != current:
        raise ConfigError(
            f"{site.run_name}: the config has changed since this run was started.\n"
            f"  manifest {recorded.get('fingerprint')}  (written {recorded.get('created')})\n"
            f"  config   {current}\n"
            f"  Chunks already written belong to the earlier definition. Bump `version` to\n"
            f"  start a separate run, or pass --ignore-manifest if you know the change is\n"
            f"  immaterial."
        )

    recorded_points = (recorded.get("release_points") or {}).get("sha256")
    if recorded_points and release_points_file.is_file():
        actual = file_sha256(release_points_file)
        if actual != recorded_points:
            raise ConfigError(
                f"{site.run_name}: the release points have changed since this run was "
                f"started.\n  Chunks already written used different source locations.\n"
                f"  Bump `version` to start a separate run, or pass --ignore-manifest."
            )
