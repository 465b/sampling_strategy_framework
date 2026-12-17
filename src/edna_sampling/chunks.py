"""Per-chunk files: the completion record and the lock held while a chunk runs.

`edna_chunk.json` is written into a chunk's directory as the very last step of
`edna run`, after OceanTracker has returned successfully and the grid file has
been shared. Its presence is what "finished" means: a chunk whose process died
at any earlier point has no record, whatever else it left behind. Anything that
moves or collects chunks (a copy from a cluster's scratch space, a script
gathering chunks run on several machines) can therefore pick finished chunks
by the record alone.

It also says what produced the chunk: host, times, peak memory, the experiment
fingerprint, the release points' hash, the software environment and every file
with its size. `verify_chunk` checks a chunk directory against it and against
the config, wherever the directory is; how chunks are distributed and brought
together is left to the user.

The lock lives outside the chunk directory, in `<run>/locks/`, because
OceanTracker deletes and recreates a run's output directory when it starts.
"""

from __future__ import annotations

import json
import os
import re
import resource
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from edna_sampling.config import ConfigError, MachineProfile, SiteConfig

__all__ = [
    "RECORD_NAME", "RECORD_VERSION", "read_record", "write_record", "record_files",
    "files_mismatch", "verify_chunk",
    "ChunkLock", "ChunkLocked", "ChunkFailed", "lock_path",
]

RECORD_NAME = "edna_chunk.json"
RECORD_VERSION = 1


class ChunkFailed(RuntimeError):
    """OceanTracker ran but did not finish the chunk.

    OceanTracker catches every exception itself, writes its error log and
    returns normally, with None instead of the case-info path. Without this the
    chunk would exit 0 and `edna submit` would report it done.
    """


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def peak_rss_gb() -> float:
    """This process's own peak resident memory.

    OceanTracker's `max_memory_usedGB` is the whole machine's, which says
    nothing about one chunk when several run at once.
    """
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss     # KiB on Linux
    return round(kb / 1024 ** 2, 3)


def _numba_threading_layer() -> str | None:
    """The layer numba actually used. Only known after a parallel function ran,
    which it has by the time a chunk's record is written."""
    try:
        import numba
        return numba.threading_layer()
    except Exception:
        return None


def record_files(chunk: Path) -> dict[str, int | str]:
    """Every file under a chunk directory with its size, the record excluded.

    Symlinks are listed by their target instead of a size, since the target may
    not exist where the chunk is copied to. `files_mismatch` checks the list
    against what is there, which catches a copy that stopped partway.
    """
    chunk = Path(chunk)
    out: dict[str, int | str] = {}
    for p in sorted(chunk.rglob("*")):
        rel = p.relative_to(chunk).as_posix()
        if rel == RECORD_NAME or rel.startswith(f".{RECORD_NAME}"):
            continue
        if p.is_symlink():
            out[rel] = f"-> {os.readlink(p)}"
        elif p.is_file():
            out[rel] = p.stat().st_size
    return out


def write_record(site: SiteConfig, profile: MachineProfile, chunk_number: int,
                 chunk: Path, *, started: str, wall_seconds: float,
                 release_points_sha256: str, n_release_groups: int,
                 case_info: Path) -> Path:
    """Write `edna_chunk.json` atomically: to a temporary name, then renamed."""
    from edna_sampling.manifest import environment
    from edna_sampling.pipeline import hindcast_files

    try:
        n_hindcast = len(hindcast_files(site, profile))
    except ConfigError:
        n_hindcast = None
    payload = {
        "record_version": RECORD_VERSION,
        "run_name": site.run_name,
        "chunk": chunk_number,
        "n_release_groups": n_release_groups,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started": started,
        "finished": _now(),
        "wall_seconds": round(wall_seconds, 1),
        "peak_rss_gb": peak_rss_gb(),
        "processors": profile.processors,
        "profile": str(profile.source_path) if profile.source_path else profile.name,
        "hindcast": {"input_dir": str(profile.hindcast(site.hindcast).input_dir),
                     "n_files": n_hindcast},
        "fingerprint": site.fingerprint(),
        "release_points_sha256": release_points_sha256,
        "environment": environment(),
        "numba_threading_layer": _numba_threading_layer(),
        "case_info": Path(case_info).name,
        "files": record_files(chunk),
    }
    target = Path(chunk) / RECORD_NAME
    tmp = target.with_name(f".{RECORD_NAME}.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, target)
    return target


def read_record(chunk: Path) -> dict | None:
    """A chunk's record, or None if it has none. Raises on a corrupt one."""
    path = Path(chunk) / RECORD_NAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: chunk record is not valid JSON - {exc}") from exc


def files_mismatch(chunk: Path, record: dict) -> list[str]:
    """Files listed in a chunk's record that are missing or differ in size."""
    expected = record.get("files") or {}
    actual = record_files(chunk)
    bad = []
    for name, want in expected.items():
        got = actual.get(name)
        if got is None:
            bad.append(f"{name} missing")
        elif got != want:
            bad.append(f"{name}: {got} (record says {want})")
    return bad


def verify_chunk(site: SiteConfig, chunk: Path, *,
                 release_points_sha256: str | None = None) -> list[str]:
    """What is wrong with a finished chunk directory, wherever it is; [] if
    nothing.

    Checks that it is finished and intact (record present, caseInfo.json and
    every statistics file, every file the record lists with its size) and that
    it belongs to this experiment (run name and chunk number, fingerprint and,
    if given, the release points' hash). It says nothing about the software
    the chunk ran with: whether chunks from different environments may be
    combined is the user's decision. Compare `read_record(chunk)["environment"]`
    for that.
    """
    from edna_sampling.backends import COMPLETE, dir_state

    chunk = Path(chunk)
    try:
        record = read_record(chunk)
    except ConfigError as exc:
        return [str(exc)]
    if record is None:
        return [f"no {RECORD_NAME}: not finished, or run before records existed"]
    problems = []
    named = re.fullmatch(re.escape(site.run_name) + r"_chunk_(\d+)", chunk.name)
    if record.get("run_name") != site.run_name or (
            named and record.get("chunk") != int(named.group(1))):
        problems.append(f"record is for {record.get('run_name')} chunk {record.get('chunk')}")
    problems += files_mismatch(chunk, record)
    if dir_state(chunk, site, require_record=True) != COMPLETE:
        problems.append("no caseInfo.json, or a statistics file is missing")
    if record.get("fingerprint") != site.fingerprint():
        problems.append(f"fingerprint {record.get('fingerprint')} "
                        f"(config {site.fingerprint()})")
    if (release_points_sha256 is not None
            and record.get("release_points_sha256") != release_points_sha256):
        problems.append("release points differ from the config's point file")
    return problems


# --------------------------------------------------------------------------
# lock
# --------------------------------------------------------------------------

class ChunkLocked(ConfigError):
    """Another live process is already running this chunk."""


def lock_path(site: SiteConfig, profile: MachineProfile, chunk_number: int) -> Path:
    from edna_sampling.params import root_output_dir
    return root_output_dir(site, profile) / "locks" / f"chunk_{chunk_number:03d}.lock"


def _boot_id() -> str | None:
    """Changes on every reboot, so a lock from before one is known to be stale
    even if its pid has since been reused."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True             # exists, owned by someone else
    return True


@dataclass
class ChunkLock:
    """Exclusive claim on one chunk, held for the duration of `edna run`.

    Created with O_EXCL, so two processes cannot both hold it. A lock left by
    a process that has gone (same host, and either the pid is dead or the
    machine has rebooted since) is taken over. A lock held on another host is
    never taken over: this machine cannot tell whether that process is alive.
    Remove the file by hand once you know it is not.
    """
    path: Path

    def _payload(self) -> dict:
        return {"host": socket.gethostname(), "pid": os.getpid(),
                "boot_id": _boot_id(), "since": _now()}

    def _read(self) -> dict | None:
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError):
            return {}

    def _stale(self, held: dict) -> bool:
        if held.get("host") != socket.gethostname():
            return False
        if held.get("boot_id") and held.get("boot_id") != _boot_id():
            return True
        pid = held.get("pid")
        return isinstance(pid, int) and not _alive(pid)

    def _create(self) -> bool:
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as fh:
            json.dump(self._payload(), fh)
        return True

    def acquire(self, *, echo=print) -> "ChunkLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self._create():
            held = self._read()
            if held is None:                        # released in between
                if not self._create():
                    raise ChunkLocked(f"{self.path}: taken by another process just now")
            elif held and self._stale(held):
                if echo:
                    echo(f"  taking over stale lock {self.path.name} "
                         f"(pid {held.get('pid')} on {held.get('host')} is gone)")
                self.path.unlink(missing_ok=True)
                if not self._create():
                    raise ChunkLocked(f"{self.path}: taken by another process just now")
            else:
                who = (f"pid {held.get('pid')} on {held.get('host')} since "
                       f"{held.get('since')}" if held else "an unreadable lock")
                raise ChunkLocked(
                    f"{self.path.stem} is already running: {who}.\n"
                    f"  If that process is gone, delete {self.path}.")
        # Two processes that both judged the same lock stale could each unlink
        # and recreate it; only the one whose pid is in the file goes ahead.
        mine = self._read() or {}
        if mine.get("pid") != os.getpid() or mine.get("host") != socket.gethostname():
            raise ChunkLocked(f"{self.path}: taken by another process just now")
        return self

    def release(self) -> None:
        held = self._read() or {}
        if held.get("pid") == os.getpid() and held.get("host") == socket.gethostname():
            self.path.unlink(missing_ok=True)

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False
