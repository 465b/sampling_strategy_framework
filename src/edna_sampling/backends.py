"""Launching a run's chunks locally, and reporting progress.

A production run is one job per chunk (400 for the current experiments), started
as a bounded pool of `edna run --chunk N` child processes.

Chunk numbers are always an explicit list, so `--resume` is just "submit the
chunks that are not finished" rather than a special mode.

There is deliberately no scheduler backend. `edna run --chunk N` is the whole
integration point: one chunk, one process, no shared state between chunks, so a
cluster user wraps it in whatever their site expects - a SLURM array job, a PBS
script, GNU parallel - without this package needing to model any of them.
`edna status --format chunks --resume` prints the outstanding chunks as an array
spec, which is what makes that practical.

A finished chunk is one with `edna_chunk.json` (see `chunks.py`), for every
run whose manifest says so. Runs started before that record existed keep the
older rule: caseInfo.json plus one statistics file per statistic.

To stop a local submit without killing its chunks, create `<run>/STOP`: no new
chunk is started, the running ones finish, and `submit` then exits.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from edna_sampling.config import ConfigError, MachineProfile, SiteConfig
from edna_sampling.params import chunk_run_name, root_output_dir

__all__ = [
    "COMPLETE", "PARTIAL", "MISSING",
    "chunk_dir", "chunk_state", "dir_state", "stats_file", "run_status",
    "incomplete_chunks", "select_chunks", "compact", "stop_path", "submit_local",
]

COMPLETE = "complete"
PARTIAL = "partial"     # directory exists but the expected output does not
MISSING = "missing"


def chunk_dir(site: SiteConfig, profile: MachineProfile, chunk_number: int) -> Path:
    """Directory OceanTracker writes one chunk into."""
    return root_output_dir(site, profile) / chunk_run_name(site, chunk_number)


def stats_file(chunk: Path, name: str) -> Path | None:
    """The statistics file of the statistic called `name` in one chunk directory,
    or None.

    OceanTracker names it `stats_<kind>_<NNN>_<name>.nc`. Matched exactly rather
    than with a `stats_*<name>.nc` glob, which would also find the file of a
    statistic whose name merely ends in `name` (`near_full` for `full`).
    """
    pattern = re.compile(r"stats_.+_\d{3}_" + re.escape(name) + r"\.nc")
    matches = sorted(p for p in Path(chunk).glob("stats_*.nc") if pattern.fullmatch(p.name))
    return matches[0] if matches else None


def dir_state(d: Path, site: SiteConfig, *, require_record: bool) -> str:
    """State of one chunk directory, wherever it is (also an incoming copy).

    "Complete" needs caseInfo.json plus one statistics file per configured
    statistic, and, when `require_record`, the chunk's `edna_chunk.json`.
    Checking the stats files matters: a job that dies partway leaves a
    directory and a case file behind, and counting that as done would silently
    drop release groups from the analysis. The record closes the remaining gap,
    a chunk killed after OceanTracker returned but before `edna run` finished.
    """
    from edna_sampling.chunks import RECORD_NAME

    d = Path(d)
    if not d.is_dir():
        return MISSING
    if not (d / "caseInfo.json").is_file():
        return PARTIAL
    for spec in site.stats:
        if stats_file(d, spec.name) is None:
            return PARTIAL
    if require_record and not (d / RECORD_NAME).is_file():
        return PARTIAL
    return COMPLETE


def _requires_record(site: SiteConfig, profile: MachineProfile) -> bool:
    from edna_sampling.manifest import requires_chunk_records
    return requires_chunk_records(site, profile)


def chunk_state(site: SiteConfig, profile: MachineProfile, chunk_number: int,
                *, require_record: bool | None = None) -> str:
    """Whether a chunk has finished, started, or not been run.

    `require_record` defaults to what the run's manifest says (see
    `manifest.write_manifest`).
    """
    if require_record is None:
        require_record = _requires_record(site, profile)
    return dir_state(chunk_dir(site, profile, chunk_number), site,
                     require_record=require_record)


def run_status(site: SiteConfig, profile: MachineProfile,
               chunks: list[int] | None = None) -> dict[str, list[int]]:
    """Chunk numbers grouped by state, over `chunks` (default: the whole run)."""
    require = _requires_record(site, profile)
    out: dict[str, list[int]] = {COMPLETE: [], PARTIAL: [], MISSING: []}
    for n in (chunks if chunks is not None else range(1, site.n_chunks + 1)):
        out[chunk_state(site, profile, n, require_record=require)].append(n)
    return out


def incomplete_chunks(site: SiteConfig, profile: MachineProfile,
                      chunks: list[int] | None = None) -> list[int]:
    """Chunks that still need running, in order (within `chunks`, if given)."""
    status = run_status(site, profile, chunks)
    return sorted(status[PARTIAL] + status[MISSING])


def select_chunks(site: SiteConfig, profile: MachineProfile,
                  chunks: list[int] | None, resume: bool) -> list[int]:
    """What `submit` and `all` run: the given chunks (default: all), and with
    `resume` only the unfinished ones among them."""
    if resume:
        return incomplete_chunks(site, profile, chunks)
    return list(chunks) if chunks is not None else list(range(1, site.n_chunks + 1))


def compact(nums) -> str:
    """1,2,3,7 -> 1-3,7"""
    nums = sorted(nums)
    if not nums:
        return ""
    parts, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = n
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


def stop_path(site: SiteConfig, profile: MachineProfile) -> Path:
    """Create this file to drain a running local submit."""
    return root_output_dir(site, profile) / "STOP"


def _interpreter(profile: MachineProfile) -> str:
    """Which python runs a chunk.

    Explicit `python:` in the profile always wins - which is how a cluster user
    points chunks at an environment that differs from the one submitting them.
    Otherwise use the interpreter we are running under, which is what the user
    has active.
    """
    if profile.python:
        return profile.python
    return sys.executable


def _run_command(site: SiteConfig, profile: MachineProfile, chunk_number: int) -> list[str]:
    """Command that runs one chunk.

    Invoked via `-m edna_sampling.cli` rather than the `edna` script so it works
    whether or not the environment's bin directory is on PATH - which it often
    is not inside a batch job.
    """
    return [_interpreter(profile), "-m", "edna_sampling.cli", "run",
            str(site.source_path), "--profile", str(_profile_ref(profile)),
            "--chunk", str(chunk_number)]


def _profile_ref(profile: MachineProfile) -> str:
    """How to name this profile in a generated command.

    The absolute path, not the short name: a batch job starts in an arbitrary
    working directory, where name lookup against ./profiles/ would not resolve.
    """
    return str(profile.source_path) if profile.source_path else profile.name


# --------------------------------------------------------------------------
# local backend
# --------------------------------------------------------------------------

def _tail(path: Path, n: int = 12) -> list[str]:
    """The last `n` non-blank lines of a log, for reporting a failure in place."""
    try:
        lines = [l.rstrip() for l in path.read_text(errors="replace").splitlines() if l.strip()]
    except OSError:
        return []
    return lines[-n:]


@dataclass
class LocalResult:
    launched: int
    failed: list[int]
    not_started: list[int] = field(default_factory=list)    # drained by STOP


def submit_local(site: SiteConfig, profile: MachineProfile, chunks: list[int],
                 *, n_parallel: int | None = None, poll_seconds: float = 5.0,
                 dry_run: bool = False, verbose: bool = False, echo=print) -> LocalResult:
    """Run `chunks` as child processes, at most `n_parallel` at a time.

    Each chunk's console output goes to `<output>/logs/chunk_NNN.log` rather than
    to the terminal, which would otherwise carry the interleaved progress of
    `n_parallel` OceanTracker runs at once. Nothing is lost: OceanTracker writes
    its own `run_log.txt` into every chunk directory, and these files additionally
    catch anything that fails before that log exists. `verbose=True` restores the
    firehose.

    When a chunk fails, the tail of its log is printed - otherwise the only signal
    would be an exit code, with the reason in a file the caller has to go and
    find.

    When `<run>/STOP` appears, no further chunk is started: the running ones
    finish and the rest come back in `not_started`. A STOP file that is already
    there at the start is an error rather than an instant drain, since it is
    most likely left over from the last one.

    Every line is prefixed with the time, for the submit log that `tee` keeps."""
    stop = stop_path(site, profile)

    def say(msg: str) -> None:
        echo(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}")

    if n_parallel is None:
        n_parallel = profile.n_parallel_jobs
    if n_parallel < 1:
        raise ConfigError(f"profile {profile.name!r}: local.n_parallel_jobs must be >= 1")

    if dry_run:
        for n in chunks:
            echo(" ".join(shlex.quote(c) for c in _run_command(site, profile, n)))
        return LocalResult(launched=0, failed=[])

    if stop.exists():
        raise ConfigError(f"{stop} exists, left over from draining an earlier submit. "
                          f"Delete it to start chunks again.")

    if n_parallel > 1 and profile.processors is None:
        echo(f"warning: profile {profile.name!r} sets no `processors`, so each of the "
             f"{n_parallel} concurrent chunks uses OceanTracker's default of every core. "
             f"Set `processors:` in the profile to the threads per chunk.")

    log_dir = root_output_dir(site, profile) / "logs"
    if not verbose:
        log_dir.mkdir(parents=True, exist_ok=True)

    def _log_path(n: int) -> Path:
        return log_dir / f"chunk_{n:03d}.log"

    running: dict[int, subprocess.Popen] = {}
    handles: dict[int, object] = {}
    failed: list[int] = []
    pending = list(chunks)
    launched = 0

    drained = False
    while pending or running:
        for n, proc in list(running.items()):
            if proc.poll() is not None:
                del running[n]
                handle = handles.pop(n, None)
                if handle is not None:
                    handle.close()
                if proc.returncode != 0:
                    failed.append(n)
                    say(f"chunk {n}: FAILED (exit {proc.returncode})")
                    if not verbose:
                        echo(f"  {_log_path(n)}")
                        for line in _tail(_log_path(n)):
                            echo(f"  | {line}")
                else:
                    say(f"chunk {n}: done")
        if pending and not drained and stop.exists():
            drained = True
            say(f"{stop.name} found: not starting {len(pending)} queued chunk(s) "
                f"[{compact(pending)}]; waiting for {len(running)} running")
        while pending and not drained and len(running) < n_parallel:
            n = pending.pop(0)
            if verbose:
                running[n] = subprocess.Popen(_run_command(site, profile, n))
            else:
                handles[n] = _log_path(n).open("w")
                # Unbuffered, or the merged log lies about order: writing to a
                # file, the child's stdout block-buffers while its stderr does
                # not, so a traceback can land *before* the output it followed -
                # and the failure tail below would then show progress lines
                # instead of the error.
                env = dict(os.environ, PYTHONUNBUFFERED="1")
                running[n] = subprocess.Popen(_run_command(site, profile, n),
                                              stdout=handles[n],
                                              stderr=subprocess.STDOUT,
                                              env=env)
            launched += 1
            say(f"chunk {n}: started (pid {running[n].pid}), "
                f"{len(running)}/{n_parallel} running, {len(pending)} queued")
        if drained and not running:
            break
        if running:
            time.sleep(poll_seconds)

    return LocalResult(launched=launched, failed=sorted(failed),
                       not_started=sorted(pending))
