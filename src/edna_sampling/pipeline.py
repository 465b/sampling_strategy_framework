"""Pipeline stages: the glue between a config and the low-level modules.

Each stage is a plain function taking a `SiteConfig` and a `MachineProfile`, so
the CLI stays thin and the stages remain callable from a notebook or a test.
Stages are idempotent: running one twice does no extra work.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from edna_sampling.chunks import ChunkFailed
from edna_sampling.config import ConfigError, MachineProfile, SiteConfig
from edna_sampling.mesh import load_mesh

__all__ = [
    "release_points_path",
    "release_points_figure_path",
    "hindcast_files",
    "ensure_release_points",
    "run_chunk",
    "ChunkFailed",
    "share_grid_file",
    "run_all",
]


def release_points_path(site: SiteConfig) -> Path:
    """Where this run's release points are cached.

    Keyed by `run_name`, so bumping `version` forks the cache rather than
    silently reusing an earlier version's source locations. Lives beside the
    site config, because the points are part of the experiment's definition
    rather than of its output.
    """
    if site.source_path is None:
        raise ConfigError("release_points_path needs a config loaded from a file")
    return site.source_path.parent / f"{site.run_name}_lloyd_points.csv"


def release_points_figure_path(site: SiteConfig, profile: MachineProfile) -> Path:
    """Diagnostic figure showing the generated source distribution."""
    return Path(profile.output_root) / f"{site.run_name}_release_points.png"


def _time_index(path: str) -> list[tuple[int, int, str]]:
    """Sort key putting hindcast files in time order.

    Natural ordering over the *whole path*, so runs of digits compare as numbers:
    `schout_2.nc` before `schout_10.nc`, and `2018/2/` before `2018/10/`.

    The directory part matters. SCHISM output is commonly split into per-month
    directories whose file numbering restarts at 1, so a hindcast spanning
    several months has a `schout_1.nc` in each. Sorting on the filename alone
    would interleave January, February and March - silently, and the
    flooded-fraction mask is computed over exactly this ordering.

    Each element is (is_text, number, text) so the key is totally ordered even
    when paths differ in shape.
    """
    parts = re.split(r"(\d+)", str(path))
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in parts]


def hindcast_files(site: SiteConfig, profile: MachineProfile) -> list[str]:
    """Hindcast files for this run, in time order."""
    entry = profile.hindcast(site.hindcast)
    if not entry.input_dir.is_dir():
        raise ConfigError(
            f"hindcast directory does not exist: {entry.input_dir}\n"
            f"  (profile {profile.name!r}, hindcast {site.hindcast!r})"
        )
    files = sorted(glob.glob(str(entry.input_dir / entry.file_mask)), key=_time_index)
    if not files:
        raise ConfigError(
            f"no files matching {entry.file_mask!r} in {entry.input_dir} "
            f"(profile {profile.name!r})"
        )
    return files


def ensure_release_points(
    site: SiteConfig,
    profile: MachineProfile,
    *,
    force: bool = False,
    make_figure: bool = True,
) -> tuple[np.ndarray, bool]:
    """Load this run's release points, generating and caching them if needed.

    Returns (points, generated), where `generated` says whether the relaxation
    actually ran. Every chunk of a run calls this and must get the same points,
    which is why the result is cached rather than recomputed per job.
    """
    site.validate_inputs(profile)
    analysed = site.statistic()          # fails before modelling if ambiguous
    cache = release_points_path(site)

    if cache.exists() and not force:
        points = np.loadtxt(cache, delimiter=",")
        if points.ndim != 2 or points.shape[1] != 2:
            raise ConfigError(f"{cache}: expected an (n, 2) array of lon/lat, got {points.shape}")
        if len(points) != site.release_points.n:
            raise ConfigError(
                f"{cache} holds {len(points)} points but {site.run_name} declares "
                f"release_points.n = {site.release_points.n}.\n"
                f"  Either restore the matching cache, bump `version`, or regenerate with --force."
            )
        return points, False

    from edna_sampling.mesh import ensure_mesh
    from edna_sampling.release_points import detect_flooded_fraction_reader

    rp = site.release_points
    hindcast_paths = None
    hindcast_type = None
    if rp.min_flooded_fraction is not None:
        # the flooded-fraction mask must be computed over the same record the
        # model itself reads, or "always wet" means something different to the
        # two of them
        hindcast_paths = hindcast_files(site, profile)
        hindcast_type = detect_flooded_fraction_reader(
            hindcast_paths, profile.hindcast(site.hindcast).reader_type)

    mesh = load_mesh(ensure_mesh(profile, site.hindcast))
    points = _generate(site, mesh, hindcast_paths, hindcast_type)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(cache, points, delimiter=",")

    if make_figure:
        _write_figure(site, profile, points, mesh)
    return points, True


def _generate(site: SiteConfig, mesh, hindcast_paths: Sequence[str] | None,
              hindcast_type: str | None) -> np.ndarray:
    from edna_sampling.release_points import generate_release_locations_using_lloyd_relax

    rp = site.release_points
    points = generate_release_locations_using_lloyd_relax(
        mesh=mesh,
        path_to_polygon=str(site.domain),
        depth_range=rp.depth_range,
        n_points=rp.n,
        seed=rp.seed,
        hindcast_output_paths=list(hindcast_paths) if hindcast_paths else None,
        min_flooded_fraction=rp.min_flooded_fraction,
        hindcast_type=hindcast_type,
        minimum_total_water_depth=site.model.minimum_total_water_depth,
        echo=print,
    )
    points = np.asarray(points, dtype=float)
    if len(points) != rp.n:
        raise ConfigError(
            f"{site.run_name}: relaxation returned {len(points)} points, expected {rp.n}"
        )
    return points


def _write_figure(site: SiteConfig, profile: MachineProfile, points: np.ndarray,
                  mesh) -> Path:
    import matplotlib
    matplotlib.use("Agg")           # stages must work over ssh with no display
    import matplotlib.pyplot as plt

    from edna_sampling.release_points import plot_release_points

    # centre the diagnostic on the largest stats grid, so the figure shows the
    # sources in the context of the region they are actually counted over
    widest = max(site.stats_grids.values(), key=lambda g: g.span[0] * g.span[1])
    out = release_points_figure_path(site, profile)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, _ = plot_release_points(
        mesh=mesh,
        points=points,
        depth_range=site.release_points.depth_range,
        bbox_poly_coords=np.loadtxt(site.domain, delimiter=","),
        stats_grid_center=list(widest.center),
        stats_grid_span=list(widest.span),
        save_path=str(out),
    )
    plt.close(fig)
    return out


def run_chunk(
    site: SiteConfig,
    profile: MachineProfile,
    chunk_number: int,
    *,
    ignore_manifest: bool = False,
    dry_run: bool = False,
    echo=print,
) -> Path:
    """Run one chunk of a site's release groups. Returns its output directory.

    This is what `edna run --chunk N` does, and the whole integration point for
    running on a cluster: one chunk is one independent process, so a job script
    calls this (or the CLI) once per array index.

    The two guards are the reason to call this rather than assembling
    `build_params` output yourself:

    * the release points must already be cached. Generating them here would have
      every chunk of a run racing to write the same file, and chunks could then
      disagree about where the sources are.
    * the config must not have changed since the run started, which
      `check_manifest` enforces. Pass ``ignore_manifest=True`` only when you mean
      to continue a run under an edited config.

    `dry_run` creates the output directory and returns without calling
    OceanTracker, which is enough to check paths and parameters.

    A real run additionally:

    * holds `<run>/locks/chunk_NNN.lock` while it runs, so a second process
      started on the same chunk (a restarted `submit` whose children are still
      running) refuses instead of running it twice;
    * raises `ChunkFailed` when OceanTracker reports failure, so the process
      exits non-zero;
    * writes `edna_chunk.json` into the chunk directory as its last act. Only a
      chunk with that record counts as complete (see `backends.chunk_state`).
    """
    import time

    from edna_sampling.params import build_params

    site.validate_inputs(profile)

    cache = release_points_path(site)
    if not cache.exists():
        config_ref = site.source_path if site.source_path is not None else "<config>"
        raise ConfigError(
            f"release points not generated yet: {cache}\n"
            f"  Run once, before submitting any chunk:  edna points {config_ref} "
            f"--profile {profile.name}"
        )
    if not ignore_manifest:
        from edna_sampling.manifest import check_manifest
        check_manifest(site, profile, cache)

    points = np.loadtxt(cache, delimiter=",")
    params = build_params(site, profile, chunk_number, points)

    out = Path(params["run_output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    if echo:
        echo(f"{site.run_name}: chunk {chunk_number}/{site.n_chunks}, "
             f"{len(params['release_groups'])} release group(s) -> {out}")
    if dry_run:
        if echo:
            echo("dry run; not calling oceantracker")
        return out

    from edna_sampling.backends import stats_file
    from edna_sampling.chunks import RECORD_NAME, ChunkLock, lock_path, write_record
    from edna_sampling.manifest import file_sha256

    points_sha256 = file_sha256(cache)
    lock = ChunkLock(lock_path(site, profile, chunk_number)).acquire(echo=echo)
    try:
        # a rerun is unfinished until it ends, whatever the last run left here
        (out / RECORD_NAME).unlink(missing_ok=True)
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        t0 = time.perf_counter()

        # imported here, not at module scope: importing oceantracker takes
        # seconds and prints a banner, and nothing else in this module needs it
        from oceantracker import main as ot_main
        case_info = ot_main.run(params)
        if case_info is None or not Path(case_info).is_file():
            logs = sorted(p.name for p in out.glob("*.err")) or ["run_log / caseLog files"]
            raise ChunkFailed(
                f"{site.run_name}: chunk {chunk_number}: OceanTracker reported an error and "
                f"did not finish.\n  See {out}/ ({', '.join(logs)}).")
        missing = [s.name for s in site.stats if stats_file(out, s.name) is None]
        if missing:
            raise ChunkFailed(
                f"{site.run_name}: chunk {chunk_number}: OceanTracker finished but wrote no "
                f"statistics file for {', '.join(missing)}")

        if not site.model.grid_file_per_chunk:
            share_grid_file(out, echo=echo)
        record = write_record(site, profile, chunk_number, out,
                              started=started, wall_seconds=time.perf_counter() - t0,
                              release_points_sha256=points_sha256,
                              n_release_groups=len(params["release_groups"]),
                              case_info=Path(case_info))
        if echo:
            echo(f"  wrote {record}")
    finally:
        lock.release()
    return out


GRID_FILE = "grid000.nc"


def share_grid_file(chunk_out: Path, *, echo=print) -> Path | None:
    """Replace a finished chunk's `grid000.nc` with a link to one shared copy.

    OceanTracker writes the hindcast's grid into every run directory - 27 MB for
    the Hauraki Gulf, so ~11 GB across a 400-chunk run, all identical. The first
    chunk to finish moves its copy to the run directory (the chunk directory's
    parent); every chunk then holds a relative symlink `grid000.nc ->
    ../grid000.nc`, so OceanTracker's own output readers, which look for the grid
    beside the chunk's caseInfo.json, keep working.

    A chunk's grid is only replaced if it matches the shared one variable for
    variable (attributes aside: each carries its creation time). One that
    differs - a chunk run against another hindcast or OceanTracker version - is
    kept, with a warning, since it is then the only record of that chunk's grid.

    Returns the shared file, or None when the chunk keeps its own copy.
    """
    chunk_out = Path(chunk_out)
    own = chunk_out / GRID_FILE
    shared = chunk_out.parent / GRID_FILE
    if own.is_symlink() or not own.is_file():
        return None
    if not shared.exists():
        try:
            # atomic, and fails if another chunk got there first
            os.link(own, shared)
        except FileExistsError:
            pass
        except OSError:
            # a filesystem without hard links: copy, then rename into place
            tmp = shared.with_name(f".{GRID_FILE}.{os.getpid()}")
            shutil.copyfile(own, tmp)
            os.replace(tmp, shared)
    if not os.path.samefile(own, shared) and not _same_grid(own, shared):
        if echo:
            echo(f"  warning: {own} differs from the run's shared {shared.name}; "
                 f"keeping this chunk's own copy")
        return None
    own.unlink()
    own.symlink_to(Path("..") / GRID_FILE)
    return shared


def _same_grid(a: Path, b: Path) -> bool:
    """Whether two grid files hold the same variables, ignoring attributes."""
    import xarray as xr
    with xr.open_dataset(a) as da, xr.open_dataset(b) as db:
        return da.equals(db)


def run_all(
    site: SiteConfig,
    profile: MachineProfile,
    *,
    chunks: Sequence[int] | None = None,
    resume: bool = False,
    n_parallel: int | None = None,
    verbose: bool = False,
    ignore_manifest: bool = False,
    subsample: int = 5,
    policy: str = "weight",
    condensed_dir: Path | None = None,
    figures_out: Path | None = None,
    time_index: int | None = None,
    echo=print,
) -> dict:
    """Everything downstream of the release points: submit, condense, figures.

    The three stages are separate commands because that is where the desktop/HPC
    round trip happens - but on one machine, running a site end to end is a
    single act, and the intermediate arguments are almost always the defaults.

    Release points are a precondition, not a step: they want looking at before
    committing to a few hundred model runs, and generating them here would let
    a typo in the config silently move every source. Run `edna points` first.

    Stops at the first stage that fails rather than carrying on. A condensed
    product built from a run with failed chunks is not obviously wrong when you
    open it - it just quietly holds fewer sources than the config declares - so
    the failure is worth more than the artifact. Re-run with `resume=True` once
    the cause is fixed.

    Every statistic is condensed, each to its own product (in `condensed_dir`
    if given, else beside the run output); the figures are made from the one
    the analysis reads (`analysis.statistic`).

    Returns {'chunks', 'condensed', 'products', 'figures', 'results'}:
    `condensed` is the analysed statistic's product, `products` every one
    written, and `figures` and `results` what `write_figures` and
    `site_results` produced.
    """
    from edna_sampling.backends import compact, select_chunks, submit_local
    from edna_sampling.condense import condense_all, open_condensed
    from edna_sampling.figures import site_results, write_figures
    from edna_sampling.manifest import check_manifest, write_manifest

    site.validate_inputs(profile)
    analysed = site.statistic()          # fails before modelling if ambiguous
    cache = release_points_path(site)
    if not cache.exists():
        raise ConfigError(
            f"release points not generated yet: {cache}\n"
            f"  Run once before this:  edna points <config> --profile {profile.name}"
        )

    # ---- 1. model ------------------------------------------------------
    wanted = select_chunks(site, profile, chunks, resume)

    result = None
    if not wanted:
        echo(f"{site.run_name}: all selected chunk(s) already complete")
    else:
        if not ignore_manifest:
            check_manifest(site, profile, cache)
        echo(f"  provenance: {write_manifest(site, profile, cache, chunks=wanted, n_parallel=n_parallel, action='all')}")
        echo(f"{site.run_name}: {len(wanted)} chunk(s) locally [{compact(wanted)}]")
        result = submit_local(site, profile, wanted, n_parallel=n_parallel,
                              dry_run=False, verbose=verbose)
        if result.failed or result.not_started:
            raise ConfigError(
                f"{site.run_name}: {len(result.failed)} chunk(s) failed"
                + (f" [{compact(result.failed)}]" if result.failed else "")
                + (f", {len(result.not_started)} not started (STOP) "
                   f"[{compact(result.not_started)}]" if result.not_started else "")
                + ".\n  Nothing was condensed. See <output>/logs/chunk_NNN.log, then "
                  "re-run with resume=True."
            )

    # ---- 2. condense ---------------------------------------------------
    echo(f"{site.run_name}: condensing {', '.join(s.name for s in site.stats)}")
    products = condense_all(site, profile, out_dir=condensed_dir, subsample=subsample,
                            policy=policy, echo=echo)
    for p in products:
        echo(f"  wrote {p}  ({p.stat().st_size / 1e6:.1f} MB)")
    condensed = products[[s.name for s in site.stats].index(analysed.name)]

    # ---- 3. figures ----------------------------------------------------
    a = site.analysis
    # beside whatever was actually written, so --condensed-dir carries the
    # figures with it - the same default `edna figures` uses
    out_dir = (Path(figures_out) if figures_out is not None
               else condensed.parent / "figures" / analysed.name)
    ds = open_condensed(condensed)
    try:
        results = site_results(
            ds, filtered_volume=site.filtered_volume,
            threshold_copies=a.detection.threshold_copies,
            n_stations=a.optimizer.n_stations, optimizer=a.optimizer.kind,
            random_seed=a.optimizer.random_seed, k_max=a.sweeps.n_stations_max,
            comparison=a.detection.comparison,
            optimizer_options=a.optimizer.options,
            time_index=time_index)
        written = write_figures(ds, results, out_dir)
    finally:
        ds.close()

    echo(f"  {results['sources_covered']}/{results['n_sources']} sources "
         f"({results['coverage_fraction']:.1%}) from "
         f"{results['useful_stations']} station(s) at t={results['time_index']}")
    for p in written:
        echo(f"  wrote {p}")

    return {"chunks": result, "condensed": condensed, "products": products,
            "figures": written, "results": results}
