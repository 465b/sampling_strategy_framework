"""Command line interface.

    edna info   <config> [--profile P]        summarise an experiment
    edna mesh   <config>  --profile P         derive/cache the hindcast's mesh
    edna points <config>  --profile P         generate/load the release points
    edna params <config>  --profile P --chunk N   print one chunk's parameters
    edna run    <config>  --profile P --chunk N   run one chunk
    edna submit <config>  --profile P             launch every chunk locally
    edna status <config>  --profile P             how far along a run is
    edna verify <config>  --profile P             check finished chunks against the config
    edna condense <config> --profile P            chunks -> a portable netCDF per statistic
    edna figures  <config> --profile P            figures + derived numbers
    edna all      <config> --profile P            submit + condense + figures

The stages are separate commands on purpose: `points` is seconds on a laptop and
wants eyeballing, `run` is one chunk. That boundary is where the desktop/HPC
round trip happens. `all` is for when it does not: one machine, one sitting,
everything downstream of the release points. It deliberately stops short of
`points`, which wants looking at before committing to a few hundred model runs.

`submit` only runs chunks locally. On a cluster, submit `edna run --chunk N`
yourself - one chunk is one independent process with no shared state, so it maps
onto a job array directly, and `edna status --format chunks --resume` gives you
the outstanding chunks as an array spec.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from edna_sampling import __version__
from edna_sampling.config import ConfigError, MachineProfile, SiteConfig

__all__ = ["main"]


def _resolve_profile(value: str | None) -> MachineProfile:
    """Accept a profile name or a path."""
    if value is None:
        raise ConfigError(
            "no machine profile given. Pass --profile <name|path>.\n"
            "  A profile says where hindcasts and output live on this machine; "
            "start from profiles/template.yaml."
        )
    candidate = Path(value)
    if candidate.is_file():
        return MachineProfile.load(candidate)
    for root in (Path.cwd() / "profiles", Path(__file__).resolve().parents[1] / "profiles"):
        p = root / f"{value}.yaml"
        if p.is_file():
            return MachineProfile.load(p)
    known = sorted(p.stem for p in (Path.cwd() / "profiles").glob("*.yaml"))
    raise ConfigError(
        f"no machine profile {value!r}. Known here: {', '.join(known) or '(none)'}. "
        "Pass a path, or add profiles/<name>.yaml."
    )


def _cmd_info(args) -> int:
    site = SiteConfig.load(args.config)
    # resolve the profile before printing anything, so a bad --profile fails
    # fast instead of after a screenful of output
    profile = _resolve_profile(args.profile) if args.profile is not None else None

    print(f"experiment   {site.run_name}   (fingerprint {site.fingerprint()})")
    print(f"config       {site.source_path}")
    print(f"polygon      {site.domain}")
    hindcast_line = site.hindcast
    mesh_line = "(needs a profile to resolve)"
    if profile is not None:
        try:
            entry = profile.hindcast(site.hindcast)
            hindcast_line = f"{site.hindcast}  ->  {entry.input_dir}/{entry.file_mask}"
            mesh = profile.mesh_path(site.hindcast)
            state = "cached" if mesh.is_file() else "not derived yet - run `edna mesh`"
            mesh_line = f"{mesh}  [{'override' if entry.mesh else state}]"
        except ConfigError as exc:
            hindcast_line = f"{site.hindcast}  ->  {exc}"
            mesh_line = "-"
    print(f"hindcast     {hindcast_line}")
    print(f"mesh         {mesh_line}")
    print(f"sources      {site.release_points.n} points, depth "
          f"{site.release_points.depth_range[0]:g}-{site.release_points.depth_range[1]:g} m, "
          f"seed {site.release_points.seed}"
          + (f", min_flooded_fraction {site.release_points.min_flooded_fraction:g}"
             if site.release_points.min_flooded_fraction is not None else ""))
    pulse = site.source.particles_per_release(site.model.time_step)
    print(f"release      {pulse} particles every {site.model.time_step:g} s "
          f"({site.source.copies_per_particle:g} copies each)")
    when = (f"from {site.model.start}" if site.model.start
            else "from wherever the hindcast begins")
    decay = ("each copy decays (BinomialDecay)" if site.model.decay_mode == "copies"
             else "whole particles decay (CullRate)")
    print(f"duration     {site.model.duration_hours:g} h {when}, "
          f"eDNA half-life {site.model.half_life_hours:.4g} h "
          f"(decay rate {site.model.decay_rate * 3600:.4g} /h), {decay}")
    derived = site.model.particle_buffer_per_release_group is None
    print(f"particles    ~{site.particles_alive_at_end:,.0f} alive per source at the end of the run; "
          f"buffer {site.particle_buffer_size:,} per chunk"
          + (f" (derived) = ~{site.particles_in_buffer_at_peak:,.0f} in the buffer at "
             f"peak, dead ones included, x {site.particle_buffer_margin:g}"
             if derived else " (set in the config)"))
    print(f"chunks       {site.n_chunks} x {site.chunking.release_groups_per_chunk} release group(s)")
    for s in site.stats:
        try:
            g = s.grid(site.domain)
            dx, dy = g.cell_size_m
            detail = (f"{g.rows}x{g.cols}" + (f"x{s.layers}" if s.layers else "")
                      + f" @ {g.center[0]:g},{g.center[1]:g}, cells {dx:.4g} x {dy:.4g} m")
        except ConfigError as exc:
            detail = f"(grid unresolved: {exc})"
        # Surface the vertical selection: for a 3D statistic the reference frame,
        # for a 2D one the tow window. The window decides what fraction of the
        # water column is sampled at all, so it should never be implicit.
        if s.vertical_range_measured_relative_to:
            mode = f" [{s.vertical_range_measured_relative_to}]"
        elif s.near_seasurface is not None:
            mode = f" [top {s.near_seasurface:g} m below surface]"
        elif s.near_seabed is not None:
            mode = f" [within {s.near_seabed:g} m of seabed]"
        elif s.z_range is not None:
            mode = f" [z {s.z_range[0]:g} to {s.z_range[1]:g} m relative to mean water level]"
        else:
            mode = " [whole column]"
        chosen = " <- analysed" if (len(site.stats) > 1 and s.name == site.analysis.statistic) else ""
        print(f"stats        {s.name}  {s.kind}  {detail}{mode}{chosen}")

    a = site.analysis
    print(f"condense     {'tide-aware' if a.tide_aware else 'still-water'} volumes, "
          f"one product per statistic")
    print(f"detection    {a.detection.comparison} {a.detection.threshold_copies:g} copies in "
          f"{site.filtered_volume:g} m3 filtered "
          f"({a.detection.individuals_per_source:g} individuals x "
          f"{a.detection.sample_volume_m3:g} m3)")
    budget = (f", population {a.optimizer.genetic.population_size} x "
              f"{a.optimizer.genetic.n_generations} generations"
              if a.optimizer.kind == "genetic" else "")
    print(f"stations     {a.optimizer.n_stations} via {a.optimizer.kind} "
          f"(seed {a.optimizer.random_seed}{budget})")

    if profile is not None:
        from edna_sampling.params import root_output_dir
        from edna_sampling.pipeline import release_points_path
        cache = release_points_path(site)
        print(f"profile      {profile.name}")
        threads = (f"{profile.processors} thread(s)" if profile.processors is not None
                   else "OceanTracker's default threads (every core)")
        print(f"parallelism  {threads} per chunk, {profile.n_parallel_jobs} chunk(s) at once")
        print(f"output       {root_output_dir(site, profile)}")
        print(f"points       {cache}  [{'cached' if cache.exists() else 'not generated yet'}]")
    return 0


def _cmd_mesh(args) -> int:
    from edna_sampling.mesh import ensure_mesh, load_mesh

    site = SiteConfig.load(args.config)
    profile = _resolve_profile(args.profile)
    target = profile.mesh_path(site.hindcast)
    existed = target.is_file()
    path = ensure_mesh(profile, site.hindcast, force=args.force)
    if existed and not args.force:
        mesh = load_mesh(path)
        print(f"mesh for {site.hindcast!r} already cached: {path}")
        print(f"  {mesh.n_nodes:,} nodes, {mesh.n_triangles:,} triangles "
              f"(--force re-derives it)")
    else:
        print(f"mesh for {site.hindcast!r}: {path}")
    return 0


def _cmd_points(args) -> int:
    from edna_sampling.pipeline import (ensure_release_points, release_points_figure_path,
                                        release_points_path)
    site = SiteConfig.load(args.config)
    profile = _resolve_profile(args.profile)
    points, generated = ensure_release_points(
        site, profile, force=args.force, make_figure=not args.no_figure)
    verb = "generated" if generated else "loaded cached"
    print(f"{verb} {len(points)} release points for {site.run_name}")
    print(f"  {release_points_path(site)}")
    if generated and not args.no_figure:
        print(f"  {release_points_figure_path(site, profile)}   <- check this before running")
    return 0


def _cmd_params(args) -> int:
    import numpy as np
    from edna_sampling.params import build_params
    from edna_sampling.pipeline import release_points_path

    site = SiteConfig.load(args.config)
    profile = _resolve_profile(args.profile)
    cache = release_points_path(site)
    if not cache.exists():
        raise ConfigError(f"release points not generated yet. Run:\n  edna points {args.config}")
    points = np.loadtxt(cache, delimiter=",")
    print(json.dumps(build_params(site, profile, args.chunk, points),
                     indent=2, sort_keys=True, default=float))
    return 0


def _cmd_run(args) -> int:
    from edna_sampling.pipeline import run_chunk

    site = SiteConfig.load(args.config)
    profile = _resolve_profile(args.profile)
    run_chunk(site, profile, args.chunk,
              ignore_manifest=args.ignore_manifest, dry_run=args.dry_run)
    return 0


def _parse_chunks(spec: str, n_chunks: int) -> list[int]:
    """Parse "1-10,15,20-30" into a sorted list of chunk numbers."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part.lstrip("-"):
                lo, hi = part.split("-", 1)
                lo_i, hi_i = int(lo), int(hi)
                if lo_i > hi_i:
                    raise ValueError
                out.update(range(lo_i, hi_i + 1))
            else:
                out.add(int(part))
        except ValueError:
            raise ConfigError(
                f"--chunks: cannot parse {part!r}. Expected forms: 5, 1-10, 1-10,15,20-30"
            ) from None
    bad = sorted(n for n in out if not 1 <= n <= n_chunks)
    if bad:
        raise ConfigError(
            f"--chunks: {', '.join(map(str, bad[:5]))}"
            f"{'...' if len(bad) > 5 else ''} outside 1-{n_chunks}"
        )
    if not out:
        raise ConfigError("--chunks: selected nothing")
    return sorted(out)


def _cmd_figures(args) -> int:
    from edna_sampling.condense import condensed_path, open_condensed
    from edna_sampling.figures import site_results, write_figures

    site = SiteConfig.load(args.config)
    # with --condensed the file says which statistic it holds; only an explicit
    # --statistic is checked against it
    wanted = (site.statistic(args.statistic).name
              if args.statistic is not None or not args.condensed else None)
    if args.condensed:
        # The point of the condensed product is that it travels: rsync it to a
        # laptop that has no hindcast and no output_root and make figures there.
        # Demanding a machine profile to read a file whose path you just gave
        # would defeat that, so --condensed makes the profile optional.
        source = Path(args.condensed)
        if not source.is_file():
            raise ConfigError(f"no condensed product at {source}")
    else:
        profile = _resolve_profile(args.profile)
        source = condensed_path(site, profile, wanted)
        if not source.is_file():
            raise ConfigError(
                f"no condensed product at {source}\n"
                f"  Run first:  edna condense {args.config} --profile {profile.name}")

    a = site.analysis
    ds = open_condensed(source)
    try:
        held = str(ds.attrs.get("statistic", wanted))
        if wanted is not None and held != wanted:
            raise ConfigError(f"{source} holds statistic {held!r}, not {wanted!r}")
        print(f"{site.run_name}: reading {source.name}")
        results = site_results(
            ds, filtered_volume=site.filtered_volume,
            threshold_copies=a.detection.threshold_copies,
            n_stations=a.optimizer.n_stations, optimizer=a.optimizer.kind,
            random_seed=a.optimizer.random_seed, k_max=a.sweeps.n_stations_max,
            comparison=a.detection.comparison,
            optimizer_options=a.optimizer.options,
            time_index=args.time_index)
        out = (Path(args.out) if args.out
               else source.parent / "figures" / held)
        written = write_figures(ds, results, out)
    finally:
        ds.close()

    n_useful = results["useful_stations"]
    asked = len(results["stations_grid"])
    print(f"  {results['sources_covered']}/{results['n_sources']} sources "
          f"({results['coverage_fraction']:.1%}) from "
          f"{n_useful} station(s) at t={results['time_index']}")
    for (lon, lat), gain in zip(results["stations_lonlat"], results["station_gains"]):
        note = f"+{gain} sources" if gain else "adds nothing - coverage already saturated"
        print(f"    station  {lon:.5f}, {lat:.5f}   {note}")
    if n_useful < asked:
        print(f"  note: {asked - n_useful} of the {asked} requested stations add no "
              f"coverage; lower analysis.optimizer.n_stations")
    for p in written:
        print(f"  wrote {p}")
    return 0


def _cmd_condense(args) -> int:
    from edna_sampling.condense import condense_all

    site = SiteConfig.load(args.config)
    profile = _resolve_profile(args.profile)
    names = args.statistic or [s.name for s in site.stats]
    print(f"{site.run_name}: condensing {', '.join(names)}")
    tide = None if args.tide is None else args.tide == "on"
    for out in condense_all(site, profile, names, out_dir=args.out_dir,
                            subsample=args.subsample, policy=args.partial_cells,
                            tide_aware=tide):
        print(f"  wrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


def _cmd_status(args) -> int:
    from edna_sampling.backends import COMPLETE, MISSING, PARTIAL, run_status
    site = SiteConfig.load(args.config)
    profile = _resolve_profile(args.profile)
    from edna_sampling.params import root_output_dir

    # --chunks narrows everything below to one machine's range; without it the
    # whole run is counted, which on a machine with a range shows the other
    # machines' chunks as missing
    selected = _parse_chunks(args.chunks, site.n_chunks) if args.chunks else None
    status = run_status(site, profile, selected)
    every = selected if selected is not None else list(range(1, site.n_chunks + 1))

    unfinished = sorted(status[PARTIAL] + status[MISSING])

    if args.format == "chunks":
        # Machine-readable array spec, for feeding to a scheduler. Without
        # --resume it is the whole selection (what to submit); with it, only the
        # unfinished chunks (what to re-submit) - the same selection
        # `edna submit --resume` makes for a local run.
        wanted = unfinished if args.resume else every
        if wanted:
            print(_compact(wanted))
        return 0 if not unfinished else 1

    total = len(every)
    done = len(status[COMPLETE])
    scope = f"  [chunks {_compact(every)}]" if selected is not None else ""
    print(f"{site.run_name}  ->  {root_output_dir(site, profile)}{scope}")
    print(f"  complete {done}/{total}"
          f"   partial {len(status[PARTIAL])}   missing {len(status[MISSING])}")
    if status[PARTIAL]:
        print("  partial chunks started but did not finish (no complete statistics, "
              "or no edna_chunk.json); rerunning them is safe")
    from edna_sampling.backends import stop_path
    from edna_sampling.manifest import read_manifest
    recorded = read_manifest(site, profile)
    if recorded is not None:
        drift = "" if recorded.get("fingerprint") == site.fingerprint() else \
                "   <- CONFIG HAS CHANGED since this run started"
        print(f"  started {recorded.get('created')} "
              f"fingerprint {recorded.get('fingerprint')}{drift}")
        submits = recorded.get("submits") or []
        if submits:
            last = submits[-1]
            print(f"  last submit {last.get('time')} on {last.get('host')} "
                  f"[{last.get('chunks')}]  ({len(submits)} in total)")
    if stop_path(site, profile).exists():
        print(f"  {stop_path(site, profile)} exists: a running submit is draining")

    if args.resume:
        # The spec to hand a scheduler, alongside the human-readable summary.
        print(f"  resume: {_compact(unfinished) if unfinished else '(nothing outstanding)'}")
    if args.list:
        for state in (PARTIAL, MISSING):
            if status[state]:
                print(f"  {state}: {_compact(status[state])}")
    return 0 if done == total else 1


def _compact(nums: list[int]) -> str:
    """1,2,3,7 -> 1-3,7"""
    from edna_sampling.backends import compact
    return compact(nums)


def _cmd_submit(args) -> int:
    from edna_sampling.backends import select_chunks, stop_path, submit_local
    from edna_sampling.pipeline import release_points_path

    site = SiteConfig.load(args.config)
    profile = _resolve_profile(args.profile)
    site.validate_inputs(profile)

    cache = release_points_path(site)
    if not cache.exists():
        raise ConfigError(
            f"release points not generated yet: {cache}\n"
            f"  Run once before submitting:  edna points {args.config} --profile {profile.name}"
        )

    # --chunks picks the range, --resume the unfinished chunks within it
    selected = _parse_chunks(args.chunks, site.n_chunks) if args.chunks else None
    chunks = select_chunks(site, profile, selected, args.resume)
    if not chunks:
        scope = f"chunks {_compact(selected)}" if selected else f"all {site.n_chunks} chunks"
        print(f"{site.run_name}: {scope} already complete")
        return 0

    if not args.dry_run:
        from edna_sampling.manifest import check_manifest, write_manifest
        stop = stop_path(site, profile)
        if stop.exists():
            raise ConfigError(f"{stop} exists, left over from draining an earlier submit. "
                              f"Delete it to start chunks again.")
        if not args.ignore_manifest:
            check_manifest(site, profile, cache)
        manifest_file = write_manifest(site, profile, cache, chunks=chunks,
                                       n_parallel=args.n_parallel)
        print(f"  provenance: {manifest_file}")

    print(f"{site.run_name}: {len(chunks)} chunk(s) locally [{_compact(chunks)}]")
    result = submit_local(site, profile, chunks,
                          n_parallel=args.n_parallel, dry_run=args.dry_run,
                          verbose=args.verbose)
    rc = 0
    if result.failed:
        print(f"failed chunks: {_compact(result.failed)}", file=sys.stderr)
        rc = 1
    if result.not_started:
        print(f"not started (STOP): {_compact(result.not_started)}", file=sys.stderr)
        rc = 1
    return rc


def _environment_label(env: dict) -> str:
    f, o = env.get("edna_sampling") or {}, env.get("oceantracker") or {}
    short = lambda c: (c or "?")[:8]                      # noqa: E731
    return (f"framework {short(f.get('commit'))}{' (dirty)' if f.get('dirty') else ''}, "
            f"oceantracker {o.get('version')} @ {short(o.get('commit'))}"
            f"{' (dirty)' if o.get('dirty') else ''}, "
            f"packages {(env.get('packages_sha256') or '?')[:8]}")


def _cmd_verify(args) -> int:
    """Check the run's finished chunks, however they got there.

    For chunks run in several places and copied together by whatever means:
    each one is checked against its own record and against the config, and the
    software environments they ran with are listed, grouped. Whether different
    environments may be combined is left to the user; only `--same-environment`
    makes it an error.
    """
    from edna_sampling.backends import chunk_dir
    from edna_sampling.chunks import read_record, verify_chunk
    from edna_sampling.manifest import file_sha256
    from edna_sampling.pipeline import release_points_path

    site = SiteConfig.load(args.config)
    profile = _resolve_profile(args.profile)
    cache = release_points_path(site)
    points_sha = file_sha256(cache) if cache.is_file() else None
    selected = (_parse_chunks(args.chunks, site.n_chunks) if args.chunks
                else list(range(1, site.n_chunks + 1)))

    ok, unrecorded, absent = [], [], []
    problems: dict[int, list[str]] = {}
    groups: dict[str, tuple[dict, list[int], set]] = {}
    for n in selected:
        d = chunk_dir(site, profile, n)
        if not d.is_dir():
            absent.append(n)
            continue
        try:
            record = read_record(d)
        except ConfigError as exc:
            problems[n] = [str(exc)]
            continue
        if record is None:
            unrecorded.append(n)
            continue
        found = verify_chunk(site, d, release_points_sha256=points_sha)
        if found:
            problems[n] = found
        else:
            ok.append(n)
        env = record.get("environment") or {}
        key = json.dumps(env, sort_keys=True)
        groups.setdefault(key, (env, [], set()))
        groups[key][1].append(n)
        groups[key][2].add(record.get("host") or "?")

    print(f"{site.run_name}: {len(ok)}/{len(selected)} chunk(s) verified"
          + (f" [{_compact(ok)}]" if ok else ""))
    if points_sha is None:
        print(f"  note: {cache} not found; release points not checked")
    if unrecorded:
        print(f"  no record (unfinished, or run before records existed) "
              f"[{_compact(unrecorded)}]")
    if absent:
        print(f"  absent [{_compact(absent)}]")
    if groups:
        print(f"  software environment{'s' if len(groups) > 1 else ''}:")
        for env, chunks, hosts in groups.values():
            print(f"    [{_compact(chunks)}] on {', '.join(sorted(hosts))}: "
                  f"{_environment_label(env)}")
    for n, found in sorted(problems.items()):
        for problem in found:
            print(f"  chunk {n}: {problem}")
    if problems:
        return 1
    if args.same_environment and len(groups) > 1:
        print("  the chunks ran in different software environments (--same-environment)")
        return 1
    return 0


def _cmd_all(args) -> int:
    from edna_sampling.pipeline import run_all

    site = SiteConfig.load(args.config)
    profile = _resolve_profile(args.profile)
    chunks = _parse_chunks(args.chunks, site.n_chunks) if args.chunks else None
    run_all(site, profile,
            chunks=chunks, resume=args.resume, n_parallel=args.n_parallel,
            verbose=args.verbose, ignore_manifest=args.ignore_manifest,
            subsample=args.subsample, policy=args.partial_cells,
            condensed_dir=args.condensed_dir, figures_out=args.figures_out,
            time_index=args.time_index)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edna", description="eDNA sampling-strategy pipeline")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("config", help="path to a site config YAML")
        p.add_argument("--profile", default=None,
                       help="machine profile name or path")
        return p

    p_info = add_common(sub.add_parser("info", help="summarise an experiment"))
    p_info.set_defaults(func=_cmd_info)

    p_mesh = add_common(sub.add_parser(
        "mesh", help="derive the hindcast's mesh and cache it on this machine"))
    p_mesh.add_argument("--force", action="store_true",
                        help="re-derive even if a cached mesh exists")
    p_mesh.set_defaults(func=_cmd_mesh)

    p_points = add_common(sub.add_parser("points", help="generate or load release points"))
    p_points.add_argument("--force", action="store_true",
                          help="regenerate even if a cache exists")
    p_points.add_argument("--no-figure", action="store_true",
                          help="skip the diagnostic figure")
    p_points.set_defaults(func=_cmd_points)

    p_params = add_common(sub.add_parser("params", help="print one chunk's OceanTracker params"))
    p_params.add_argument("--chunk", type=int, required=True, help="1-based chunk number")
    p_params.set_defaults(func=_cmd_params)

    p_run = add_common(sub.add_parser("run", help="run one chunk"))
    p_run.add_argument("--chunk", type=int, required=True, help="1-based chunk number")
    p_run.add_argument("--dry-run", action="store_true",
                       help="build parameters and create the output directory, but do not run")
    p_run.add_argument("--ignore-manifest", action="store_true",
                       help="run even though the config changed since the run started")
    p_run.set_defaults(func=_cmd_run)

    p_condense = add_common(sub.add_parser(
        "condense", help="stitch a run's chunks into a portable netCDF per statistic"))
    p_condense.add_argument("--statistic", action="append", default=None,
                            help="condense only this statistic (repeatable; default: "
                                 "every statistic in the config)")
    p_condense.add_argument("--out-dir", type=Path, default=None,
                            help="write into this directory instead of beside the run "
                                 "output")
    p_condense.add_argument("--tide", choices=("on", "off"), default=None,
                            help="override analysis.tide_aware: divide by the volume at "
                                 "the hindcast's water level (on) or at still water (off)")
    p_condense.add_argument("--subsample", type=int, default=5,
                            help="sub-points per stats cell for the effective-volume "
                                 "calculation (default 5)")
    p_condense.add_argument("--partial-cells", choices=("weight", "drop"), default="weight",
                            help="part-land cells: down-weight by wet fraction (default) "
                                 "or drop entirely, as a conservative sensitivity check")
    p_condense.set_defaults(func=_cmd_condense)

    p_figures = add_common(sub.add_parser(
        "figures", help="figures and derived numbers from a condensed product"))
    p_figures.add_argument("--condensed", type=Path, default=None,
                           help="read this file instead of the run's own")
    p_figures.add_argument("--statistic", default=None,
                           help="analyse this statistic instead of analysis.statistic")
    p_figures.add_argument("--out", type=Path, default=None,
                           help="write here instead of <run output>/figures/<statistic>/")
    p_figures.add_argument("--time-index", type=int, default=None,
                           help="snapshot to choose stations on (default: the time "
                                "with the largest mean footprint)")
    p_figures.set_defaults(func=_cmd_figures)

    p_status = add_common(sub.add_parser("status", help="how many chunks are finished"))
    p_status.add_argument("--format", choices=("text", "chunks"), default="text",
                          help="chunks: print an array spec (e.g. 1-400) and nothing "
                               "else, for feeding to your own scheduler")
    p_status.add_argument("--resume", action="store_true",
                          help="restrict to unfinished chunks - the same selection "
                               "`edna submit --resume` makes")
    p_status.add_argument("--list", action="store_true",
                          help="list the chunk numbers still to do")
    p_status.add_argument("--chunks", default=None,
                          help="count only these chunks, e.g. this machine's range 201-320")
    p_status.set_defaults(func=_cmd_status)

    p_submit = add_common(sub.add_parser("submit", help="launch a run's chunks"))
    p_submit.add_argument("--chunks", default=None,
                          help="explicit selection, e.g. 1-10,15,20-30 (default: all)")
    p_submit.add_argument("--resume", action="store_true",
                          help="only chunks that are missing or incomplete (within "
                               "--chunks, if given)")
    p_submit.add_argument("--n-parallel", type=int, default=None,
                          help="local: override local.n_parallel_jobs")
    p_submit.add_argument("--dry-run", action="store_true",
                          help="print the commands; run nothing")
    p_submit.add_argument("--verbose", action="store_true",
                          help="stream each chunk's OceanTracker output to the "
                               "terminal. Off by default: it is written to "
                               "<output>/logs/chunk_NNN.log instead, since "
                               "n_parallel runs interleave into noise")
    p_submit.add_argument("--ignore-manifest", action="store_true",
                          help="submit even though the config changed since the run started")
    p_submit.set_defaults(func=_cmd_submit)

    p_verify = add_common(sub.add_parser(
        "verify", help="check finished chunks against their records and the config, "
                       "and list the software they ran with"))
    p_verify.add_argument("--chunks", default=None,
                          help="check only these chunks, e.g. 1-200")
    p_verify.add_argument("--same-environment", action="store_true",
                          help="fail if the chunks ran with different software")
    p_verify.set_defaults(func=_cmd_verify)

    p_all = add_common(sub.add_parser(
        "all", help="submit + condense + figures, in one go"))
    p_all.add_argument("--chunks", default=None,
                       help="explicit selection, e.g. 1-10,15,20-30 (default: all)")
    p_all.add_argument("--resume", action="store_true",
                       help="model only the chunks that are missing or incomplete "
                            "(within --chunks, if given)")
    p_all.add_argument("--n-parallel", type=int, default=None,
                       help="override local.n_parallel_jobs")
    p_all.add_argument("--verbose", action="store_true",
                       help="stream each chunk's OceanTracker output to the terminal")
    p_all.add_argument("--ignore-manifest", action="store_true",
                       help="run even though the config changed since the run started")
    p_all.add_argument("--subsample", type=int, default=5,
                       help="sub-points per stats cell for the effective-volume "
                            "calculation (default 5)")
    p_all.add_argument("--partial-cells", choices=("weight", "drop"), default="weight",
                       help="part-land cells: down-weight by wet fraction (default) "
                            "or drop entirely")
    p_all.add_argument("--condensed-dir", type=Path, default=None,
                       help="write the condensed products into this directory "
                            "instead of beside the run output")
    p_all.add_argument("--figures-out", type=Path, default=None,
                       help="write figures here instead of "
                            "<run output>/figures/<statistic>/")
    p_all.add_argument("--time-index", type=int, default=None,
                       help="snapshot to choose stations on (default: the time "
                            "with the largest mean footprint)")
    p_all.set_defaults(func=_cmd_all)
    return parser


def main(argv=None) -> int:
    # Line-buffered even into a pipe, so `edna submit ... | tee submit.log`
    # shows each line as it happens and keeps them if the submit is killed.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass                           # replaced by a test harness
    args = build_parser().parse_args(argv)
    from edna_sampling.chunks import ChunkFailed
    try:
        return args.func(args)
    except ChunkFailed as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        # `edna status | head`: the reader left; say nothing more, and keep
        # Python from complaining about the unflushable stdout at exit
        import os
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
