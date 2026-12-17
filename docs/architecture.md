# Pipeline overview

How an experiment goes from a config file to a paper figure.

## The stages

| # | Stage | Command | Lives in | Produces |
|---|-------|---------|----------|----------|
| 1 | **Define** | — | `experiments/<site>/config.yml` + `profiles/<machine>.yaml` | an experiment, and where it runs |
| 2 | **Mesh** | `edna mesh` | `mesh.py` | the hindcast's grid, cached once per machine |
| 3 | **Release points** | `edna points` | `pipeline.py`, `release_points.py` | cached Lloyd-relaxed point set (CSV) + diagnostic figure |
| 4 | **Model** | `edna submit` / `edna run` | `backends.py`, `params.py` | one OceanTracker chunk per release group |
| 5 | **Condense** | `edna condense` | `condense.py`, `water_level.py` | one portable netCDF per statistic |
| 6 | **Analysis** | `edna figures` | `detection.py` and `analysis.py` (science), `figures.py` | detectability map, footprint and coverage plots, `summary.json` |

All modules are under `src/edna_sampling/`.

## The split that shapes everything: stages 1-4 versus 5-6

Stages 1-4 need OceanTracker and the hindcast, and run where the data is.
Stages 5-6 need numpy, scipy, xarray and matplotlib, and run on a laptop.
`edna condense` is the hinge: it turns 6-150 GB of chunk directories into one
file of 130-160 MB per statistic that opens with plain `xarray`.

OceanTracker is a core dependency, so both halves install together — the
boundary is about where the work runs, not about what is installed. It still
matters for cost: importing oceantracker takes seconds and prints a banner, and
the analysis path has no use for it.

- **Imports.** No analysis module imports oceantracker at import time.
  `tests/test_imports.py` checks each one from a clean subprocess.
- **detection.py in particular** imports numpy, scipy and `matplotlib.tri` and
  *nothing else* — no xarray, no numba, no pyplot — so it loads in about half a
  second.

```
params.py, backends.py, mesh.py   need the modelling stack, run where the hindcast is
condense.py                        the hinge: reads chunks, writes one file
detection.py, analysis.py, figures.py   numpy and friends, run on a laptop
```

## Flow

```mermaid
flowchart TD
    subgraph def["1 · Define"]
        SITE["experiments/&lt;site&gt;/config.yml<br/><i>what the experiment is</i><br/>no absolute paths, enforced"]
        PROF["profiles/&lt;machine&gt;.yaml<br/><i>where things live here</i><br/>hindcasts, output root, parallelism"]
    end

    subgraph msh["2 · Mesh"]
        MESHCMD["edna mesh<br/><i>one-step oceantracker run<br/>over the hindcast</i>"]
        MESHC[("&lt;scratch&gt;/meshes/&lt;hindcast&gt;.nc<br/><i>~3 MB, derived once per machine</i>")]
    end

    subgraph pts["3 · Release points"]
        PTS["edna points<br/>Lloyd relaxation over<br/>depth band ∩ model area ∩ always-flooded"]
        CACHE[("&lt;run_name&gt;_lloyd_points.csv<br/><i>generated once, every chunk reads it</i>")]
        FIG[("&lt;run_name&gt;_release_points.png<br/><i>eyeball before running</i>")]
    end

    subgraph mod["4 · Model"]
        SUB["edna submit<br/><i>local pool; a cluster wraps<br/>edna run --chunk N itself</i>"]
        RUN["edna run --chunk N<br/>build_params → oceantracker.main.run"]
        OUT[("&lt;output_root&gt;/&lt;run_name&gt;/<br/>&lt;run_name&gt;_chunk_001/, _002/, …")]
        ST["edna status<br/><i>complete / partial / missing</i>"]
    end

    subgraph ana["5-6 · Condense and analyse"]
        CON["edna condense<br/><i>the desktop/HPC hinge</i>"]
        NC[("&lt;run_name&gt;_&lt;statistic&gt;_condensed.nc<br/><i>130-160 MB each, plain xarray</i>")]
        FIGS["edna figures"]
        RES[("detectability map, footprint,<br/>coverage curve, summary.json")]
    end

    POLY[("&lt;site&gt;/target_area.csv")]
    HC[("hindcast<br/><i>any format oceantracker reads</i>")]

    PROF --> MESHCMD
    HC --> MESHCMD
    MESHCMD --> MESHC
    SITE --> PTS
    MESHC --> PTS
    POLY --> PTS
    HC -->|flooded fraction| PTS
    HC -->|water level| CON
    PTS --> CACHE
    PTS --> FIG
    SITE --> SUB
    PROF --> SUB
    SUB -->|chunk number| RUN
    CACHE -->|slice for this chunk| RUN
    HC -->|reader input| RUN
    RUN --> OUT
    OUT --> ST
    OUT --> CON
    CON --> NC
    NC --> FIGS
    FIGS --> RES
```

## Stage detail

### 1 · Two files, one experiment

A **site config** says what the experiment is; a **machine profile** says where
it runs. A site config may not contain an absolute path — `config.py` raises
rather than warns — so the same experiment definition is portable, and swapping
`--profile` is the whole of moving between a desktop and a cluster.

`version` keys both the output directory and the release-point cache, so bumping
it forks both instead of silently reusing an earlier version's sources.

Every 3D statistic must state `vertical_range_measured_relative_to`. OceanTracker
changed that default from `surface` to `geoid` after v0.5.3.6, so a config that
omits it measures a different volume depending on which version is installed. The
schema refuses to let a config depend on the upstream default.

### 2 · The mesh

Three arrays — node positions, triangles, water depth — are all any stage wants
from the hindcast's grid. They are **derived, not supplied**: `derive_mesh` runs
OceanTracker over the hindcast with no release groups, which writes `grid000.nc`
during setup and then stops, and keeps the grid. About ten seconds; the result
is trimmed to the four variables anything reads and cached at
`<scratch or output_root>/meshes/<hindcast>.nc`, ~3 MB against grid000.nc's 27.

Going through the public `main.run` API rather than `make_a_reader_from_params`
costs those ten seconds and buys independence from OceanTracker's internals —
the reader setup is wired into its global `shared_info` singleton and is not
usable standalone.

This is where format-independence actually comes from. Nothing in this package
parses a hindcast: the reader detects SCHISM / ROMS / FVCOM / DELFT3D-FM from
the files themselves. Two format-specific things remain, both of them optional
or cosmetic, and both announce themselves rather than failing obscurely:
`min_flooded_fraction` reads wet/dry state directly (SCHISM's `wetdry_node`
flag, or SHYFEM's water level and total depth), and hindcast files are ordered
by a trailing number in their filename.

`load_mesh` also accepts a mesh you already have — its own format, an
OceanTracker `grid000.nc`, or a raw SCHISM file — which is what a profile's
`mesh:` override points at.

Evidence the derivation is neutral: regenerating each example's 400 release
points from a derived mesh reproduced the previously committed caches **byte for
byte** - cape_rodney in 5 s, auckland in 43 s (it also scans the hindcast for
wet/dry state). That is also why those caches are no longer committed.

### 3 · Release points

`edna points` builds the admissible region as

```
depth-band polygon (from the mesh's water_depth)
  ∩ model-area polygon (<site>/target_area.csv)
  ∩ always-flooded polygon (SCHISM wetdry_node or SHYFEM water level, min_flooded_fraction)
```

then spreads `n` points over it by Lloyd relaxation (clipped Voronoi → centroid,
until cell-area CV falls below target or stops improving). On a lon/lat mesh this
runs in local metres (`release_points.spread_points`), so the spacing is even in
metres rather than in degrees.

This is a **separate up-front stage**, not something each job does. Every chunk
must see the same sources; letting 400 jobs race to write one cache file is how
they end up disagreeing.

### 4 · Model

`edna run --chunk N` builds the OceanTracker parameters and runs one chunk.
`build_params` is pure — no directories, no chunk claiming, no file reads — so
the whole translation is testable without a hindcast or a cluster.

Chunk *n* always covers release points `[(n-1)k, nk)`. That mapping is a property
of the config, not of the order jobs happened to start.

`edna submit` launches them as a bounded pool of child processes. There is no
scheduler backend: a chunk is one independent process with no shared state, so a
cluster user wraps `edna run --chunk N` in their own job array rather than having
this package model a scheduler it cannot test. `edna status` reports complete /
partial / missing; `--resume` submits only what is outstanding locally (within
`--chunks`, if given), and `--format chunks` prints the same set as an array spec
for a cluster to consume.
A chunk counts as complete only if it has `caseInfo.json`, a statistics file
per configured statistic, and `edna_chunk.json` — the record `edna run` writes as
its last act, holding host, times, peak memory, fingerprint, release-point hash
and software environment (`chunks.py`). Runs whose manifest predates the record
keep the first two conditions only. `edna run` raises when OceanTracker reports
failure (it returns None rather than raising), and holds `<run>/locks/chunk_NNN.lock`
while it runs so a chunk never runs twice at once. Creating `<run>/STOP` drains a
local submit: running chunks finish, no new ones start.

How a run's chunks are spread over machines or jobs, and how their output is
brought together, is left to the user: `--chunks` picks a range, and the record
marks what is finished, so a copy or a sync can select by it. `edna verify` then
checks the chunks wherever they came from: each against its own record (every
file there, at its recorded size) and against the config (fingerprint, release
points). It lists the software environments the chunks ran with rather than
judging them; `--same-environment` makes a difference an error. The same check is
`chunks.verify_chunk` for a script that gathers chunks itself.

### 5 · Condense

`condense` reduces each statistic of a run to the one sizeable quantity the
analysis reads — `conc_vert_avg(time, release_group, y, x)` — and carries the
grid, effective volumes, cell depths, each group's source index and provenance
alongside. Each statistic gets its own product, on its own grid, so a run with a
full-column and a near-seabed statistic gives two. The field is ~99% zeros, so
it compresses to ~50 MB against 2.5 GB dense.

It is written one release group at a time into netCDF chunks of one
(time, group) slab, which keeps memory at a few grids however many sources the
run has, lets a model chunk hold several sources, and suits the analysis, which
reads one time step across all sources. The file is written as `.partial` and
renamed once complete.

A `gridded_2d` statistic already counts particles in its vertical window; a
`gridded_3d` one is summed over the window's layers first. Both are then divided
by the volume of water in that window (`VerticalWindow`: the whole column, a
band below the surface or above the bed, or a fixed z range), so a 3D and a 2D
run of the same experiment produce directly comparable products.

The volume is sampled at sub-points of each cell on the model's own triangles,
and by default follows the tide: `water_level.py` reads the surface elevation at
the output times from the hindcast (SCHISM `elev`, SHYFEM `water_level`; times
decoded the way OceanTracker decodes them, ignoring any time-zone suffix), so the
whole column is H + η thick and a layer is cut off where the water ends. That is
the second place this package reads a hindcast directly; `analysis.tide_aware:
false` turns it off.

### 6 · Analysis and figures

`figures.site_results` reads the condensed product and computes everything the
figures need at once: the detectability map, per-source footprints, the chosen
stations and what each adds, and the coverage curve. `summary.json` is the point
of the exercise as much as the plots are — it is what you diff to compare runs,
which is how a 3D run and its 2D twin were shown to agree on the derived numbers
and not merely on the fields.