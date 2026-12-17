"""Release-point generation: where the eDNA sources are placed in a site.

`generate_release_locations_using_lloyd_relax` builds the admissible region as

    depth-band polygon  n  model-area polygon  [n  always-flooded polygon]

and then spreads `n_points` over it by Lloyd relaxation, so sources are evenly
spaced rather than clustered. "Evenly" means uniform per unit seabed area: the
relaxation weights Voronoi cells by area, never by depth or water volume. The
depth distribution of the result is therefore the region's own hypsometry.

On a lon/lat mesh the scatter and the relaxation run in local metres (see
`spread_points`), so "evenly spaced" means evenly spaced in metres. Relaxing in
degrees would keep the density uniform but compress the spacing east-west by
cos(latitude), about 0.81 at 36 deg S.

The mesh arrives as a `Mesh` (see `edna_sampling.mesh`), not as a path: the
caller has already decided where it comes from, and this module should not care
whether it was derived from the hindcast or named by a profile.
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, Point
from shapely.ops import transform, unary_union

# WGS84, for the local metric projection of lon/lat regions
WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def _depth_band_polygon(triang, node_depth, depth_range, bbox_poly):
    # Smooth depth band via tricontourf — the filled region between the
    # d_min and d_max isobaths, intersected with the user's bbox.
    # tricontourf returns outer rings (CCW, signed area > 0) and holes
    # (CW, signed area < 0) mixed together; treat them separately so islands
    # inside the band remain as holes rather than being filled in.
    d_min, d_max = depth_range
    fig, ax = plt.subplots()
    try:
        cs = ax.tricontourf(triang, node_depth, levels=[d_min, d_max])
        outer_polys, hole_polys = [], []
        for path in cs.get_paths():
            for ring in path.to_polygons():
                if len(ring) < 4:
                    continue
                area = 0.5 * np.sum(
                    ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]
                )
                p = Polygon(ring)
                if not p.is_valid or p.is_empty:
                    continue
                (outer_polys if area > 0 else hole_polys).append(p)
    finally:
        plt.close(fig)
    band = unary_union(outer_polys)
    if hole_polys:
        band = band.difference(unary_union(hole_polys))
    return band.intersection(bbox_poly)


# --------------------------------------------------------------------------
# always-flooded mask
# --------------------------------------------------------------------------
#
# The one step in this package that reads a hindcast directly rather than
# through OceanTracker: wet/dry state has no format-neutral equivalent that
# OceanTracker exposes. Each supported format gets a reader that yields a
# per-time-step node wet flag; turning that into a region is shared, so every
# format applies the same rule.

#: variables the SCHISM reader needs; only SCHISM output has them
_SCHISM_VARS = ('SCHISM_hgrid_node_x', 'SCHISM_hgrid_node_y',
                'SCHISM_hgrid_face_nodes', 'wetdry_node')

#: variables the SHYFEM reader needs (water level and total depth at nodes)
_SHYFEM_VARS = ('water_level', 'total_depth')

#: OceanTracker's default `minimum_total_water_depth`, in m
_OT_MINIMUM_TOTAL_WATER_DEPTH = 0.25

#: what OceanTracker's SHYFEM reader substitutes for a NaN (dry) water level:
#: the bed plus this much, in m
_SHYFEM_DRY_WATER_LEVEL_ABOVE_BED = 0.05


def detect_flooded_fraction_reader(paths, reader_type=None):
    """Which wet/dry reader the flooded-fraction mask should use.

    `reader_type` (from the profile's hindcast entry) wins when given.
    Otherwise the first file decides: SHYFEM if it has `water_level` and
    `total_depth`, else SCHISM, whose reader then names any variable it misses.
    """
    if reader_type is not None:
        return reader_type
    with xr.open_dataset(paths[0]) as ds:
        if all(v in ds for v in _SHYFEM_VARS):
            return 'shyfem'
    return 'schism'


def _require_vars(ds, path, names, fmt):
    """Fail with the reason, not with a KeyError three frames down.

    A hindcast in another format reaches here only if the config set
    `min_flooded_fraction`, so name that key in the message.
    """
    missing = [v for v in names if v not in ds]
    if missing:
        raise ValueError(
            f"release_points.min_flooded_fraction needs {fmt} wet/dry output, and "
            f"{path} has no {', '.join(missing)}.\n"
            f"  This is the one filter that is not hindcast-format agnostic: it "
            f"reads wet/dry state from SCHISM or SHYFEM output directly.\n"
            f"  Remove `min_flooded_fraction` from the config to use the depth band "
            f"and model-area polygon alone."
        )


def _schism_node_wet(paths):
    """SCHISM's own per-node flag, `wetdry_node` (0 = wet, 1 = dry).

    Returns (node_x, node_y, triangles, iterator of (time, node) bool arrays).
    The mesh comes from the SCHISM file itself, so node order cannot disagree
    with the flag.
    """
    with xr.open_dataset(paths[0]) as ds0:
        _require_vars(ds0, paths[0], _SCHISM_VARS, 'SCHISM')
        node_x = ds0['SCHISM_hgrid_node_x'].values
        node_y = ds0['SCHISM_hgrid_node_y'].values
        triangles = ds0['SCHISM_hgrid_face_nodes'].values[:, :3].astype(int) - 1

    def per_file():
        for p in paths:
            with xr.open_dataset(p) as ds:
                _require_vars(ds, p, _SCHISM_VARS, 'SCHISM')
                yield ds['wetdry_node'].values == 0
    return node_x, node_y, triangles, per_file()


def _shyfem_node_wet(mesh, paths, minimum_total_water_depth):
    """Wet/dry from SHYFEM's water level and total depth, as OceanTracker does it.

    SHYFEM output has no wet/dry flag. OceanTracker's SHYFEM reader replaces a
    NaN water level by the bed + 0.05 m, and calls a node dry when the total
    water depth `water_level + total_depth` is below `minimum_total_water_depth`
    (`SHYFEMreader.read_dry_cell_data`). This repeats that.

    The triangles come from `mesh`, which OceanTracker derived from these
    files, so its node numbering is the files' own (with a `.grd`, OceanTracker
    maps the grd triangles onto the file nodes, not the other way round). That
    is checked against the files' node coordinates rather than assumed, because
    a profile `mesh:` override can point anywhere.
    """
    with xr.open_dataset(paths[0]) as ds0:
        _require_vars(ds0, paths[0], _SHYFEM_VARS, 'SHYFEM')
        n_nodes = ds0['total_depth'].shape[-1]
        if n_nodes != mesh.n_nodes:
            raise ValueError(
                f"{paths[0]} has {n_nodes} nodes but the mesh has {mesh.n_nodes}. The "
                f"flooded-fraction mask needs the mesh OceanTracker derived from these "
                f"files; check the profile's `mesh:` override.")
        if 'longitude' in ds0 and 'latitude' in ds0:
            dx = np.abs(ds0['longitude'].values - mesh.node_x).max()
            dy = np.abs(ds0['latitude'].values - mesh.node_y).max()
            if max(dx, dy) > 1e-4:
                raise ValueError(
                    f"the mesh's nodes are not in the order of {paths[0]} (largest "
                    f"offset {max(dx, dy):.3g} deg). The flooded-fraction mask needs "
                    f"the mesh OceanTracker derived from these files; check the "
                    f"profile's `mesh:` override.")

    def per_file():
        for p in paths:
            with xr.open_dataset(p) as ds:
                _require_vars(ds, p, _SHYFEM_VARS, 'SHYFEM')
                water_level = np.asarray(ds['water_level'].values, dtype=float)
                depth = np.asarray(ds['total_depth'].values, dtype=float)
            if water_level.ndim == 1:                # a single time step
                water_level = water_level[np.newaxis, :]
            if depth.ndim == 2:                      # (time, node): OceanTracker
                depth = depth[0]                     # uses the first record
            bed = -depth[np.newaxis, :]
            water_level = np.where(np.isnan(water_level),
                                   bed + _SHYFEM_DRY_WATER_LEVEL_ABOVE_BED, water_level)
            yield water_level + depth[np.newaxis, :] >= minimum_total_water_depth
    return mesh.node_x, mesh.node_y, mesh.triangles, per_file()


def _flooded_region(node_x, node_y, triangles, node_wet_per_file,
                    min_flooded_fraction, bbox_poly):
    """Union of the triangles that are wet for at least `min_flooded_fraction`
    of the record, clipped to `bbox_poly`.

    A triangle is wet at a time step only if all three of its nodes are, which
    is OceanTracker's dry-cell rule (`set_dry_cell_flag_from_tide`: a cell is
    dry if any node is dry) and SCHISM's element rule. Its flooded fraction is
    the share of time steps it is wet. At `min_flooded_fraction = 1` this is the
    same as requiring every node to be always wet.

    Unlike `_depth_band_polygon`, this does NOT use tricontourf: a large
    fraction of the domain typically sits at exactly 1.0 (a flat plateau right
    at the threshold we filter on), and tricontourf's marching-triangles
    level-crossing algorithm silently drops flat regions pinned at the boundary
    level -- it only fills the thin transitional fringe, undercounting the true
    always-flooded area by ~100x. Building the region from whole triangles is
    exact for this kind of near-binary field and has no such degeneracy.
    """
    triangles = np.asarray(triangles).astype(np.int64)
    wet_steps = np.zeros(len(triangles), dtype=np.int64)
    n_time = 0
    for node_wet in node_wet_per_file:
        node_wet = np.asarray(node_wet, dtype=bool)
        # one time step at a time keeps memory at (n_triangles, 3)
        for wet_now in node_wet:
            wet_steps += wet_now[triangles].all(axis=1)
        n_time += node_wet.shape[0]
    if n_time == 0:
        raise ValueError("the hindcast files hold no time steps to compute "
                         "min_flooded_fraction from")

    keep = wet_steps / n_time >= min_flooded_fraction
    region = unary_union([
        Polygon(np.column_stack([node_x[t], node_y[t]])) for t in triangles[keep]
    ])
    return region.intersection(bbox_poly)


def _flooded_fraction_polygon(hindcast_type, hindcast_output_paths, min_flooded_fraction,
                              bbox_poly, mesh=None, minimum_total_water_depth=None):
    """The always-flooded region for `hindcast_type` (`schism` or `shyfem`)."""
    if hindcast_type == 'schism':
        source = _schism_node_wet(hindcast_output_paths)
    elif hindcast_type == 'shyfem':
        if minimum_total_water_depth is None:
            minimum_total_water_depth = _OT_MINIMUM_TOTAL_WATER_DEPTH
        source = _shyfem_node_wet(mesh, hindcast_output_paths, minimum_total_water_depth)
    else:
        raise ValueError(f"unknown flooded-fraction reader type {hindcast_type!r}; "
                         f"expected 'schism' or 'shyfem'")
    return _flooded_region(*source, min_flooded_fraction, bbox_poly)


def _random_points_in_polygon(region, n_points, rng):
    minx, miny, maxx, maxy = region.bounds
    accepted = []
    while len(accepted) < n_points:
        need = n_points - len(accepted)
        batch = max(4 * need, 128)
        xs = rng.uniform(minx, maxx, batch)
        ys = rng.uniform(miny, maxy, batch)
        for x, y in zip(xs, ys):
            if region.contains(Point(x, y)):
                accepted.append((x, y))
                if len(accepted) == n_points:
                    break
    return np.asarray(accepted)


def _far_field_frame(region, factor=10.0):
    """Four sentinel generators far outside `region`.

    Their only job is to bound the Voronoi diagram so every real point gets a
    finite cell. They must sit well outside the region: a sentinel *inside* or
    *on* the boundary is a Voronoi generator like any other and claims the
    territory around itself, which is exactly the bias this avoids (see
    `_clipped_voronoi_cells`).
    """
    minx, miny, maxx, maxy = region.bounds
    w = (maxx - minx) * factor or 1.0
    h = (maxy - miny) * factor or 1.0
    return np.array([
        [minx - w, miny - h], [maxx + w, miny - h],
        [maxx + w, maxy + h], [minx - w, maxy + h],
    ])


def _clipped_voronoi_cells(points, region, frame_pts):
    """Voronoi cells of `points`, clipped to `region`.

    `frame_pts` are far-field sentinels (see `_far_field_frame`) that make every
    real cell finite without competing for area, so each clipped cell is the
    true region cell of its point and Lloyd relaxation converges to a genuine
    centroidal Voronoi tessellation - i.e. uniform point density per unit area.

    This used to seed the Voronoi input with the region's own boundary vertices
    instead. That also bounds the cells, but a boundary vertex is a generator
    too: a point at distance h from a densely sampled boundary then owns only
    the locations closer to it than to that boundary - a parabolic sliver
    opening inward, whose centroid lies inward of the point. Every iteration
    therefore walked points away from the boundary. The effect scaled with how
    finely the boundary was sampled, and the coastline (a union of mesh
    triangles) is far more convoluted than the offshore isobath, so sources
    drained out of shallow water: in the Cape Rodney example the 0-10 m band
    held 20% of the eligible area but ended up with 5% of the sources.
    """
    all_points = np.vstack([points, frame_pts])
    vor = Voronoi(all_points)
    cells = []
    for i in range(len(points)):
        region_index = vor.point_region[i]
        vertex_indices = vor.regions[region_index]
        if len(vertex_indices) == 0 or -1 in vertex_indices:
            cells.append(None)
            continue
        cell_poly = Polygon(vor.vertices[vertex_indices])
        if not cell_poly.is_valid:
            cell_poly = cell_poly.buffer(0)
        clipped = cell_poly.intersection(region)
        cells.append(clipped if not clipped.is_empty and clipped.area > 0 else None)
    return cells


def _lloyd_relax(points, region, cv_target=0.05, max_iter=100, plateau_tol=0.01,
                 plateau_patience=15):
    """Spread `points` evenly over `region` by Lloyd relaxation.

    Stops on whichever comes first:

      * the cell-area CV drops below `cv_target`, or
      * the CV plateaus - the best CV so far has not improved by more than
        `plateau_tol` (relative) over the last `plateau_patience` iterations, or
      * `max_iter` is reached.

    The plateau test matters because `cv_target` is not reachable for a real
    site. Equal-area cells need a region a tessellation can actually partition
    evenly; a coastal depth band is ragged, pierced by islands and often split
    into pieces, so the CV bottoms out well above 0.05 (~0.14 at Cape Rodney)
    no matter how long it runs. Without this test the loop silently spent every
    one of `max_iter` iterations and the `cv_target` check never once fired.

    The test tracks the best CV rather than the last one: past the first dozen
    iterations the CV wobbles by a few tenths of a percent from step to step, so
    a run of small *consecutive* gains is noise, not convergence. What the
    release points actually need is settled long before either bound - density
    per unit area is uniform to within sampling noise after ~10 iterations, and
    the long tail only polishes cell areas.

    Returns (points, info); `info['converged']` says whether `cv_target` was
    actually met, and `info['stop']` why the loop ended.
    """
    frame_pts = _far_field_frame(region)
    cv_history = []
    n_iter = 0
    best_cv = np.inf
    best_iter = 0
    stop = 'max_iter'
    for n_iter in range(1, max_iter + 1):
        cells = _clipped_voronoi_cells(points, region, frame_pts)
        new_points = points.copy()
        areas = []
        for i, cell in enumerate(cells):
            if cell is None:
                continue
            c = cell.centroid
            # With holes (islands) or split cells, the mass-weighted centroid
            # can land in a hole or between pieces; fall back to a point
            # guaranteed to be inside the geometry.
            if not cell.covers(c):
                c = cell.representative_point()
            new_points[i] = [c.x, c.y]
            areas.append(cell.area)
        points = new_points
        areas = np.asarray(areas)
        cv = areas.std() / areas.mean() if areas.size and areas.mean() > 0 else np.inf
        cv_history.append(cv)
        if cv < cv_target:
            stop = 'cv_target'
            break
        if np.isfinite(cv) and cv < best_cv * (1.0 - plateau_tol):
            best_cv, best_iter = cv, n_iter
        elif n_iter - best_iter >= plateau_patience:
            stop = 'plateau'
            break
    return points, {'n_iter': n_iter, 'cv_history': cv_history,
                    'final_cv': cv_history[-1], 'stop': stop,
                    'converged': stop == 'cv_target'}


def local_metres(lon0, lat0):
    """(forward, inverse) maps of a local equirectangular projection about
    (lon0, lat0), scaled by the WGS84 meridional and prime-vertical radii of
    curvature there. Both take and return (x, y) arrays.

    Accurate to well under 0.1 % over a few tens of km, which is all a site
    spans. Being linear, it maps straight edges to straight edges, so a point
    inside the projected region maps back inside the original one.
    """
    phi = np.radians(lat0)
    s2 = np.sin(phi) ** 2
    m = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * s2) ** 1.5
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * s2)
    kx = np.radians(1.0) * n * np.cos(phi)
    ky = np.radians(1.0) * m

    def fwd(x, y):
        return (np.asarray(x, float) - lon0) * kx, (np.asarray(y, float) - lat0) * ky

    def inv(x, y):
        return np.asarray(x, float) / kx + lon0, np.asarray(y, float) / ky + lat0

    return fwd, inv


def spread_points(region, n_points, *, seed=None, geographic=None, cv_target=0.05,
                  max_iter=100):
    """`n_points` spread evenly over `region`: a seeded uniform random scatter,
    then Lloyd relaxation (`_lloyd_relax`). Returns (points, info), points in
    the region's own coordinates.

    For a lon/lat region (`geographic`; None detects it from the bounds) both
    steps run in `local_metres` about the region's centroid and the points are
    mapped back, so the Voronoi cells are the regions nearest each point in
    metres. A metre region is used as it is.

    Deterministic: the same region, `n_points` and `seed` give the same points
    byte for byte, which is what lets a consumer rebuild the region and check
    it against committed points.
    """
    from edna_sampling.config import _looks_geographic

    if geographic is None:
        geographic = _looks_geographic(*region.bounds)
    rng = np.random.default_rng(seed)
    if not geographic:
        points = _random_points_in_polygon(region, n_points, rng)
        return _lloyd_relax(points, region, cv_target=cv_target, max_iter=max_iter)

    c = region.centroid
    fwd, inv = local_metres(c.x, c.y)
    region_m = transform(lambda x, y, z=None: fwd(x, y), region)
    points = _random_points_in_polygon(region_m, n_points, rng)
    points, info = _lloyd_relax(points, region_m, cv_target=cv_target, max_iter=max_iter)
    lon, lat = inv(points[:, 0], points[:, 1])
    return np.column_stack([lon, lat]), info


def generate_release_locations_using_lloyd_relax(
    mesh,
    path_to_polygon,
    depth_range=(0.0, 50.0),
    n_points=100,
    cv_target=0.05,
    max_iter=100,
    seed=None,
    hindcast_output_paths=None,
    hindcast_type=None,
    min_flooded_fraction=None,
    minimum_total_water_depth=None,
    echo=None,
):
    """
    hindcast_output_paths (list[str] or None): paths to the hindcast files to
        compute the flooded fraction from. Required if `min_flooded_fraction`
        is set.
    hindcast_type (str or None): `'schism'` or `'shyfem'`, which wet/dry reader
        the flooded-fraction mask uses. None detects it from the first file
        (see `detect_flooded_fraction_reader`). Ignored unless
        `min_flooded_fraction` is set.
    min_flooded_fraction (float or None): minimum fraction of the hindcast
        record (0-1) a mesh triangle must be wet to be eligible for a release
        point, in addition to `depth_range`. A triangle is wet at a time step
        when all three of its nodes are: SCHISM's `wetdry_node == 0`, or for
        SHYFEM a total water depth of at least `minimum_total_water_depth`.
        E.g. 1.0 restricts releases to locations that are never dry across the
        given files — keeps release points off intertidal flats that would
        otherwise sit right at the edge of `depth_range` but spend part of
        the time out of the water. None (default) disables this filter,
        matching the original behaviour.
    minimum_total_water_depth (float or None): SHYFEM only, the total water
        depth (m) below which a node is dry. None uses OceanTracker's default,
        0.25 m; set it to whatever the model run uses.
    echo (callable or None): where to report how the relaxation settled. None
        (default) is silent.

    Points come out spread uniformly per unit *seabed area* over the admissible
    region: the relaxation weights cells by area alone, with no depth or volume
    term. On a lon/lat mesh the spreading is done in local metres
    (`spread_points`); the points are returned in the mesh's coordinates. A design that samples by water volume, or that stratifies by depth,
    would need a weighted centroid here.
    """
    triang = mesh.triangulation()

    bbox = np.loadtxt(path_to_polygon, delimiter=',')
    bbox_poly = Polygon(bbox)

    node_minx, node_miny, node_maxx, node_maxy = mesh.bounds()
    bx0, by0, bx1, by1 = bbox_poly.bounds
    if bx1 < node_minx or bx0 > node_maxx or by1 < node_miny or by0 > node_maxy:
        raise ValueError(
            f"Bounding box {bbox_poly.bounds} does not overlap grid extent "
            f"({node_minx}, {node_miny}, {node_maxx}, {node_maxy}). "
            "Check that both are in the same coordinate reference system."
        )

    region = _depth_band_polygon(triang, mesh.water_depth, depth_range, bbox_poly)
    if region.is_empty:
        raise ValueError(
            f"No area satisfies depth_range={depth_range} inside bounding box."
        )

    if min_flooded_fraction is not None:
        if not hindcast_output_paths:
            raise ValueError(
                "hindcast_output_paths is required when min_flooded_fraction is set."
            )

        if hindcast_type is None:
            hindcast_type = detect_flooded_fraction_reader(hindcast_output_paths)
        flooded_region = _flooded_fraction_polygon(
            hindcast_type, hindcast_output_paths, min_flooded_fraction, bbox_poly,
            mesh=mesh, minimum_total_water_depth=minimum_total_water_depth)
        region = region.intersection(flooded_region)
        if region.is_empty:
            raise ValueError(
                f"No area satisfies depth_range={depth_range} AND "
                f"min_flooded_fraction={min_flooded_fraction} inside bounding box."
            )

    points, info = spread_points(region, n_points, seed=seed, cv_target=cv_target,
                                 max_iter=max_iter)
    if echo is not None:
        why = {'cv_target': f"reached cv_target {cv_target:g}",
               'plateau': "cell-area spread stopped improving",
               'max_iter': f"hit max_iter {max_iter}"}[info['stop']]
        echo(f"  Lloyd relaxation: {info['n_iter']} iterations, "
             f"final cell-area cv {info['final_cv']:.3f} ({why})")
    return points


def plot_release_points(
    mesh,
    points,
    depth_range,
    bbox_poly_coords,
    stats_grid_center=None,
    stats_grid_span=None,
    save_path=None,
):
    triang = mesh.triangulation()

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.tricontourf(triang, mesh.water_depth, levels=[depth_range[0], depth_range[1]], alpha=0.3)
    ax.triplot(triang, color='grey', linewidth=0.2, alpha=0.5)

    closed = np.vstack([bbox_poly_coords, bbox_poly_coords[0]])
    ax.plot(closed[:, 0], closed[:, 1], 'k-', linewidth=1.5, label='Sampling region')

    if stats_grid_center is not None and stats_grid_span is not None:
        cx, cy = stats_grid_center
        hx, hy = stats_grid_span[0] / 2, stats_grid_span[1] / 2
        stats_box = np.array([
            [cx - hx, cy - hy], [cx + hx, cy - hy],
            [cx + hx, cy + hy], [cx - hx, cy + hy],
            [cx - hx, cy - hy],
        ])
        ax.plot(stats_box[:, 0], stats_box[:, 1], 'b--', linewidth=1.5, label='Stats grid')

    ax.scatter(points[:, 0], points[:, 1], s=20, c='red', zorder=5)
    for i, (px, py) in enumerate(points):
        ax.annotate(str(i), (px, py), textcoords='offset points', xytext=(3, 3), fontsize=6)

    all_coords = [bbox_poly_coords]
    if stats_grid_center is not None and stats_grid_span is not None:
        all_coords.append(stats_box)
    all_coords = np.vstack(all_coords)
    ax.set_xlim(all_coords[:, 0].min(), all_coords[:, 0].max())
    ax.set_ylim(all_coords[:, 1].min(), all_coords[:, 1].max())
    ax.set_aspect('equal')
    ax.legend()
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig, ax
