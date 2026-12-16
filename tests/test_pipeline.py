

# --- hindcast file ordering -------------------------------------------------

def test_hindcast_files_sort_numerically_within_a_directory():
    """`schout_10.nc` is later than `schout_2.nc`; lexical order says otherwise."""
    from edna_sampling.pipeline import _time_index

    files = ["/h/2018/01/schout_10.nc", "/h/2018/01/schout_2.nc", "/h/2018/01/schout_1.nc"]
    assert sorted(files, key=_time_index) == [
        "/h/2018/01/schout_1.nc", "/h/2018/01/schout_2.nc", "/h/2018/01/schout_10.nc"]


def test_hindcast_files_sort_by_directory_before_file_number():
    """SCHISM output is split into per-month directories whose numbering restarts
    at 1, so every month has a schout_1.nc. Sorting on the filename alone would
    interleave the months - and the flooded-fraction mask is computed over
    exactly this ordering, so it would be wrong without saying so."""
    from edna_sampling.pipeline import _time_index

    files = ["/h/2018/02/schout_1.nc", "/h/2018/01/schout_10.nc",
             "/h/2018/10/schout_1.nc", "/h/2018/01/schout_1.nc"]
    assert sorted(files, key=_time_index) == [
        "/h/2018/01/schout_1.nc", "/h/2018/01/schout_10.nc",
        "/h/2018/02/schout_1.nc", "/h/2018/10/schout_1.nc"]


def test_the_sort_key_is_totally_ordered_for_odd_paths():
    """Mixing numbers and text in a sort key raises TypeError if the shapes
    differ; the key pads each element so unlike paths still compare."""
    from edna_sampling.pipeline import _time_index

    odd = ["/h/schout.nc", "/h/2018/schout_3.nc", "/h/a/b/c.nc", "/h/9/9/9.nc"]
    sorted(odd, key=_time_index)          # must not raise


# --- one grid file per run, not per chunk ---------------------------------------

def _grid(path, x=(0.0, 1.0, 2.0), created="now"):
    import numpy as np
    import xarray as xr
    xr.Dataset({"x": (("node",), np.asarray(x))},
               attrs={"created": created}).to_netcdf(path)


def test_the_first_chunk_moves_its_grid_up_and_links_to_it(tmp_path):
    from edna_sampling.pipeline import share_grid_file
    chunk = tmp_path / "run" / "run_chunk_001"
    chunk.mkdir(parents=True)
    _grid(chunk / "grid000.nc")
    shared = share_grid_file(chunk)
    assert shared == tmp_path / "run" / "grid000.nc" and shared.is_file()
    own = chunk / "grid000.nc"
    assert own.is_symlink() and str(own.readlink()) == "../grid000.nc"
    assert own.resolve() == shared.resolve()
    assert share_grid_file(chunk) is None          # already shared: nothing to do


def test_later_chunks_link_to_the_shared_grid_despite_other_timestamps(tmp_path):
    """Each run stamps its grid file with its creation time, so the files never
    match byte for byte; the variables do."""
    from edna_sampling.pipeline import share_grid_file
    run = tmp_path / "run"
    for n, stamp in ((1, "monday"), (2, "tuesday")):
        (run / f"c{n}").mkdir(parents=True)
        _grid(run / f"c{n}" / "grid000.nc", created=stamp)
        share_grid_file(run / f"c{n}")
    assert (run / "c2" / "grid000.nc").is_symlink()
    assert sorted(p.name for p in run.iterdir()) == ["c1", "c2", "grid000.nc"]


def test_a_chunk_with_a_different_grid_keeps_its_own(tmp_path):
    from edna_sampling.pipeline import share_grid_file
    run = tmp_path / "run"
    (run / "c1").mkdir(parents=True)
    (run / "c2").mkdir()
    _grid(run / "c1" / "grid000.nc")
    share_grid_file(run / "c1")
    _grid(run / "c2" / "grid000.nc", x=(0.0, 1.0, 2.5))
    said = []
    assert share_grid_file(run / "c2", echo=said.append) is None
    own = run / "c2" / "grid000.nc"
    assert own.is_file() and not own.is_symlink()
    assert "differs" in said[0]
