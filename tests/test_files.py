"""File-name and parameter traps: a set keeps its cache parameters, whole-sky parts are named after their runs."""
import json
import os

import numpy as np
import pytest

from spherexpump.nn import cache, common as N, sky


@pytest.fixture
def sets(tmp_path, monkeypatch):
    monkeypatch.setattr(N, "root", lambda name="lrg": str(tmp_path / name))
    monkeypatch.setattr(cache, "_G", {})
    return tmp_path


def test_new_set_uses_no_pipeline_flag(sets):
    par = cache.use_set("new")
    assert par["flag_mask"] == 0 and cache._G["flag_mask"] == 0
    assert json.load(open(sets / "new" / "cache.json")) == par
    assert cache.use_set("new", 0) == par
    with pytest.raises(SystemExit):
        cache.use_set("new", N.FLAG_OUTLIER)                             # another mask needs another set name


def test_set_older_than_cache_json_keeps_its_mask(sets):
    os.makedirs(sets / "old")
    np.savez(sets / "old" / "sigma.npz", sigma=np.ones(N.NCHAN))
    assert cache.use_set("old")["flag_mask"] == N.FLAG_OUTLIER
    with pytest.raises(SystemExit):
        cache.use_set("old", 0)


def test_set_made_with_other_constants_is_refused(sets, monkeypatch):
    cache.use_set("a")
    monkeypatch.setattr(cache, "MIN_BG", cache.MIN_BG + 1)
    with pytest.raises(SystemExit):
        cache.use_set("a")


def test_sky_parts_are_named_after_their_runs():
    assert sky.part_tag(["a", "b"]) != sky.part_tag(["a", "c"]) != sky.part_tag(["b", "a"])
    assert sky.part_tag(["a", "b"]) == sky.part_tag(["a", "b"]) and sky.part_tag(["a"], "prod") == "prod"


def test_names_and_shuffle():
    assert N.ztag(0.5) == "z0500" and N.ztag(1.25) == "z1250"
    tnb = np.array([40] * 70 + [7] * 70)
    relb = np.concatenate([np.arange(n) for n in tnb])
    src_tile, src = N.shuffle_source(relb, tnb, seed=3)
    assert (src_tile != np.arange(len(tnb))).all()                       # no tile keeps its own data
    off = np.concatenate([[0], np.cumsum(tnb)])
    ok = src >= 0
    assert (relb[src[ok]] == relb[ok]).all()                             # same place inside the source tile
    tile_of = np.repeat(np.arange(len(tnb)), tnb)
    assert (tile_of[src[ok]] == src_tile[tile_of[ok]]).all()


def test_brightness_keeps_channel_scale_and_coverage(sets, monkeypatch, tmp_path):
    import fitsio
    monkeypatch.setattr(N, "NCHAN", 1)
    image = np.full((1, 512, 512), 7.0, np.float32)
    image[:, 128:, :] = 22.
    hits = np.ones_like(image, dtype=np.int16)
    hits[:, :64, :64] = 0
    hits[:, :5, :64] = 1  # 320 samples is below the minimum for either input.
    path = str(tmp_path / "cube.fits")
    with fitsio.FITS(path, "rw") as f:
        for name, data in [("IMAGE", image), ("NHITS", hits), ("FLAGS", hits*0)]:
            f.write(data, extname=name)
    monkeypatch.setattr(cache, "tile_path", lambda tile: path)
    cache.use_set("base")
    contrast, _, ok, _ = cache._load(0)
    cache.use_set("raw", input_mode="brightness")
    flux, _, ok_raw, _ = cache._load(0)
    np.testing.assert_array_equal(ok_raw, ok)
    assert not ok_raw[0, 0, 0]
    np.testing.assert_array_equal(flux[ok], image[ok])
    np.testing.assert_array_equal(contrast[ok], 0.)
    centered, _, _, _ = cache._load(0, measure_scatter=True)
    np.testing.assert_array_equal(centered[ok], contrast[ok])
    with pytest.raises(SystemExit):
        cache.use_set("raw", input_mode="contrast")
