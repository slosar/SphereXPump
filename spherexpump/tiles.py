"""Stage 'tiles' (pass 2): one HDF5 file per SPHEREx tile with Legacy Surveys sources.

The sources of a tile come from the pass-1 shards that overlap it (tile_shards.npz). They are
sorted by flat image index k = y * 512 + x (stable: within a pixel, the order of the sweep files
and then of P), DESI objects filed under the tile are attached, and the coverage maps of the tile
are added. File layout: docs/DATA_FORMAT.md. The summary of a tile (SUMMARY) is stored in the
attributes of its file; stage 'index' collects them. Tiles whose file exists are skipped."""
import json
import os
import time

import h5py
import numpy as np

from . import config as C
from . import geometry as G
from .parallel import log, my_items, pool_imap

_G = {}
SUMMARY = [("tile", "i4"), ("n_src", "i8"), ("n_desi", "i8"), ("n_desi_matched", "i8"), ("n_src_north", "i8"),
           ("n_pix_occupied", "i4"), ("frac_rand", "f4"), ("frac_grz", "f4"), ("frac_grz_clean", "f4"),
           ("max_per_pixel", "i4"), ("n_dup", "i8"), ("t_sec", "f4")]     # per-tile attributes, collected into index.h5


def _tracer_bits(clu):
    return (clu.astype(np.uint8) & 0x1F) << 2


def build(tile):
    version = _G["version"]
    out = C.tile_file(version, tile)
    if os.path.exists(out):
        return None
    t0 = time.time()
    inv, cov_rel = _G["inv"], _G["cov_rel"]
    pcs = _G["pieces"][_G["pieces"][:, 0] == tile]
    parts, keys = [], []
    for _, sid, start, count in pcs:
        sh = np.load(os.path.join(C.work_dir(version), "shards", f"{sid:04d}.npy"), mmap_mode="r")
        parts.append(np.array(sh[start:start + count]))
        keys.append((np.int64(sid) << 32) | np.arange(start, start + count, dtype=np.int64))
    src = np.concatenate(parts)
    key = np.concatenate(keys)
    assert ((src["P"] >> C.TILE_SHIFT) == tile).all()
    k = inv[src["P"] & C.REL_MASK]
    o = np.argsort(k, kind="stable")
    src, key, k = src[o], key[o], k[o]
    n = len(src)
    # the same DR11 object in two sweep files would sit in the same pixel, so this covers the sky
    ids = np.sort((src["REGION"].astype(np.int64) << 50) | (src["BRICKID"].astype(np.int64) << 24) | src["OBJID"].astype(np.int64))
    n_dup = int((ids[1:] == ids[:-1]).sum())
    offsets = np.zeros(C.NPIX_TILE + 1, np.uint32)
    np.cumsum(np.bincount(k, minlength=C.NPIX_TILE), out=offsets[1:])

    a, b = _G["desi_start"][tile], _G["desi_start"][tile + 1]
    desi = np.array(_G["desi"][a:b])
    dk = inv[desi["P_FILE"] & C.REL_MASK]
    o = np.argsort(dk, kind="stable")
    desi, dk = desi[o], dk[o]
    m = np.flatnonzero(desi["MATCH_STATUS"] == 1)
    if len(m):
        sk = np.argsort(key)
        want = (desi["LS_SHARD"][m].astype(np.int64) << 32) | desi["LS_SHARDROW"][m].astype(np.int64)
        pos = sk[np.searchsorted(key[sk], want)]
        assert np.array_equal(key[pos], want), "matched DESI source not found in its tile"
        assert np.array_equal(k[pos], dk[m])
        desi["LS_ROW"][m] = pos
        src["DESI_ROW"][pos] = m
        src["Z_DESI"][pos] = desi["Z"][m]
        f = (C.FLAG_DESI | np.where(desi["ZWARN"][m] == 0, C.FLAG_ZWARN0, 0) | _tracer_bits(desi["CLUSTERING"][m])
             | np.where(desi["SPECTYPE"][m] == C.SPECTYPE_CODES["STAR"], C.FLAG_STAR, 0))
        src["DESI_FLAG"][pos] = f.astype(np.uint8)
    doff = np.zeros(C.NPIX_TILE + 1, np.uint32)
    np.cumsum(np.bincount(dk, minlength=C.NPIX_TILE), out=doff[1:])

    cnt = np.ascontiguousarray(np.moveaxis(np.asarray(_G["cov_counts"][tile])[cov_rel], -1, 0))   # [NQ, 128, 128]
    mean = np.ascontiguousarray(np.moveaxis(np.asarray(_G["cov_means"][tile])[cov_rel], -1, 0))

    nr = cnt[0].astype(np.float64)
    exp = _G["exp_cell"]
    row = dict(tile=tile, n_src=n, n_desi=len(desi), n_desi_matched=len(m), n_src_north=int((src["REGION"] == 0).sum()),
               n_pix_occupied=int((offsets[1:] > offsets[:-1]).sum()), frac_rand=nr.mean() / exp,
               frac_grz=cnt[5].mean() / exp, frac_grz_clean=cnt[6].mean() / exp,
               max_per_pixel=int(np.diff(offsets).max()) if n else 0, n_dup=n_dup)
    tmp = out + ".tmp"
    with h5py.File(tmp, "w") as h:
        h.attrs.update(version=version, git=_G["git"], **row)
        g = h.create_group("src")
        g.create_dataset("offsets", data=offsets)
        for c, _ in C.SRC_COLUMNS:
            g.create_dataset(c, data=src[c])
        g = h.create_group("desi")
        g.create_dataset("offsets", data=doff)
        for c, _ in C.DESI_COLUMNS:
            g.create_dataset(c, data=desi[c])
        g = h.create_group("cov")
        g.create_dataset("counts", data=cnt)
        g.create_dataset("means", data=mean)
        g.attrs["count_names"] = json.dumps(C.COV_COUNT_NAMES)
        g.attrs["mean_names"] = json.dumps(C.COV_MEAN_NAMES)
        h.attrs["t_sec"] = time.time() - t0
    os.replace(tmp, out)
    return tile, n, time.time() - t0


def run(version, nproc, tiles=None):
    w = C.work_dir(version)
    rel, inv, cov_rel = G.load_layout(version)
    pieces = np.load(os.path.join(w, "tile_shards.npz"))["pieces"]
    with open(os.path.join(w, "randoms.json")) as f:
        exp_cell = json.load(f)["expected_per_cell"]
    git = open(os.path.join(w, "git_version.txt")).read().strip() if os.path.exists(os.path.join(w, "git_version.txt")) else ""
    _G.update(version=version, inv=inv, cov_rel=cov_rel, pieces=pieces, exp_cell=exp_cell, git=git,
              desi=np.load(os.path.join(w, "desi_filed.npy"), mmap_mode="r"),
              desi_start=np.load(os.path.join(w, "desi_tile_start.npy")),
              cov_counts=np.load(os.path.join(w, "cov_counts.npy"), mmap_mode="r"),
              cov_means=np.load(os.path.join(w, "cov_means.npy"), mmap_mode="r"))
    os.makedirs(os.path.join(C.version_dir(version), "tiles"), exist_ok=True)
    all_tiles = np.unique(pieces[:, 0]) if tiles is None else np.asarray(tiles)
    # biggest tiles first (load balance)
    size = np.bincount(pieces[:, 0], weights=pieces[:, 3], minlength=C.NTILE)
    items = my_items([int(t) for t in all_tiles[np.argsort(-size[all_tiles], kind="stable")]])
    log(f"pass 2: {len(items)} tiles on {nproc} processes")
    rows = [r for r in pool_imap(build, items, nproc, label="tiles") if r is not None]
    log(f"pass 2 done: {sum(x[1] for x in rows)} sources in {len(rows)} new tiles, "
        f"{sum(x[2] for x in rows):.0f} worker-seconds")
