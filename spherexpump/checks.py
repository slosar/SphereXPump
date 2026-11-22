"""Stage 'checks': the validation of docs/HANDOFF.md Section 7 on a set of tiles.

1. round trip: P recomputed from RA, Dec of every stored source is the pixel it is filed under;
2. recount: the sources of a tile counted again from the sweep FITS files (RA, Dec, region rule)
   equal the stored number, with the same (BRICKID, OBJID) set;
3. duplicates: (REGION, BRICKID, OBJID) unique in every tile (n_dup of stage 'tiles', all tiles;
   a duplicate object would fall in the same pixel); close pairs (< 1") between north and south;
4. layout: Pearson correlation of the summed W1 flux per pixel with the SPHEREx channel nearest
   3.4 micron, for the layout and its transposed / flipped versions (identity must win);
5. DESI: matched fraction per tracer, match-distance quantiles (resolve.json);
6. read benchmark: whole tile table, 1000 random pixels.
Writes <version>/checks.json."""
import json
import os
import time

import fitsio
import numpy as np
from scipy.spatial import cKDTree

from . import config as C
from . import geometry as G
from .parallel import log, pool_imap
from .reader import Product

_G = {}


def _recount(tile):
    pieces = _G["pieces"]
    sids = pieces[pieces[:, 0] == tile, 1]
    keys = []
    for sid in sids:
        path, region = _G["sweeps"][sid]
        d = fitsio.read(path, columns=["RA", "DEC", "BRICKID", "OBJID"])
        n = G.is_north(d["RA"], d["DEC"])
        d = d[n if region == "north" else ~n]
        d = d[(G.radec_to_p(d["RA"], d["DEC"]) >> C.TILE_SHIFT) == tile]
        keys.append(np.int64(C.REGIONS.index(region)) << 50 | d["BRICKID"].astype(np.int64) << 24 | d["OBJID"].astype(np.int64))
    return np.sort(np.concatenate(keys))


def _layout_corr(t, tile):
    path = G.tile_path(tile)
    if not os.path.exists(path):
        return None
    F = fitsio.FITS(path)
    wl = F["SPECTRAL_CHANNELS"].read()["WAVELENGTH"]
    c = int(np.argmin(np.abs(wl - 3.4)))
    img = F["IMAGE"][c:c + 1, :, :][0]
    F.close()
    off = t._off
    k = np.repeat(np.arange(C.NPIX_TILE), np.diff(off))
    w1 = t.h["src/FLUX_W1"][:]
    ls = np.bincount(k, weights=np.nan_to_num(np.clip(w1, 0, None)), minlength=C.NPIX_TILE).reshape(512, 512)
    out = {"channel": c, "wavelength": float(wl[c])}
    for name, f in [("identity", lambda a: a), ("transpose", lambda a: a.T), ("flipud", np.flipud),
                    ("fliplr", np.fliplr), ("rot180", lambda a: a[::-1, ::-1])]:
        l2 = f(ls)
        ok = np.isfinite(img)
        out[name] = float(np.corrcoef(np.arcsinh(img[ok] / 0.01), np.arcsinh(l2[ok] / 10.0))[0, 1]) if ok.sum() > 100 else None
    return out


def check_tile(tile):
    P = _G["P"]
    res = {"tile": tile}
    with P.tile(tile) as t:
        ra, dec = t.h["src/RA"][:], t.h["src/DEC"][:]
        n = len(ra)
        p = G.radec_to_p(ra, dec)
        k = np.repeat(np.arange(C.NPIX_TILE), np.diff(t._off))
        res["n_src"] = n
        res["roundtrip_tile_ok"] = bool(((p >> C.TILE_SHIFT) == tile).all())
        res["roundtrip_pixel_ok"] = bool(np.array_equal(P.inv[p & C.REL_MASK], k))
        reg = t.h["src/REGION"][:]
        key = np.sort(reg.astype(np.int64) << 50 | t.h["src/BRICKID"][:].astype(np.int64) << 24 | t.h["src/OBJID"][:].astype(np.int64))
        res["duplicates_in_tile"] = int(n - len(np.unique(key)))
        if _G["recount"]:
            ref = _recount(tile)
            res["recount_n"] = int(len(ref))
            res["recount_same_ids"] = bool(np.array_equal(ref, key))
        if (reg == 0).any() and (reg == 1).any():
            xyz = np.asarray(G.hp.ang2vec(ra, dec, lonlat=True))
            tn = cKDTree(xyz[reg == 0])
            d, _ = tn.query(xyz[reg == 1], distance_upper_bound=np.radians(1 / 3600))
            res["north_south_pairs_1arcsec"] = int(np.isfinite(d).sum())
        # DESI back-links
        dr = t.h["src/DESI_ROW"][:]
        ls_row = t.h["desi/LS_ROW"][:]
        m = np.flatnonzero(dr >= 0)
        res["desi_links_ok"] = bool(np.array_equal(ls_row[dr[m]], m))
        if _G["layout"]:
            res["layout_corr"] = _layout_corr(t, tile)
        # read benchmark
        t0 = time.time()
        t.src()
        res["t_read_tile"] = time.time() - t0
        rng = np.random.default_rng(tile)
        ys, xs = rng.integers(0, 512, 1000), rng.integers(0, 512, 1000)
        t0 = time.time()
        t.pixels(ys, xs)
        res["t_1000_pixels"] = time.time() - t0
    res["file_mb"] = os.path.getsize(P.path(tile)) / 1e6
    return res


def run(version, nproc, tiles=None, n_tiles=24):
    vd, w = C.version_dir(version), C.work_dir(version)
    P = Product(vd)
    pieces = np.load(os.path.join(w, "tile_shards.npz"))["pieces"]
    sweeps = json.load(open(os.path.join(w, "sweeps.json")))
    if tiles is None:
        rng = np.random.default_rng(1)
        multi = np.unique(pieces[:, 0], return_counts=True)
        # half random tiles, half tiles spread over several sweep files (boundaries)
        cand_multi = multi[0][multi[1] >= 3]
        tiles = sorted(set(rng.choice(P.tiles, min(n_tiles // 2, len(P.tiles)), replace=False).tolist()
                           + rng.choice(cand_multi, min(n_tiles // 2, len(cand_multi)), replace=False).tolist()))
    _G.update(P=P, pieces=pieces, sweeps=sweeps, recount=True, layout=os.path.exists(C.SPHEREX_ROOT))
    rows = list(pool_imap(check_tile, list(tiles), nproc, label="checks"))
    rows.sort(key=lambda r: r["tile"])
    summ = {
        "tiles": [r["tile"] for r in rows],
        "roundtrip_all_ok": all(r["roundtrip_tile_ok"] and r["roundtrip_pixel_ok"] for r in rows),
        "recount_all_ok": all(r["recount_n"] == r["n_src"] and r["recount_same_ids"] for r in rows),
        "duplicates_in_tiles": sum(r["duplicates_in_tile"] for r in rows),
        "desi_links_all_ok": all(r["desi_links_ok"] for r in rows),
        "north_south_pairs_1arcsec": sum(r.get("north_south_pairs_1arcsec", 0) for r in rows),
        "layout_identity_wins": all(max((k for k in ("identity", "transpose", "flipud", "fliplr", "rot180")),
                                        key=lambda k: r["layout_corr"][k] or -9) == "identity"
                                    for r in rows if r.get("layout_corr")),
        "median_t_read_tile_s": float(np.median([r["t_read_tile"] for r in rows])),
        "median_t_1000_pixels_s": float(np.median([r["t_1000_pixels"] for r in rows])),
        "median_n_src": float(np.median([r["n_src"] for r in rows])),
        "median_file_mb": float(np.median([r["file_mb"] for r in rows])),
    }
    rj = os.path.join(w, "resolve.json")
    if os.path.exists(rj):
        R = json.load(open(rj))
        summ["bricks_in_several_files"] = {k: v for k, v in R.items() if k.startswith("bricks_in_several")}
        summ["desi"] = R["desi"]
    if P.index is not None and "n_dup" in P.index:
        summ["duplicates_all_tiles"] = int(P.index["n_dup"].sum())
        summ["n_tiles_total"] = int(len(P.tiles))
        summ["n_src_total"] = int(P.index["n_src"].sum())
    out = {"summary": summ, "per_tile": rows}
    with open(os.path.join(vd, "checks.json"), "w") as f:
        json.dump(out, f, indent=1)
    log(json.dumps(summ, indent=1))
