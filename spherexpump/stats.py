"""Stage 'stats': summary statistics of the product, for the plots of scripts/make_plots.py.

Part 1, every tile: histograms of the number of sources per SPHEREx pixel (by region, coverage
class and source class), of the brightest galaxy per pixel, of magnitudes, photo-z and DESI
redshifts, DESI match distances, and per-tile totals for sky maps.
Part 2, a sample of tiles with their SPHEREx cubes: spectra of pixels by number of sources,
per-channel noise of empty pixels, NHITS, SPHEREx 3.4 micron flux against the summed W1 flux of
the sources, and the SPHEREx spectra of DESI objects.

Pixel classes (from the randoms, on 8 x 8 pixel blocks = NSIDE-2048 cells, ~40 randoms each):
  footprint: N_RAND >= 0.5 * expected and N_OBS_GRZ >= 0.5 * N_RAND;
  clean:     footprint and N_GRZ_CLEAN == N_RAND (every random observed in g, r, z and outside
             the BRIGHT, GALAXY and CLUSTER masks).
Magnitudes are AB, corrected for extinction with R_b * EBV (R_b per region from resolve.json).
Galaxies: TYPE in REX, EXP, DEV, SER; 'psf': TYPE PSF."""
import json
import os

import fitsio
import healpy as hp
import numpy as np
from scipy.ndimage import maximum_filter

from . import config as C
from . import geometry as G
from .parallel import log, pool_imap
from .reader import Product

_G = {}
NMAX = 256
CATS = ["all", "gal", "gal_z21", "gal_z22", "gal_z23", "psf", "desi", "desi_lrg"]
COVS = ["footprint", "clean"]
MAG_BINS = np.round(np.arange(10, 28.001, 0.1), 3)
PZ_BINS = np.round(np.arange(0, 2.0001, 0.02), 3)
DZ_BINS = np.round(np.arange(0, 4.0001, 0.01), 3)
DIST_BINS = np.round(np.arange(0, 2.0001, 0.02), 3)
NANOMAGGY_MJYSR = 3.631e-6 * 1e-6 / (4 * np.pi / (12 * C.NSIDE_PIX ** 2))   # 1 nmgy in one pixel, MJy/sr
SKIP_CHANNELS = (50, 51)


def _mags(flux, ebv, reg, band):
    R = np.asarray(_G["R"][band])[reg]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = 22.5 - 2.5 * np.log10(flux) - R * ebv
    return np.where(flux > 0, m, np.inf)


def _pixel_classes(t, tile):
    cov = t.cov()
    blk = lambda a: a.astype(np.int64).reshape(64, 2, 64, 2).sum((1, 3))
    nr, ng, nc = blk(cov["N_RAND"]), blk(cov["N_OBS_GRZ"]), blk(cov["N_GRZ_CLEAN"])
    exp = 4 * _G["exp_cell"]
    foot = (nr >= 0.5 * exp) & (ng >= 0.5 * nr)
    clean = foot & (nc == nr)
    up = lambda a: np.repeat(np.repeat(a, 8, 0), 8, 1).ravel()
    lon, lat = hp.pix2ang(C.NSIDE_PIX, _G["P"].sky_pixel(tile).ravel(), nest=True, lonlat=True)
    preg = np.where(G.is_north(lon, lat), 0, 1)
    return preg, up(foot), up(clean)


def tile_stats(tile):
    P = _G["P"]
    with P.tile(tile) as t:
        s = t.src(["FLUX_G", "FLUX_Z", "FLUX_W1", "EBV", "TYPE", "REGION", "Z_PHOT_MEDIAN", "DESI_FLAG"])
        k = np.repeat(np.arange(C.NPIX_TILE), np.diff(t._off))
        de = t.desi(["Z", "ZWARN", "SPECTYPE", "CLUSTERING", "MATCH_STATUS", "MATCH_DIST"])
        dcnt = t.desi_counts().ravel()
        preg, foot, clean = _pixel_classes(t, tile)
    reg = s["REGION"].astype(np.int64)
    zm = _mags(s["FLUX_Z"], s["EBV"], reg, "Z")
    w1 = _mags(s["FLUX_W1"], s["EBV"], reg, "W1")
    gal = np.isin(s["TYPE"], [2, 3, 4, 5])
    psf = s["TYPE"] == 1
    sel = {"all": np.ones(len(k), bool), "gal": gal, "gal_z21": gal & (zm < 21), "gal_z22": gal & (zm < 22),
           "gal_z23": gal & (zm < 23), "psf": psf, "desi": (s["DESI_FLAG"] & C.FLAG_DESI) > 0,
           "desi_lrg": (s["DESI_FLAG"] & C.FLAG_TRACER0) > 0}
    out = {}
    H = np.zeros((2, 2, len(CATS), NMAX), np.int64)
    pixmask = [[(preg == r) & foot, (preg == r) & clean] for r in (0, 1)]
    for j, c in enumerate(CATS):
        cnt = np.minimum(np.bincount(k[sel[c]], minlength=C.NPIX_TILE), NMAX - 1)
        for r in (0, 1):
            for v in (0, 1):
                H[r, v, j] = np.bincount(cnt[pixmask[r][v]], minlength=NMAX)
    out["count_hist"] = H
    dh = np.zeros((2, 2, NMAX), np.int64)
    dc = np.minimum(dcnt, NMAX - 1)
    for r in (0, 1):
        for v in (0, 1):
            dh[r, v] = np.bincount(dc[pixmask[r][v]], minlength=NMAX)
    out["desi_table_count_hist"] = dh
    # brightest galaxy (z band) per pixel; pixels without a galaxy go to the overflow bin
    g = np.flatnonzero(gal & np.isfinite(zm))
    best = np.full(C.NPIX_TILE, np.inf)
    o = g[np.lexsort((zm[g], k[g]))]
    first = o[np.r_[True, k[o][1:] != k[o][:-1]]] if len(o) else o
    best[k[first]] = zm[first]
    bh = np.zeros((2, 2, len(MAG_BINS)), np.int64)
    for r in (0, 1):
        for v in (0, 1):
            b = best[pixmask[r][v]]
            bh[r, v, :-1] = np.histogram(b, MAG_BINS)[0]
            bh[r, v, -1] = (b >= MAG_BINS[-1]).sum()
    out["brightest_gal_z_hist"] = bh
    # magnitudes and photo-z, sources of clean pixels only
    inc = clean[k]
    mh = np.zeros((2, 3, 2, len(MAG_BINS) - 1), np.int64)     # region, class(all, gal, psf), band(z, W1)
    pz = np.zeros((2, 3, len(PZ_BINS) - 1), np.int64)
    for r in (0, 1):
        for ci, cm in enumerate([sel["all"], gal, psf]):
            m = inc & cm & (reg == r)
            mh[r, ci, 0] = np.histogram(zm[m], MAG_BINS)[0]
            mh[r, ci, 1] = np.histogram(w1[m], MAG_BINS)[0]
        for ci, lim in enumerate([21, 22, 23]):
            m = inc & gal & (zm < lim) & (reg == r)
            pz[r, ci] = np.histogram(s["Z_PHOT_MEDIAN"][m], PZ_BINS)[0]
    out["mag_hist"], out["photoz_hist"] = mh, pz
    out["type_counts"] = np.bincount(s["TYPE"].astype(np.int64) + 8 * reg, minlength=16)
    # DESI
    zh = np.zeros((len(C.TRACERS) + 3, 2, len(DZ_BINS) - 1), np.int64)   # tracers, ZWARN0 GALAXY/QSO/STAR; matched?
    disth = np.zeros((3, len(DIST_BINS) - 1), np.int64)
    good = de["ZWARN"] == 0
    for j in range(len(C.TRACERS)):
        m = (de["CLUSTERING"] & (1 << j)) > 0
        for mm in (0, 1):
            zh[j, mm] = np.histogram(de["Z"][m & ((de["MATCH_STATUS"] == 1) == bool(mm))], DZ_BINS)[0]
    for name, code in C.SPECTYPE_CODES.items():
        m = good & (de["SPECTYPE"] == code)
        for mm in (0, 1):
            zh[len(C.TRACERS) + code, mm] = np.histogram(de["Z"][m & ((de["MATCH_STATUS"] == 1) == bool(mm))], DZ_BINS)[0]
        disth[code] = np.histogram(de["MATCH_DIST"][m & np.isfinite(de["MATCH_DIST"])], DIST_BINS)[0]
    out["desi_z_hist"], out["match_dist_hist"] = zh, disth
    # per tile totals
    out["tile_row"] = np.array([tile, len(k), gal.sum(), sel["gal_z22"][clean[k]].sum(), foot.sum(), clean.sum(),
                                len(de["Z"]), sel["desi"].sum(), sel["desi_lrg"].sum(), (preg == 0).mean()], np.float64)
    return out


TILE_ROW = ["tile", "n_src", "n_gal", "n_gal_z22_clean", "n_pix_footprint", "n_pix_clean", "n_desi_table",
            "n_desi_matched", "n_desi_lrg_matched", "frac_north_pixels"]
W1_BINS = np.linspace(-1, 9, 101)      # asinh(flux / 0.01 MJy/sr)


def spx_sample(tile):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)     # channels 50, 51 are blank (all NaN)
    P = _G["P"]
    path = G.tile_path(tile)
    F = fitsio.FITS(path)
    img = F["IMAGE"].read()
    nh = F["NHITS"].read()
    wl = F["SPECTRAL_CHANNELS"].read()["WAVELENGTH"].astype(np.float64)
    F.close()
    use = np.array([c for c in range(img.shape[0]) if c not in SKIP_CHANNELS])
    valid = np.isfinite(img[use]).all(0)
    with P.tile(tile) as t:
        s = t.src(["FLUX_W1", "FLUX_Z", "TYPE", "GAIA_PHOT_G_MEAN_MAG", "DESI_ROW", "REGION", "EBV"])
        off = t._off
        de = t.desi(["Z", "ZWARN", "SPECTYPE", "CLUSTERING", "LS_ROW", "TARGETID"])
        preg, foot, clean = _pixel_classes(t, tile)
    k = np.repeat(np.arange(C.NPIX_TILE), np.diff(off))
    n_all = np.diff(off).reshape(512, 512)
    gm = s["GAIA_PHOT_G_MEAN_MAG"]
    bright = np.zeros(C.NPIX_TILE, bool)
    bright[k[(gm > 0) & (gm < 17)]] = True
    near_star = maximum_filter(bright.reshape(512, 512), size=5)
    ok = valid & clean.reshape(512, 512) & ~near_star
    out = {"tile": tile, "wl": wl}
    spec = img.reshape(img.shape[0], -1)
    ncl = np.minimum(n_all, 5).ravel()
    out["spec_by_n"] = np.full((6, 4, img.shape[0]), np.nan)        # N = 0..5+; mean, median, p16, p84
    out["npix_by_n"] = np.zeros(6, np.int64)
    for n in range(6):
        m = ok.ravel() & (ncl == n)
        out["npix_by_n"][n] = m.sum()
        if m.sum() > 10:
            x = spec[:, m]
            out["spec_by_n"][n] = [np.nanmean(x, 1), np.nanmedian(x, 1), np.nanpercentile(x, 16, 1), np.nanpercentile(x, 84, 1)]
    e = spec[:, ok.ravel() & (ncl == 0)]
    out["noise_empty"] = 1.4826 * np.nanmedian(np.abs(e - np.nanmedian(e, 1, keepdims=True)), 1) if e.shape[1] > 10 else np.full(len(wl), np.nan)
    out["nhits_hist"] = np.array([np.bincount(np.clip(nh[c][valid], 0, 40), minlength=41) for c in range(nh.shape[0])])
    # W1 of the sources against SPHEREx at 3.4 micron
    c34 = int(np.argmin(np.abs(wl - 3.4)))
    lsw1 = np.bincount(k, weights=np.nan_to_num(np.clip(s["FLUX_W1"], 0, None)), minlength=C.NPIX_TILE) * NANOMAGGY_MJYSR
    a = np.arcsinh(lsw1[valid.ravel()] / 0.01)
    b = np.arcsinh(spec[c34][valid.ravel()] / 0.01)
    out["w1_2d"] = np.histogram2d(a, b, [W1_BINS, W1_BINS])[0]
    # 3x3 sum of the sources (PSF spill-over into the neighbours)
    l2 = lsw1.reshape(512, 512)
    l3 = sum(np.roll(np.roll(l2, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    out["w1_2d_3x3"] = np.histogram2d(np.arcsinh(l3[valid] / 0.01), b, [W1_BINS, W1_BINS])[0]
    out["c34"] = c34
    # SPHEREx spectra at the DESI objects matched to a source (ZWARN == 0)
    m = np.flatnonzero((de["LS_ROW"] >= 0) & (de["ZWARN"] == 0))
    kk = k[de["LS_ROW"][m]]
    keep = ok.ravel()[kk]
    m, kk = m[keep], kk[keep]
    out["desi_spec"] = spec[:, kk].T.astype(np.float32)
    out["desi_z"] = de["Z"][m].astype(np.float32)
    out["desi_spectype"] = de["SPECTYPE"][m]
    out["desi_clustering"] = de["CLUSTERING"][m]
    out["desi_npix"] = n_all.ravel()[kk].astype(np.int16)
    out["desi_w1"] = s["FLUX_W1"][de["LS_ROW"][m]]
    out["desi_fz"] = s["FLUX_Z"][de["LS_ROW"][m]]
    out["desi_targetid"] = de["TARGETID"][m]
    out["desi_k"] = kk.astype(np.int32)
    return out


def run(version, nproc, tiles=None, n_sample=32):
    vd, w = C.version_dir(version), C.work_dir(version)
    P = Product(vd)
    R = json.load(open(os.path.join(w, "resolve.json")))["ext_coeff"]
    Rb = {b: [R.get("north", {}).get(b, [0, 0, 0])[1], R["south"][b][1]] for b in ("G", "Z", "W1")}
    exp_cell = json.load(open(os.path.join(w, "randoms.json")))["expected_per_cell"]
    _G.update(P=P, R=Rb, exp_cell=exp_cell)
    tl = P.tiles if tiles is None else np.asarray(tiles)
    acc, rows = {}, []
    for r in pool_imap(tile_stats, [int(x) for x in tl], nproc, label="stats"):
        rows.append(r.pop("tile_row"))
        for kk, v in r.items():
            acc[kk] = acc.get(kk, 0) + v
    od = os.path.join(vd, "stats")
    os.makedirs(od, exist_ok=True)
    np.savez(os.path.join(od, "stats.npz"), tile_rows=np.array(rows), tile_row_names=np.array(TILE_ROW), cats=np.array(CATS),
             covs=np.array(COVS), mag_bins=MAG_BINS, pz_bins=PZ_BINS, dz_bins=DZ_BINS, dist_bins=DIST_BINS,
             tracers=np.array(C.TRACERS), R=json.dumps(Rb), **acc)
    log(f"stats of {len(rows)} tiles written")
    if not os.path.exists(C.SPHEREX_ROOT):
        log("SPHEREx cubes not found: no sample statistics")
        return
    rows = np.array(rows)
    rng = np.random.default_rng(2)
    ok = (rows[:, 5] > 0.7 * C.NPIX_TILE) & (rows[:, 8] > 0)
    north = rows[:, 9] > 0.5
    pick = []
    for msk in (ok & north, ok & ~north):
        cand = rows[msk]
        cand = cand[cand[:, 8] >= np.median(cand[:, 8])] if len(cand) else cand
        pick += rng.choice(cand[:, 0].astype(int), min(n_sample // 2, len(cand)), replace=False).tolist()
    log(f"SPHEREx sample: {len(pick)} tiles")
    res = list(pool_imap(spx_sample, pick, min(nproc, 32), label="spx"))
    cat = {}
    for kk in res[0]:
        if kk.startswith("desi_"):
            cat[kk] = np.concatenate([r[kk] for r in res])
        elif kk in ("spec_by_n", "noise_empty"):
            cat[kk] = np.array([r[kk] for r in res])
        elif kk in ("npix_by_n", "nhits_hist", "w1_2d", "w1_2d_3x3"):
            cat[kk] = sum(r[kk] for r in res)
    cat["desi_tile"] = np.concatenate([np.full(len(r["desi_z"]), r["tile"]) for r in res])
    np.savez(os.path.join(od, "spx_sample.npz"), tiles=np.array([r["tile"] for r in res]), wl=res[0]["wl"],
             c34=res[0]["c34"], w1_bins=W1_BINS, **cat)
    log(f"SPHEREx sample statistics written ({len(cat['desi_z'])} DESI spectra)")
