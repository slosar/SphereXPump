"""Stage 'randoms': coverage of every tile on NSIDE-4096 cells (4 x 4 image pixels) from the 20
DR11 random catalogues (2500 per deg2 each, so about 10 randoms per cell in total).

Each random is assigned to north or south by geometry.is_north (the same rule as the sources).
Outputs (dense over the sky, read by stage 'tiles'):
  work/cov_counts.npy  uint8   [12288, len(COV_COUNT_NAMES), 16384]
  work/cov_means.npy   float32 [12288, len(COV_MEAN_NAMES), 16384]   (NaN without randoms)
indexed by tile and NESTED index of the NSIDE-4096 cell inside the tile."""
import json
import os
import time

import fitsio
import numpy as np

from . import config as C
from . import geometry as G
from .parallel import log, pool_imap

_G = {}
CHUNK = 4_000_000
NQ, NM = len(C.COV_COUNT_NAMES), len(C.COV_MEAN_NAMES)
NCELL = 12 * C.NSIDE_COV ** 2


def _chunk(args):
    path, lo, hi = args
    cols = (["RA", "DEC", "MASKBITS", "EBV", "PHOTSYS"] + [f"NOBS_{b}" for b in C.NOBS_BANDS]
            + [f"GALDEPTH_{b}" for b in C.NOBS_BANDS] + ["PSFDEPTH_W1", "PSFDEPTH_W2"])
    d = fitsio.FITS(path)[1].read(columns=cols, rows=np.arange(lo, hi))
    north = G.is_north(d["RA"], d["DEC"])
    ps = np.char.strip(d["PHOTSYS"].astype(str))
    disagree = int(((ps == "N") != north).sum())
    cell = G.radec_to_p(d["RA"], d["DEC"]) >> C.COV_SHIFT
    u, inv = np.unique(cell, return_inverse=True)
    obs = {b: d[f"NOBS_{b}"] >= 1 for b in C.NOBS_BANDS}
    grz = obs["G"] & obs["R"] & obs["Z"]
    mb = d["MASKBITS"].astype(np.int64)
    masks = [np.ones(len(d), bool), obs["G"], obs["R"], obs["I"], obs["Z"], grz, grz & ((mb & C.CLEAN_MASK) == 0)]
    masks += [(mb >> b) & 1 == 1 for b in range(C.MASKBITS_N)] + [(mb >> C.MASKBITS_N) > 0]
    cnt = np.array([np.bincount(inv, weights=m, minlength=len(u)) for m in masks]).astype(np.uint16)
    vals = [(d[f"GALDEPTH_{b}"], obs[b]) for b in C.NOBS_BANDS] + [(d["PSFDEPTH_W1"], masks[0]),
                                                                 (d["PSFDEPTH_W2"], masks[0]), (d["EBV"], masks[0])]
    sums = np.array([np.bincount(inv, weights=np.where(m & np.isfinite(v), v, 0.0), minlength=len(u)) for v, m in vals])
    return u, cnt, sums, len(d), disagree, int(north.sum())


def run(version, nproc, nfiles=20):
    files = C.random_files()
    assert len(files) == 20, files
    files = files[:nfiles]          # fewer only for debugging
    items = []
    for f in files:
        n = fitsio.FITS(f)[1].get_nrows()
        items += [(f, lo, min(lo + CHUNK, n)) for lo in range(0, n, CHUNK)]
    log(f"randoms: {len(files)} files, {len(items)} chunks")
    counts = np.zeros((NQ, NCELL), np.uint16)
    sums = np.zeros((NM, NCELL), np.float64)
    n_tot, n_dis, n_north = 0, 0, 0
    for u, cnt, s, n, dis, nn in pool_imap(_chunk, items, nproc, label="randoms"):
        counts[:, u] += cnt
        sums[:, u] += s
        n_tot += n
        n_dis += dis
        n_north += nn
    log(f"randoms read: {n_tot}; PHOTSYS disagrees with the north rule for {n_dis}; max count {counts.max()}")
    assert counts.max() < 256
    w = C.work_dir(version)
    ntile_cell = C.NCOV_TILE ** 2
    np.save(os.path.join(w, "cov_counts.npy"), counts.reshape(NQ, C.NTILE, ntile_cell).transpose(1, 0, 2).astype(np.uint8))
    den = counts[[1, 2, 3, 4, 0, 0, 0]].astype(np.float32)   # N_OBS_G, N_OBS_R, N_OBS_I, N_OBS_Z, N_RAND x3
    with np.errstate(invalid="ignore", divide="ignore"):
        means = (sums / den).astype(np.float32)
    np.save(os.path.join(w, "cov_means.npy"), means.reshape(NM, C.NTILE, ntile_cell).transpose(1, 0, 2))
    with open(os.path.join(w, "randoms.json"), "w") as f:
        json.dump({"files": files, "n_randoms": n_tot, "n_north": n_north, "photsys_disagree": n_dis,
                   "density_per_file": C.RANDOM_DENSITY,
                   "expected_per_cell": C.RANDOM_DENSITY * len(files) * 41252.96 / NCELL}, f, indent=1)
    log("coverage maps written")
