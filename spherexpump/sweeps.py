"""Stage 'sweeps' (pass 1): one shard per DR11 sweep file.

For every sweep file: read the needed columns of the sweep and of its row-matched photo-z file,
keep the rows of the file's region (north rule of geometry.is_north), compute the full-resolution
SPHEREx pixel P, sort by P and write work/shards/<sid>.npy (dtype config.SHARD_DTYPE). The side
file <sid>_meta.npz has the tiles of the shard with their first row and count, the DESI match
candidates (DESI objects within MATCH_CAND_ARCSEC of a source of this file, nearest source), and
diagnostics (brick ids, extinction coefficients, photo-z SURVEY strings)."""
import json
import os
import time

import fitsio
import healpy as hp
import numpy as np
from scipy.spatial import cKDTree

from . import config as C
from . import geometry as G
from .parallel import log, my_items, pool_imap

_G = {}
ID_COLS = ["RELEASE", "BRICKID", "OBJID", "TYPE", "RA", "DEC", "EBV", "SHAPE_R", "MASKBITS", "GAIA_PHOT_G_MEAN_MAG"]
PZ_BASE = ["Z_PHOT_MEDIAN", "Z_PHOT_STD", "Z_PHOT_L68", "Z_PHOT_U68"]


def shard_path(version, sid):
    return os.path.join(C.work_dir(version), "shards", f"{sid:04d}.npy")


def _xyz(ra, dec):
    return np.asarray(hp.ang2vec(ra, dec, lonlat=True))


def _save_npy(path, arr):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _type_codes(t):
    u, inv = np.unique(t, return_inverse=True)
    lut = np.array([C.TYPE_CODES.get(x.decode().strip() if isinstance(x, bytes) else str(x).strip(), 0) for x in u], np.uint8)
    return lut[inv]


def process(sid):
    version = _G["version"]
    path, region = _G["sweeps"][sid]
    out = shard_path(version, sid)
    meta = out.replace(".npy", "_meta.npz")
    if os.path.exists(meta):
        return sid, "exists", 0.0
    t0 = time.time()
    F = fitsio.FITS(path)
    names = set(F[1].get_colnames())
    bands = [b for b in C.BANDS if f"FLUX_{b}" in names]
    nobs_bands = [b for b in C.NOBS_BANDS if f"NOBS_{b}" in names]
    cols = (ID_COLS + [f"FLUX_{b}" for b in bands] + [f"FLUX_IVAR_{b}" for b in bands]
            + [f"MW_TRANSMISSION_{b}" for b in bands] + [f"NOBS_{b}" for b in nobs_bands])
    d = F[1].read(columns=cols)
    F.close()
    PF = fitsio.FITS(C.photoz_path(path))
    pnames = set(PF[1].get_colnames())
    sfx = [s for s in ("", "_I") if "Z_PHOT_MEDIAN" + s in pnames]
    pcols = (["RELEASE", "BRICKID", "OBJID", "Z_SPEC", "SURVEY", "SURVEY_BITMASK"]
             + [c + s for s in sfx for c in PZ_BASE] + ["TRAINING" + s for s in sfx])
    pz = PF[1].read(columns=pcols)
    PF.close()
    t_read = time.time() - t0
    n_file = len(d)
    assert len(pz) == n_file, f"{path}: photo-z file has {len(pz)} rows, sweep {n_file}"
    for c in ("RELEASE", "BRICKID", "OBJID"):
        assert np.array_equal(pz[c], d[c]), f"{path}: photo-z rows do not match the sweep ({c})"

    north = G.is_north(d["RA"], d["DEC"])
    keep = north if region == "north" else ~north
    d, pz = d[keep], pz[keep]
    p = G.radec_to_p(d["RA"], d["DEC"])
    o = np.argsort(p, kind="stable")
    d, pz, p = d[o], pz[o], p[o]
    n = len(d)

    rec = np.zeros(n, C.SHARD_DTYPE)
    rec["P"] = p
    for c in ("RA", "DEC", "RELEASE", "BRICKID", "OBJID", "EBV", "SHAPE_R", "MASKBITS", "GAIA_PHOT_G_MEAN_MAG"):
        rec[c] = d[c]
    rec["REGION"] = C.REGIONS.index(region)
    rec["TYPE"] = _type_codes(d["TYPE"])
    for b in C.BANDS:
        if b in bands:
            rec[f"FLUX_{b}"], rec[f"FLUX_IVAR_{b}"] = d[f"FLUX_{b}"], d[f"FLUX_IVAR_{b}"]
        else:
            rec[f"FLUX_{b}"], rec[f"FLUX_IVAR_{b}"] = np.nan, 0.0
    for b in nobs_bands:
        rec[f"NOBS_{b}"] = d[f"NOBS_{b}"]
    for s in ("", "_I"):
        for c in PZ_BASE:
            rec[c + s] = pz[c + s] if s in sfx else np.nan
    rec["Z_SPEC"], rec["SURVEY_BITMASK"] = pz["Z_SPEC"], pz["SURVEY_BITMASK"]
    rec["TRAINING"] = pz["TRAINING"].astype(np.uint8) | ((pz["TRAINING_I"].astype(np.uint8) << 1) if "_I" in sfx else 0)
    rec["Z_DESI"], rec["DESI_ROW"], rec["DESI_FLAG"] = np.nan, -1, 0
    _save_npy(out, rec)

    tiles, starts, counts = np.unique(p >> C.TILE_SHIFT, return_index=True, return_counts=True)

    # extinction coefficients R_b = -2.5 log10(MW_TRANSMISSION_b) / EBV (should be constant per region)
    ext = {}
    e = d["EBV"] > 0.02
    for b in bands:
        if e.any():
            r = -2.5 * np.log10(d[f"MW_TRANSMISSION_{b}"][e]) / d["EBV"][e]
            ext[b] = [float(r.min()), float(np.median(r)), float(r.max())]
    surveys = {}
    for s_, m_ in set(zip(pz["SURVEY"].tolist(), pz["SURVEY_BITMASK"].tolist())):
        surveys[(s_.decode() if isinstance(s_, bytes) else s_).strip()] = int(m_)

    # DESI candidates: DESI objects in the NSIDE-256 cells of the sources and their neighbours
    cd, cr, cdist, cp = (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.int64))
    if n:
        cells = np.unique(p >> C.SEL_SHIFT)
        nb = hp.get_all_neighbours(C.NSIDE_DESI_SEL, cells, nest=True).ravel()
        cells = np.unique(np.concatenate([cells, nb[nb >= 0]]))
        dsel = _G["desi_cell"]
        lo, hi = np.searchsorted(dsel, cells, "left"), np.searchsorted(dsel, cells, "right")
        m = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)] + [np.zeros(0, np.int64)])
        if len(m):
            tree = cKDTree(_xyz(d["RA"], d["DEC"]))
            rad = np.radians(C.MATCH_CAND_ARCSEC / 3600.0)
            dist, j = tree.query(_xyz(_G["desi_ra"][m], _G["desi_dec"][m]), distance_upper_bound=rad)
            ok = np.isfinite(dist)
            cd, cr = m[ok].astype(np.int32), j[ok].astype(np.int32)
            cdist = np.degrees(2 * np.arcsin(dist[ok] / 2)).astype(np.float32) * 3600.0
            cp = p[cr]
    np.savez(meta + ".tmp.npz", tiles=tiles, starts=starts, counts=counts, n_file=n_file, n_kept=n,
             cand_desi=cd, cand_row=cr, cand_dist=cdist, cand_p=cp, brickids=np.unique(d["BRICKID"]),
             info=json.dumps({"path": path, "region": region, "bands": bands, "photoz_sfx": sfx, "ext": ext,
                              "surveys": surveys, "t_read": t_read, "t_total": time.time() - t0}))
    os.replace(meta + ".tmp.npz", meta)
    return sid, "done", time.time() - t0


def run(version, nproc, sids=None):
    with open(os.path.join(C.work_dir(version), "sweeps.json")) as f:
        sweeps = json.load(f)
    os.makedirs(os.path.join(C.work_dir(version), "shards"), exist_ok=True)
    desi = np.load(os.path.join(C.work_dir(version), "desi_prep.npy"), mmap_mode="r")
    _G.update(version=version, sweeps=sweeps, desi_cell=np.asarray(desi["P_OWN"]) >> C.SEL_SHIFT,
              desi_ra=np.asarray(desi["TARGET_RA"]), desi_dec=np.asarray(desi["TARGET_DEC"]))
    items = list(range(len(sweeps))) if sids is None else list(sids)
    # big (south) files first for load balance: file size as a proxy
    items = my_items(sorted(items, key=lambda s: -os.path.getsize(sweeps[s][0])))
    log(f"pass 1: {len(items)} sweep files on {nproc} processes")
    t = []
    for sid, status, dt in pool_imap(process, items, nproc, label="sweeps"):
        t.append(dt)
    log(f"pass 1 done; mean time per new file {np.mean([x for x in t if x > 0] or [0]):.1f} s")
