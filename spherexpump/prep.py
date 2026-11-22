"""Stage 'prep': the tile layout, the list of sweep files and the DESI DR1 table.

- layout.npz: rel[y, x] (index inside the tile of image pixel y, x), inv[rel] = y * 512 + x,
  cov_rel[Y, X] (NSIDE-4096 cell of the 4 x 4 image block Y, X), from the WCS of two tiles.
- sweeps.json: the sweep files (north first); the shard id of a file is its position.
- desi_prep.npy: DESI DR1 redshifts, one row per TARGETID (ZCAT_PRIMARY, OBJTYPE == TGT), with
  the membership of the LSS clustering catalogues, sorted by the full-resolution pixel P_OWN.
"""
import json
import os
import time

import fitsio
import numpy as np

from . import config as C
from . import geometry as G
from .parallel import log


def _codes(arr, table, other):
    s = np.char.strip(np.asarray(arr).astype(str))
    u, inv = np.unique(s, return_inverse=True)
    return np.array([table.get(x, other) for x in u], np.uint8)[inv], {x: int((s == x).sum()) for x in u}


def make_layout(version):
    out = os.path.join(C.work_dir(version), "layout.npz")
    used, rels = [], []
    for i in (1000, 5000, 7000, 3000, 9000, 11000, 2000):
        try:
            rels.append(G.tile_layout(i))
            used.append(i)
        except ValueError as e:
            log("layout:", e)
        if len(rels) == 2:
            break
    assert len(rels) == 2 and np.array_equal(rels[0], rels[1]), "layout differs between tiles"
    inv, cov_rel = G.layout_products(rels[0])
    np.savez(out, rel=rels[0], inv=inv, cov_rel=cov_rel, tiles_used=np.array(used))
    log(f"layout from tiles {used}; rel[0,0]={rels[0][0, 0]} rel[0,511]={rels[0][0, 511]} "
        f"rel[511,0]={rels[0][511, 0]} rel[511,511]={rels[0][511, 511]}")


def make_sweep_list(version):
    s = C.sweep_list()
    with open(os.path.join(C.work_dir(version), "sweeps.json"), "w") as f:
        json.dump(s, f, indent=0)
    log(f"{len(s)} sweep files ({sum(r == 'north' for _, r in s)} north)")


def make_desi(version):
    t0 = time.time()
    z = fitsio.read(C.ZALL, columns=C.ZALL_READ, ext=1)
    n_all = len(z)
    obj = np.char.strip(z["OBJTYPE"].astype(str))
    z = z[z["ZCAT_PRIMARY"] & (obj == "TGT")]
    log(f"zall: {n_all} rows, {len(z)} primary targets, read in {time.time() - t0:.0f} s")
    assert len(np.unique(z["TARGETID"])) == len(z), "TARGETID not unique among primary rows"
    dt = np.dtype(C.DESI_COLUMNS + C.DESI_WORK_EXTRA)
    d = np.zeros(len(z), dt)
    for c in ("TARGETID", "TARGET_RA", "TARGET_DEC", "Z", "ZERR", "ZWARN", "DELTACHI2", "COADD_FIBERSTATUS",
              "ZCAT_NSPEC", "DESI_TARGET", "BGS_TARGET", "MWS_TARGET", "SCND_TARGET", "SV1_DESI_TARGET",
              "SV3_DESI_TARGET"):
        d[c] = z[c]
    d["DR9_RELEASE"], d["DR9_BRICKID"], d["DR9_OBJID"] = z["RELEASE"], z["BRICKID"], z["BRICK_OBJID"]
    stats = {"zall_rows": int(n_all), "primary_targets": int(len(z))}
    d["SPECTYPE"], stats["SPECTYPE"] = _codes(z["SPECTYPE"], C.SPECTYPE_CODES, 255)
    d["SURVEY"], stats["SURVEY"] = _codes(z["SURVEY"], C.DESI_SURVEY_CODES, 255)
    d["PROGRAM"], stats["PROGRAM"] = _codes(z["PROGRAM"], C.DESI_PROGRAM_CODES, 255)
    del z
    order = np.argsort(d["TARGETID"])
    tid = d["TARGETID"][order]
    d["Z_LSS"] = np.nan
    stats["clustering"] = {}
    for j, t in enumerate(C.TRACERS):
        n_in, n_miss = 0, 0
        for cap in ("NGC", "SGC"):
            c = fitsio.read(os.path.join(C.LSS_DIR, f"{t}_{cap}_clustering.dat.fits"), columns=["TARGETID", "Z", "WEIGHT"])
            k = np.clip(np.searchsorted(tid, c["TARGETID"]), 0, len(tid) - 1)
            ok = tid[k] == c["TARGETID"]
            rows = order[k[ok]]
            d["CLUSTERING"][rows] |= np.uint8(1 << j)
            d["Z_LSS"][rows] = c["Z"][ok]
            d[f"WEIGHT_{t}"][rows] = c["WEIGHT"][ok]
            n_in += int(ok.sum())
            n_miss += int((~ok).sum())
        stats["clustering"][t] = {"in_table": n_in, "not_in_zall_primary": n_miss}
        log(f"clustering {t}: {n_in} objects, {n_miss} not found among primary targets")
    d["P_OWN"] = G.radec_to_p(d["TARGET_RA"], d["TARGET_DEC"])
    d["MATCH_DIST"] = np.nan
    d["LS_ROW"] = -1
    d["LS_SHARD"] = -1
    d["LS_SHARDROW"] = -1
    d = d[np.argsort(d["P_OWN"], kind="stable")]
    np.save(os.path.join(C.work_dir(version), "desi_prep.npy"), d)
    with open(os.path.join(C.work_dir(version), "desi_prep.json"), "w") as f:
        json.dump(stats, f, indent=1)
    log(f"DESI table: {len(d)} rows, {time.time() - t0:.0f} s")


def run(version, what=("layout", "sweeps", "desi")):
    os.makedirs(C.work_dir(version), exist_ok=True)
    if "layout" in what:
        make_layout(version)
    if "sweeps" in what:
        make_sweep_list(version)
    if "desi" in what:
        make_desi(version)
