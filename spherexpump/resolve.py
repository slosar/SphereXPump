"""Stage 'resolve': combine the pass-1 side files.

- tile_shards.npz: for every tile, the (shard, first row, count) pieces that hold its sources.
- DESI match: every DESI object takes its nearest DR11 candidate over all sweep files (so pairs
  split by a sweep or tile boundary are kept); a DR11 source claimed by several DESI objects keeps
  the closest one (the others get MATCH_STATUS 2). Matches beyond MATCH_ARCSEC are dropped.
- desi_filed.npy: the DESI table with LS_SHARD, LS_SHARDROW, MATCH_*, and P_FILE (the pixel of the
  matched DR11 source, or P_OWN), sorted by P_FILE; desi_tile_start.npy indexes it by tile.
- resolve.json: diagnostics (duplicate bricks, extinction coefficients, photo-z SURVEY codes,
  matched fractions per tracer, distance quantiles)."""
import json
import os

import numpy as np

from . import config as C
from .parallel import log


def run(version):
    w = C.work_dir(version)
    with open(os.path.join(w, "sweeps.json")) as f:
        sweeps = json.load(f)
    pieces, cands, info = [], [], {}
    bricks = {r: [] for r in C.REGIONS}
    n_file = n_kept = 0
    missing = []
    for sid, (path, region) in enumerate(sweeps):
        mp = os.path.join(w, "shards", f"{sid:04d}_meta.npz")
        if not os.path.exists(mp):
            missing.append(sid)
            continue
        m = np.load(mp)
        pieces.append(np.stack([m["tiles"], np.full(len(m["tiles"]), sid), m["starts"], m["counts"]], 1))
        cands.append((np.full(len(m["cand_desi"]), sid, np.int32), m["cand_desi"], m["cand_row"], m["cand_dist"], m["cand_p"]))
        bricks[region].append(m["brickids"])
        n_file += int(m["n_file"])
        n_kept += int(m["n_kept"])
        info[sid] = json.loads(str(m["info"]))
    if missing:
        log(f"WARNING: {len(missing)} shards missing (first {missing[:10]}); continuing with the others")
    pieces = np.concatenate(pieces).astype(np.int64)
    pieces = pieces[np.lexsort((pieces[:, 1], pieces[:, 0]))]
    np.savez(os.path.join(w, "tile_shards.npz"), pieces=pieces)
    tiles = np.unique(pieces[:, 0])
    log(f"{len(info)} shards, {n_file} sweep rows, {n_kept} kept after the region cut, {len(tiles)} tiles")

    diag = {"n_shards": len(info), "missing_shards": missing, "n_sweep_rows": n_file, "n_kept": n_kept,
            "n_tiles": int(len(tiles))}
    # bricks on the edge of a sweep box are split over two files (informational; duplicate
    # objects are counted per tile in stage 'tiles', attribute n_dup)
    for r in C.REGIONS:
        if bricks[r]:
            b = np.concatenate(bricks[r])
            diag[f"bricks_in_several_files_{r}"] = int(len(b) - len(np.unique(b)))
    # extinction coefficients per region and band: min and max over files of the per-file min/max
    ext = {}
    for sid, I in info.items():
        for b, (lo, med, hi) in I["ext"].items():
            e = ext.setdefault(I["region"], {}).setdefault(b, [np.inf, [], -np.inf])
            e[0], e[2] = min(e[0], lo), max(e[2], hi)
            e[1].append(med)
    diag["ext_coeff"] = {r: {b: [v[0], float(np.median(v[1])), v[2]] for b, v in E.items()} for r, E in ext.items()}
    surveys = {}
    for I in info.values():
        surveys.update(I["surveys"])
    diag["photoz_survey_bitmask"] = surveys
    diag["t_read_total_s"] = float(sum(I["t_read"] for I in info.values()))

    # ---- DESI match
    desi = np.load(os.path.join(w, "desi_prep.npy"))
    sid, di, row, dist, ps = [np.concatenate([c[k] for c in cands]) for k in range(5)]
    diag["n_candidates"] = int(len(di))
    o = np.lexsort((dist, di))
    sid, di, row, dist, ps = sid[o], di[o], row[o], dist[o], ps[o]
    first = np.r_[True, di[1:] != di[:-1]]
    sid, di, row, dist, ps = sid[first], di[first], row[first], dist[first], ps[first]
    desi["MATCH_DIST"][di] = dist          # nearest DR11 source within MATCH_CAND_ARCSEC, any status
    near = dist <= C.MATCH_ARCSEC
    sid, di, row, dist, ps = sid[near], di[near], row[near], dist[near], ps[near]
    key = (sid.astype(np.int64) << 32) | row.astype(np.int64)
    o = np.lexsort((dist, key))
    win = np.zeros(len(key), bool)
    win[o[np.r_[True, key[o][1:] != key[o][:-1]]]] = True
    desi["MATCH_STATUS"][di[~win]] = 2
    m = di[win]
    desi["MATCH_STATUS"][m] = 1
    desi["LS_SHARD"][m], desi["LS_SHARDROW"][m] = sid[win], row[win]
    desi["P_FILE"] = desi["P_OWN"]
    desi["P_FILE"][m] = ps[win]
    desi = desi[np.argsort(desi["P_FILE"], kind="stable")]
    tile_of = desi["P_FILE"] >> C.TILE_SHIFT
    start = np.searchsorted(tile_of, np.arange(C.NTILE + 1)).astype(np.int64)
    np.save(os.path.join(w, "desi_filed.npy"), desi)
    np.save(os.path.join(w, "desi_tile_start.npy"), start)

    st = desi["MATCH_STATUS"]
    in_tiles = np.isin(tile_of, tiles)
    diag["desi"] = {"n": int(len(desi)), "matched": int((st == 1).sum()), "status2": int((st == 2).sum()),
                    "unmatched": int((st == 0).sum()), "in_product_tiles": int(in_tiles.sum()),
                    "unmatched_in_product_tiles": int(((st == 0) & in_tiles).sum()),
                    "cross_tile_matches": int(((st == 1) & ((desi["P_OWN"] >> C.TILE_SHIFT) != tile_of)).sum())}
    md = desi["MATCH_DIST"][st == 1]
    diag["desi"]["match_dist_quantiles_arcsec"] = {q: float(np.quantile(md, q)) for q in (0.5, 0.9, 0.99, 0.999)} if len(md) else {}
    per = {}
    for j, t in enumerate(C.TRACERS):
        s = (desi["CLUSTERING"] & (1 << j)) > 0
        s_in = s & in_tiles
        per[t] = {"n": int(s.sum()), "n_in_product_tiles": int(s_in.sum()),
                  "matched_frac_in_tiles": float((st[s_in] == 1).mean()) if s_in.any() else None}
    good = (desi["ZWARN"] == 0) & in_tiles
    for name, code in C.SPECTYPE_CODES.items():
        s = good & (desi["SPECTYPE"] == code)
        per[f"ZWARN0_{name}"] = {"n": int(s.sum()), "matched_frac_in_tiles": float((st[s] == 1).mean()) if s.any() else None}
    diag["desi"]["per_class"] = per
    with open(os.path.join(w, "resolve.json"), "w") as f:
        json.dump(diag, f, indent=1)
    log(json.dumps(diag["desi"], indent=1))
