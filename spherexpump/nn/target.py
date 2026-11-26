"""Stage nn-target: the blocks (NSIDE-2048 pixels) of the training set, the split into train /
validation / test, and the target maps of a DESI clustering tracer in Gaussian redshift windows.

Target of a window: t = (D - R) / Rbar per block, D = sum of WEIGHT * W(z) over the galaxies,
R = alpha * the same sum over the randoms (alpha per cap), Rbar = mean of R over the blocks.
The selection seen by the galaxies is c = R / Rbar, taken from R at NSIDE 512."""
import json
import os

import fitsio
import healpy as hp
import numpy as np

from .. import config as C
from ..parallel import log, pool_imap
from . import common as N

SPLIT_NAMES = ["train", "val", "test"]


def window(z, z0, sig=N.SIGMA_Z):
    return np.exp(-0.5 * ((z - z0) / sig) ** 2)


def _read(args):
    path, z0s, is_data, sigma = args
    d = fitsio.read(path, columns=["RA", "DEC", "Z", "WEIGHT"])
    p = hp.ang2pix(N.NSIDE_MAP, d["RA"], d["DEC"], nest=True, lonlat=True)
    u, inv = np.unique(p, return_inverse=True)
    w = d["WEIGHT"].astype(np.float64)
    out = {"pix": u, "w": np.bincount(inv, w, len(u)), "n": len(d), "is_data": is_data}
    for z0 in z0s:
        ww = w * window(d["Z"], z0, sigma)
        out[f"s{z0}"] = np.bincount(inv, ww, len(u))
        if is_data:
            out[f"q{z0}"] = np.bincount(inv, ww ** 2, len(u))
    return out


def lmax_of(z0):
    from astropy.cosmology import Planck18
    chi = Planck18.comoving_distance(z0).value * Planck18.h      # Mpc / h
    return int(N.KMAX * chi), chi


def make_split(b, seed=1, f_test=0.2, f_val=0.1):
    """Random NSIDE-8 cells to test until it has f_test of the blocks, then to validation."""
    cell = (b >> N.CELL_SHIFT).astype(np.int32)
    u, cnt = np.unique(cell, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(u))
    cs = np.cumsum(cnt[order]) / cnt.sum()
    code = np.zeros(len(u), np.uint8)
    code[order[cs <= f_test]] = 2
    code[order[(cs > f_test) & (cs <= f_test + f_val)]] = 1
    return cell, code[np.searchsorted(u, cell)]


def run(name, tracer, z0s, nproc, sigma=N.SIGMA_Z, tag=""):
    """`tag` is appended to the file name (target_<ztag><tag>.npz): a second window at the same z0,
    e.g. the off-target windows of train.py --off, does not overwrite the first.
    The first call for a set defines its blocks and split from the randoms of `tracer`.
    Later calls (other windows, other tracers) keep them: the target of another tracer is
    then defined on the same blocks, with completeness 0 where that tracer has no randoms."""
    out = N.root(name)
    os.makedirs(out, exist_ok=True)
    npix = hp.nside2npix(N.NSIDE_MAP)
    rall = np.zeros(npix)
    D = {z: np.zeros(npix) for z in z0s}
    D2 = {z: np.zeros(npix) for z in z0s}
    R = {z: np.zeros(npix) for z in z0s}
    meta = {"tracer": tracer, "sigma_z": sigma, "caps": {}}
    for cap in ("NGC", "SGC"):
        jobs = [(os.path.join(C.LSS_DIR, f"{tracer}_{cap}_clustering.dat.fits"), z0s, True, sigma)]
        jobs += [(os.path.join(C.LSS_DIR, f"{tracer}_{cap}_{i}_clustering.ran.fits"), z0s, False, sigma) for i in range(N.NRAN)]
        rcap = {z: np.zeros(npix) for z in z0s}
        dsum, nd, nr = {z: 0.0 for z in z0s}, 0, 0
        for res in pool_imap(_read, jobs, min(nproc, len(jobs)), f"target {cap}"):
            p = res["pix"]
            if res["is_data"]:
                nd = res["n"]
                for z in z0s:
                    D[z][p] += res[f"s{z}"]
                    D2[z][p] += res[f"q{z}"]
                    dsum[z] = res[f"s{z}"].sum()
            else:
                nr += res["n"]
                rall[p] += res["w"]
                for z in z0s:
                    rcap[z][p] += res[f"s{z}"]
        alpha = {z: dsum[z] / rcap[z].sum() for z in z0s}
        for z in z0s:
            R[z] += alpha[z] * rcap[z]
        meta["caps"][cap] = {"n_data": int(nd), "n_random": int(nr), "alpha": {str(z): alpha[z] for z in z0s}}
        log(f"{cap}: {nd} galaxies, {nr} randoms, alpha {alpha}")

    fb, fj = os.path.join(out, "blocks.npz"), os.path.join(out, "target.json")
    area = hp.nside2pixarea(N.NSIDE_MAP, degrees=True)
    if os.path.exists(fb):                                  # the set exists: its blocks and split stay
        b = np.load(fb)["b"]
        old = json.load(open(fj))
        cover = float((rall[b] > 0).mean())
        log(f"blocks of the existing set ({old['tracer']}): {len(b)}; {tracer} randoms on {cover:.4f} of them, "
            f"{rall[b].sum() / rall.sum():.4f} of the {tracer} randoms inside the set")
        caps, meta = meta["caps"], old
        meta.setdefault("tracers", {})[tracer] = {"caps": caps, "cover_frac": cover}
    else:
        b = np.flatnonzero(rall > 0).astype(np.int64)          # NESTED, sorted: contiguous per tile
        cell, split = make_split(b)
        tile = (b >> N.BLK_TILE_SHIFT).astype(np.int32)
        tiles, start, nb = np.unique(tile, return_index=True, return_counts=True)
        np.savez(fb, b=b, ring=hp.nest2ring(N.NSIDE_MAP, b), cell=cell, split=split,
                 tiles=tiles, tile_start=start, tile_nb=nb, rall=rall[b].astype(np.float32))
        meta.update(n_blocks=int(len(b)), area_deg2=len(b) * area, n_tiles=int(len(tiles)),
                    split_frac={s: float((split == i).mean()) for i, s in enumerate(SPLIT_NAMES)},
                    n_cells={s: int(len(np.unique(cell[split == i]))) for i, s in enumerate(SPLIT_NAMES)})
        log(f"{len(b)} blocks, {len(b) * area:.0f} deg2, {len(tiles)} tiles, split {meta['split_frac']}")

    for z in z0s:
        r = R[z][b]
        rbar = r.mean()
        r512 = np.bincount(b >> 4, r, hp.nside2npix(512))[b >> 4] / 16.0     # mean over the 16 children
        lmax, chi = lmax_of(z)
        wsum = D[z][b].sum()
        info = dict(z0=z, sigma_z=sigma, tracer=tracer, lmax=lmax, lmin=N.LMIN, chi_mpc_h=chi, rbar=rbar,
                    n_eff=float(wsum ** 2 / D2[z][b].sum()), sum_w=float(wsum))
        np.savez(os.path.join(out, f"target_{N.ztag(z)}{tag}.npz"), t=((D[z][b] - r) / rbar).astype(np.float32),
                 comp=(r512 / rbar).astype(np.float32), nvar=(D2[z][b] / rbar ** 2).astype(np.float32),
                 D=D[z][b].astype(np.float32), R=r.astype(np.float32), info=json.dumps(info))
        meta[N.ztag(z) + tag] = info
        log(f"z0 {z}: lmax {lmax}, N_eff {info['n_eff']:.0f} ({info['n_eff'] / (len(b) * area):.1f} per deg2)")
    json.dump(meta, open(fj, "w"), indent=1)
