"""Anomalous patches of the SPHEREx cubes, from SPHEREx data alone (docs/NN.md).

The surroundings of very bright objects (IRC+10216, planets, bright giants) carry scattered light,
diffraction spikes and ghosts over a square degree. A network evaluated there extrapolates. This
module lists such places without any external catalogue.

  scan   per-block flux scatter of every tile with data (the `rms` of nn-cache: rms over the
         8 x 8 pixels and the good channels of (I - background) / sigma_channel, clipped at
         +-10; pixels without data count as 0), with the valid and OUTLIER fractions.
         One part file per task.
  list   per NSIDE-64 pixel (a quarter of a tile image, 0.84 deg2): the median scatter over the
         blocks with valid fraction >= 0.5, divided by the median of that quantity over the pixels
         within `--radius` degrees. The reference follows the stellar density, which sets the
         scatter of ordinary sky, without a star catalogue. Pixels with ratio > `--thr` are bad.

Outputs in <root>/patches/: block_stat.npy [NTILE, 3, 4096] (NESTED block order inside the tile;
NaN where there is no tile), pixels.npz (all NSIDE-64 pixels), bad_patches.csv (the list),
bad_mask_nside64.npy (bool, NESTED), summary.json (areas)."""
import argparse
import glob
import json
import os

import numpy as np

from .. import config as C
from ..geometry import load_layout, tile_path
from . import common as N

_G = {}
NSIDE_PATCH = 64
PATCH_SHIFT = 10          # block inside the tile >> 10 = quarter of the tile
MIN_BLOCKS = 256          # blocks with data needed in a pixel (a quarter of it)
MIN_REF = 8               # pixels needed for the local reference


def out_dir(name):
    return os.path.join(N.root(name), "patches")


def _scan_tile(tile):
    from .cache import _blocks, _load
    if not os.path.exists(tile_path(tile)):
        return tile, None
    d, nh, valid, outl = _load(tile)
    rows, good = _G["blk_inv"], _G["good"]
    f = np.where(valid, d / _G["sigma"][:, None, None], 0.0)
    f = _blocks(np.clip(f, -3e4, 3e4).astype(np.float16))[rows][..., good]        # as stored by nn-cache
    v = _blocks(valid)[rows][..., good]
    o = _blocks(valid & outl)[rows][..., good]
    rms = np.sqrt((f.astype(np.float32).clip(-10, 10) ** 2).mean((1, 2, 3)))
    return tile, np.stack([rms, v.mean((1, 2, 3)), o.mean((1, 2, 3))]).astype(np.float32)


def scan(name, nproc):
    from ..parallel import log, my_items, pool_imap, rank_size
    root, out = N.root(name), out_dir(name)
    os.makedirs(out, exist_ok=True)
    rank, size = rank_size()
    part = os.path.join(out, f"part_{rank:03d}_of_{size:03d}.npz")
    if os.path.exists(part):
        return
    rel, _, _ = load_layout(N.PRODUCT)
    q = (rel >> 6).reshape(64, 8, 64, 8)
    blk_inv = np.empty(4096, np.int64)
    blk_inv[q[:, 0, :, 0].ravel()] = np.arange(4096)        # NESTED block inside the tile -> image block Y * 64 + X
    good = np.ones(N.NCHAN, bool)
    good[N.BAD_CHANNELS] = False
    sigma = np.load(os.path.join(root, "sigma.npz"))["sigma"].astype(np.float32)
    sigma[~(np.isfinite(sigma) & (sigma > 0))] = np.inf
    _G.update(blk_inv=blk_inv, good=good, sigma=sigma)
    from . import cache
    cache.use_set(name)                                      # the flag mask of the set, before the pool is made
    tiles = my_items(list(range(C.NTILE)))
    done, stat = [], []
    for tile, s in pool_imap(_scan_tile, tiles, nproc, "patches"):
        if s is not None:
            done.append(tile)
            stat.append(s)
    np.savez(part + ".tmp.npz", tiles=np.array(done), stat=np.array(stat))
    os.replace(part + ".tmp.npz", part)
    log(f"{len(done)} of {len(tiles)} tiles have data")


def pixel_stat(stat):
    """[NTILE, 3, 4096] -> per NSIDE-64 pixel: blocks with data, median scatter, mean OUTLIER fraction."""
    rms, valid, outl = stat[:, 0].reshape(-1, 1024), stat[:, 1].reshape(-1, 1024), stat[:, 2].reshape(-1, 1024)
    ok = valid >= 0.5                                         # NaN (no tile) compares False
    n = ok.sum(1)
    x = np.sort(np.where(ok, rms, np.inf), axis=1)
    med = x[np.arange(len(x)), np.minimum(n // 2, 1023)]
    med[n < MIN_BLOCKS] = np.nan
    return n, med, np.where(ok, outl, 0).sum(1) / np.maximum(n, 1)


def local_ratio(med, radius):
    """Median scatter of each pixel over the median of the pixels within `radius` degrees."""
    import healpy as hp
    ref, nref = np.full(len(med), np.nan), np.zeros(len(med), np.int32)
    have = np.flatnonzero(np.isfinite(med))
    vec = np.array(hp.pix2vec(NSIDE_PATCH, have, nest=True)).T
    for p, v in zip(have, vec):
        m = med[hp.query_disc(NSIDE_PATCH, v, np.radians(radius), nest=True)]
        m = m[np.isfinite(m)]
        nref[p] = len(m)
        if len(m) >= MIN_REF:
            ref[p] = np.median(m)
    return med / ref, ref, nref


def groups(bad):
    """Label connected sets (8 neighbours) of bad NSIDE-64 pixels."""
    import healpy as hp
    lab = {int(p): int(p) for p in bad}

    def find(p):
        while lab[p] != p:
            lab[p] = lab[lab[p]]
            p = lab[p]
        return p
    for p in lab:
        for q in hp.get_all_neighbours(NSIDE_PATCH, p, nest=True):
            if int(q) in lab:
                lab[find(int(q))] = find(p)
    return np.array([find(int(p)) for p in bad])


def make_list(name, thr, radius):
    import healpy as hp

    from ..parallel import log
    root, out = N.root(name), out_dir(name)
    fstat = os.path.join(out, "block_stat.npy")
    if not os.path.exists(fstat):
        stat = np.full((C.NTILE, 3, 4096), np.nan, np.float32)
        nt = 0
        for p in sorted(glob.glob(os.path.join(out, "part_*.npz"))):
            d = np.load(p)
            if len(d["tiles"]):
                stat[d["tiles"]] = d["stat"]
                nt += len(d["tiles"])
        np.save(fstat, stat)
        log(f"{nt} of {C.NTILE} tiles have data")
    stat = np.load(fstat)
    B = np.load(os.path.join(root, "blocks.npz"))
    b, split = B["b"], B["split"]
    old = np.load(os.path.join(root, "rms.npy"))
    new = stat[b >> 12, 0, b & 4095]
    log(f"training set: scatter equals rms.npy to {np.nanmax(np.abs(new - old)):.2e} on {len(b)} blocks "
        f"({int((~np.isfinite(new)).sum())} missing)")

    n, med, outl = pixel_stat(stat)
    ratio, ref, nref = local_ratio(med, radius)
    pix = np.arange(len(med))
    ra, dec = hp.pix2ang(NSIDE_PATCH, pix, nest=True, lonlat=True)
    gl, gb = hp.Rotator(coord=["C", "G"])(ra, dec, lonlat=True)
    gl = gl % 360
    have = np.isfinite(ratio)
    x = ratio[have]
    sig = 1.4826 * np.median(np.abs(x - np.median(x)))
    bad = have & (ratio > thr)
    mask = np.zeros(len(med), bool)
    mask[bad] = True
    np.save(os.path.join(out, "bad_mask_nside64.npy"), mask)

    # the training set: blocks per NSIDE-64 pixel and split
    okb = np.load(os.path.join(root, "baux.npy"))[:, 1] >= 0.5
    nset = np.array([np.bincount(b[okb & (split == s)] >> PATCH_SHIFT, minlength=len(med)) for s in range(3)])
    kmask = np.load(os.path.join(root, "sky", "kmask.npy")).reshape(len(med), -1)
    val = stat[:, 1].reshape(len(med), -1) >= 0.5
    nlens = (kmask & val).sum(1)                              # blocks used by the lensing cross-spectra
    nblk = val.sum(1)
    np.savez(os.path.join(out, "pixels.npz"), pix=pix, n=n, med=med, ref=ref, nref=nref, ratio=ratio, outlier=outl,
             ra=ra, dec=dec, l=gl, b=gb, bad=mask, nset=nset, nlens=nlens)

    ablk = 4 * np.pi * (180 / np.pi) ** 2 / (12 * N.NSIDE_MAP ** 2)        # deg2 per block
    apix = 1024 * ablk
    hi = np.abs(gb) >= 20
    summ = dict(thr=thr, radius=radius, n_pixels_with_data=int(have.sum()), area_with_data_deg2=float(nblk.sum() * ablk),
                ratio_robust_sigma=float(sig), ratio_robust_sigma_b20=float(1.4826 * np.median(np.abs(ratio[have & hi] - np.median(ratio[have & hi])))),
                n_below_inverse_thr=int((x < 1 / thr).sum()), pixel_area_deg2=float(apix), thresholds={}, splits={})
    for t in (1.15, 1.2, 1.25, 1.3, 1.5, 2.0):
        k = have & (ratio > t)
        summ["thresholds"][str(t)] = dict(
            pixels=int(k.sum()), area_deg2=float(nblk[k].sum() * ablk), frac_of_data=float(nblk[k].sum() / nblk.sum()),
            pixels_b20=int((k & hi).sum()), area_b20_deg2=float(nblk[k & hi].sum() * ablk), frac_b20=float(nblk[k & hi].sum() / nblk[hi].sum()),
            below_inverse=int((have & (ratio < 1 / t)).sum()), below_inverse_b20=int((have & hi & (ratio < 1 / t)).sum()),
            training_set_deg2=float(nset[:, k].sum() * ablk), training_set_frac=float(nset[:, k].sum() / nset.sum()),
            lensing_deg2=float(nlens[k].sum() * ablk), lensing_frac=float(nlens[k].sum() / nlens.sum()))
    for s, nm in enumerate(("train", "val", "test")):
        summ["splits"][nm] = dict(blocks=int(nset[s].sum()), area_deg2=float(nset[s].sum() * ablk), masked_deg2=float(nset[s, bad].sum() * ablk),
                                  masked_frac=float(nset[s, bad].sum() / nset[s].sum()), pixels=int((bad & (nset[s] > 0)).sum()))

    g = groups(pix[bad])
    order = np.argsort(-ratio[bad])
    ug, gi = np.unique(g, return_inverse=True)
    gmax = np.array([ratio[bad][gi == i].max() for i in range(len(ug))])
    rank = np.empty(len(ug), int)
    rank[np.argsort(-gmax)] = np.arange(1, len(ug) + 1)      # group 1 = the largest excess
    summ["n_bad"], summ["n_groups"] = int(bad.sum()), int(len(ug))
    summ["n_groups_b20"] = int(len(np.unique(gi[np.abs(gb[bad]) >= 20])))
    with open(os.path.join(out, "bad_patches.csv"), "w") as f:
        f.write("group,pix64_nest,ra,dec,l,b,ratio,scatter,reference,blocks,outlier_frac,train_blocks,val_blocks,test_blocks,cell8\n")
        for j in sorted(range(int(bad.sum())), key=lambda j: (rank[gi[j]], -ratio[bad][j])):
            p = pix[bad][j]
            f.write(f"{rank[gi[j]]},{p},{ra[p]:.3f},{dec[p]:.3f},{gl[p]:.3f},{gb[p]:.3f},{ratio[p]:.3f},{med[p]:.3f},{ref[p]:.3f},{n[p]},"
                    f"{outl[p]:.4f},{nset[0, p]},{nset[1, p]},{nset[2, p]},{p >> 6}\n")
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    log(json.dumps(summ, indent=1))
    log(f"largest: {[(int(pix[bad][j]), round(float(ratio[bad][j]), 2)) for j in order[:12]]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["scan", "list"])
    ap.add_argument("--name", default="lrg")
    ap.add_argument("--nproc", type=int, default=100)
    ap.add_argument("--thr", type=float, default=1.2, help="bad: median scatter above thr x the local reference")
    ap.add_argument("--radius", type=float, default=4.0, help="degrees; pixels within it give the reference")
    a = ap.parse_args()
    if a.stage == "scan":
        scan(a.name, a.nproc)
    else:
        make_list(a.name, a.thr, a.radius)


if __name__ == "__main__":
    main()
