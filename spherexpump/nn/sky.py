"""Trained networks applied to the SPHEREx sky outside the training set (docs/NN.md):

    python -m spherexpump.nn.sky prep    --name lrg                       # CPU: lensing map and mask, tiles, stars
    srun -n 32 ... python -m spherexpump.nn.sky apply --name lrg --z0 0.5 --runs cnn,cnn_flag   # one rank per GPU
    python -m spherexpump.nn.sky collect --name lrg --z0 0.5 --runs cnn,cnn_flag

prep     sky/kappa_alm.npy   Planck PR4 lensing a_lm rotated to equatorial, l <= 1024
         sky/kmask.npy       PR4 lensing mask > 0.9 on NSIDE 2048, NESTED, equatorial
         sky/tiles.npy       the tiles with any pixel inside that mask
         sky/star_map_nside128.npy   Gaia DR3 sources with 12 < G < 20 per deg2 (the training used
                             the same count from the Gaia columns of the Legacy Surveys product,
                             which exists only inside the Legacy Surveys area)
apply    every block (NSIDE-2048 pixel) of every such tile through the same preparation as
         nn-cache (background, noise scaling) and through the networks; nothing is cached.
         Blocks of the training set get the stellar density they were trained with.
         One file per rank, sky/part_<ztag>_<tag>_<rank>_of_<ranks>.npz; <tag> is --tag or, without
         it, made from the list of runs, so parts of another list of runs are never taken over.
collect  sky/map_<ztag>_<run>.npy, sky/valid.npy, sky/nhits.npy: full-sky NESTED NSIDE-2048
         arrays (NaN where not computed), and the comparison with the maps of the training."""
import argparse
import glob
import hashlib
import json
import os

import numpy as np

from .. import config as C
from . import common as N

GAIA_DIR = f"{C.CFS}/cosmo/data/gaia/dr3/healpix"          # healpix-NNNNN.fits: NSIDE 32, NESTED, equatorial
KAPPA_DIR = f"{C.CFS}/cmb/data/planck2020/PR4_lensing"
LMAX_KAPPA = 1024
_G = {}


def sky_dir(name):
    return os.path.join(N.root(name), "sky")


def part_tag(runs, tag=""):
    return tag or hashlib.sha1(",".join(runs).encode()).hexdigest()[:8]


# ------------------------------------------------------------------ prep
def _gaia(tile):
    import fitsio
    import healpy as hp
    d = fitsio.read(os.path.join(GAIA_DIR, f"healpix-{tile:05d}.fits"), columns=["RA", "DEC", "PHOT_G_MEAN_MAG"])
    p32 = hp.ang2pix(32, d["RA"], d["DEC"], nest=True, lonlat=True)
    sel = (d["PHOT_G_MEAN_MAG"] > 12) & (d["PHOT_G_MEAN_MAG"] < 20) & (p32 == tile)
    p = hp.ang2pix(N.NSIDE_STAR, d["RA"][sel], d["DEC"][sel], nest=True, lonlat=True)
    return tile, np.bincount(p - 16 * tile, minlength=16)[:16], float((p32 == tile).mean())


def prep(name, nproc, union=False):
    import healpy as hp

    from ..parallel import log, pool_imap
    out = sky_dir(name)
    os.makedirs(out, exist_ok=True)
    npix = hp.nside2npix(N.NSIDE_MAP)
    if not union and not os.path.exists(os.path.join(out, "kmask.npy")):
        alm = np.asarray(hp.read_alm(os.path.join(KAPPA_DIR, "PR4_klm_dat_p.fits")), dtype=np.complex128)
        l, m = hp.Alm.getlm(LMAX_KAPPA)
        alm = alm[hp.Alm.getidx(hp.Alm.getlmax(alm.size), l, m)]
        alm[~np.isfinite(alm)] = 0                         # the PR4 file has a NaN monopole
        alm[l < 2] = 0
        hp.Rotator(coord=["G", "C"]).rotate_alm(alm, lmax=LMAX_KAPPA, inplace=True)
        np.save(os.path.join(out, "kappa_alm.npy"), alm)
        mask = hp.read_map(os.path.join(KAPPA_DIR, "mask.fits.gz"))
        rot = hp.Rotator(coord=["C", "G"])
        kmask = np.zeros(npix, bool)
        for lo in range(0, npix, 1 << 22):
            p = np.arange(lo, min(lo + (1 << 22), npix))
            th, ph = rot(*hp.pix2ang(N.NSIDE_MAP, p, nest=True))
            kmask[p] = hp.get_interp_val(mask, th, ph) > 0.9
        np.save(os.path.join(out, "kmask.npy"), kmask)
        log(f"lensing mask: {kmask.mean():.4f} of the sky")
    if union:                                               # ACT DR6 or Planck PR4, the masks prepared by kappa.py
        from . import kappa as KP
        kmask = np.zeros(npix, bool)
        for src in ("act_dr6", "planck_pr4"):
            kmask |= np.load(os.path.join(KP.kdir(src), "mask.npy")) > KP.MASK_THR[src]
        np.save(os.path.join(out, "kmask_union.npy"), kmask)
        log(f"union of the ACT and Planck lensing masks: {kmask.mean():.4f} of the sky")
    else:
        kmask = np.load(os.path.join(out, "kmask.npy"))
    tiles = np.flatnonzero(kmask.reshape(C.NTILE, -1).any(1))
    from ..geometry import tile_path
    have = np.array([os.path.exists(tile_path(int(t))) for t in tiles])
    tiles = tiles[have]
    np.save(os.path.join(out, "tiles.npy"), tiles)
    log(f"{len(tiles)} of {C.NTILE} tiles have pixels inside the lensing mask and a SPHEREx cube ({int((~have).sum())} without a cube)")
    if not os.path.exists(os.path.join(out, "star_map_nside128.npy")):
        need = np.unique(np.concatenate([tiles, hp.get_all_neighbours(32, tiles, nest=True).ravel()]))
        need = need[need >= 0].tolist()
        star = np.zeros(hp.nside2npix(N.NSIDE_STAR))
        inside = []
        for tile, cnt, f in pool_imap(_gaia, need, nproc, "gaia"):
            star[tile * 16:(tile + 1) * 16] = cnt
            inside.append(f)
        star /= hp.nside2pixarea(N.NSIDE_STAR, degrees=True)
        np.save(os.path.join(out, "star_map_nside128.npy"), star.astype(np.float32))
        old = np.load(os.path.join(N.root(name), "star_map_nside128.npy"))
        B = np.load(os.path.join(N.root(name), "blocks.npz"))
        th, ph = hp.pix2ang(N.NSIDE_MAP, B["b"][::16], nest=True)
        d = np.log10(np.maximum(hp.get_interp_val(star, th, ph, nest=True), 10.0)) - np.load(os.path.join(N.root(name), "stars.npy"))[::16]
        log(f"gaia: {len(need)} files, sources inside their own NSIDE-32 pixel {np.min(inside):.4f}; log10 density minus the "
            f"training input on the training blocks: percentiles 1/50/99 {np.round(np.percentile(d, [1, 50, 99]), 4)}, "
            f"NSIDE-128 cells of the old map {int((old > 0).sum())}")


# ------------------------------------------------------------------ apply
def _prep_tile(tile):
    """A whole tile in the form of nn-cache: blocks in NESTED order."""
    from .cache import _blocks, _load
    d, nh, valid, outl = _load(tile)
    rows, good = _G["blk_inv"], _G["good"]
    f = np.where(valid, d / _G["sigma"][:, None, None], 0.0)
    f = _blocks(np.clip(f, -3e4, 3e4).astype(np.float16))[rows]
    a = np.where(valid, np.minimum(nh, 63), 0).astype(np.uint8) | (np.where(valid & outl, 64, 0).astype(np.uint8))
    a = _blocks(a)[rows]
    stat = np.stack([((a[..., good] & 63) > 0).mean((1, 2, 3)), (a[..., good] & 63).mean((1, 2, 3), dtype=np.float64),
                     ((a[..., good] >> 6) & 1).mean((1, 2, 3)),
                     np.sqrt((f[..., good].astype(np.float32).clip(-10, 10) ** 2).mean((1, 2, 3)))]).astype(np.float32)   # as rms.npy of nn-cache
    return tile, f, a, stat


def model_names(z0s, runs):
    return [f"{N.ztag(z)}_{r}" for z in z0s for r in runs]


def apply(name, z0s, runs, nproc, tag=""):
    """All windows z0s and runs in one pass over the tiles (the preparation of a tile is the cost, not the networks)."""
    import healpy as hp
    import torch

    from ..geometry import load_layout
    import multiprocessing as mp

    from ..parallel import log, my_items, rank_size
    from . import cache
    from .model import LocalNet, local_sigma
    root, out = N.root(name), sky_dir(name)
    names = model_names(z0s, runs)
    rank, size = rank_size()
    part = os.path.join(out, f"part_{part_tag(names, tag)}_{rank:03d}_of_{size:03d}.npz")
    if os.path.exists(part):
        if [str(x) for x in np.load(part)["runs"]] != names:
            raise SystemExit(f"{part} holds other runs: use another --tag")
        return
    cache.use_set(name)                                      # the flag mask of the set, before the pool is made
    tiles = my_items(np.load(os.path.join(out, "tiles.npy")).tolist())
    rel, _, _ = load_layout(N.PRODUCT)
    q = (rel >> 6).reshape(64, 8, 64, 8)
    blk_inv = np.empty(4096, np.int64)
    blk_inv[q[:, 0, :, 0].ravel()] = np.arange(4096)        # NESTED block inside the tile -> image block Y * 64 + X
    good = np.ones(N.NCHAN, bool)
    good[N.BAD_CHANNELS] = False
    sg = np.load(os.path.join(root, "sigma.npz"))
    sigma = sg["sigma"].astype(np.float32)
    sigma[~(np.isfinite(sigma) & (sigma > 0))] = np.inf
    _G.update(blk_inv=blk_inv, good=good, sigma=sigma)
    pool = mp.get_context("fork").Pool(nproc)                # before the GPU is touched
    star = np.load(os.path.join(out, "star_map_nside128.npy")).astype(np.float64)
    B = np.load(os.path.join(root, "blocks.npz"))
    lo = dict(zip(B["tiles"].tolist(), B["tile_start"].tolist()))
    nbt = dict(zip(B["tiles"].tolist(), B["tile_nb"].tolist()))
    stars_set = np.load(os.path.join(root, "stars.npy"))

    dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % torch.cuda.device_count()}")
    torch.backends.cudnn.benchmark = True
    models = {}
    for r in names:
        d = os.path.join(root, "runs", r)
        cf = json.load(open(os.path.join(d, "config.json")))
        m = LocalNet(sg["wave"], cf["kind"], tuple(int(x) for x in cf["width"].split(",")), cf["nfeat"], cf["bwidth"],
                     bool(cf["conv2d"]), bool(cf.get("outlier", 1)),       # runs older than --outlier fed the bit
                     cf.get("block", "tree"), cf.get("fscale", 3.0),
                     tuple(float(x) for x in cf.get("own", "").split(",") if x),
                     tuple(float(x) for x in cf.get("chi2", "").split(",") if x)).to(dev)
        m.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location=dev))
        models[r] = (m.eval(), {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}[cf["amp"]], bool(cf.get("stars", 1)))

    res_m = np.full((len(names), len(tiles), 4096), np.nan, np.float32)
    res_s = np.zeros((len(tiles), 4, 4096), np.float32)
    done = []
    for tile, f, a, stat in pool.imap_unordered(_prep_tile, tiles):
        b = tile * 4096 + np.arange(4096)
        th, ph = hp.pix2ang(N.NSIDE_MAP, b, nest=True)
        st = np.log10(np.maximum(hp.get_interp_val(star, th, ph, nest=True), 10.0)).astype(np.float32)
        if tile in lo:                                       # blocks of the training set: the input they were trained with
            st[B["b"][lo[tile]:lo[tile] + nbt[tile]] & 4095] = stars_set[lo[tile]:lo[tile] + nbt[tile]]
        baux = torch.tensor(N.standardise_baux(np.column_stack([st, stat[0], stat[1], stat[2]])), device=dev)
        ft, at = torch.from_numpy(f).to(dev), torch.from_numpy(a).to(dev)
        sl = local_sigma(ft, at)[None].expand(4096, N.NCHAN)     # tile noise from all its blocks (training: its set blocks)
        i = len(done)
        with torch.no_grad():
            for k, r in enumerate(names):
                m, amp, stars = models[r]
                bx = baux
                if not stars:                                # trained with the stellar density input at zero
                    bx = baux.clone()
                    bx[:, 0] = 0.0
                with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                    res_m[k, i] = m(ft, at, bx, sl if m.kind != "linear" and m.spec.needs_sloc else None).float().cpu().numpy()
        res_s[i] = stat
        done.append(tile)
        if len(done) % 50 == 0:
            log(f"rank {rank}: {len(done)}/{len(tiles)} tiles")
    pool.close()
    np.savez(part + ".tmp.npz", tiles=np.array(done), m=res_m[:, :len(done)], stat=res_s[:len(done)], runs=np.array(names))
    os.replace(part + ".tmp.npz", part)
    log(f"rank {rank}: {len(done)} tiles")


def collect(name, z0s, runs, tag=""):
    import healpy as hp

    from ..parallel import log
    root, out = N.root(name), sky_dir(name)
    names = model_names(z0s, runs)
    npix = hp.nside2npix(N.NSIDE_MAP)
    parts = sorted(glob.glob(os.path.join(out, f"part_{part_tag(names, tag)}_*_of_*.npz")))
    sizes = {int(p[:-4].rsplit("_of_", 1)[1]) for p in parts}
    if len(sizes) != 1 or len(parts) != next(iter(sizes)):
        raise SystemExit(f"{len(parts)} part files, tag {part_tag(names, tag)}, written by jobs of {sorted(sizes)} ranks: incomplete or mixed")
    maps = {r: np.full(npix, np.nan, np.float32) for r in names}
    valid, nhits, rms = (np.zeros(npix, np.float32) for _ in range(3))
    nt = 0
    for p in parts:
        d = np.load(p)
        b = (d["tiles"][:, None] * 4096 + np.arange(4096)[None]).ravel()
        for k, r in enumerate([str(x) for x in d["runs"]]):
            if r in maps:
                maps[r][b] = d["m"][k].ravel()
        valid[b], nhits[b], rms[b] = d["stat"][:, 0].ravel(), d["stat"][:, 1].ravel(), d["stat"][:, 3].ravel()
        nt += len(d["tiles"])
    np.save(os.path.join(out, "valid.npy"), valid)
    np.save(os.path.join(out, "nhits.npy"), nhits)
    np.save(os.path.join(out, "rms.npy"), rms)
    B = np.load(os.path.join(root, "blocks.npz"))
    bv = np.load(os.path.join(root, "baux.npy"))[:, 1]
    rep = {"n_tiles": nt, "n_parts": len(parts), "runs": {}}
    for r in names:
        np.save(os.path.join(out, f"map_{r}.npy"), maps[r])
        old = np.load(os.path.join(root, "runs", r, "map.npy"))
        new = maps[r][B["b"]]
        ok = np.isfinite(new) & (bv >= 0.5)
        dif = new[ok] - old[ok]
        rep["runs"][r] = dict(blocks_compared=int(ok.sum()), blocks_missing=int((~np.isfinite(new)).sum()),
                              rms_training_map=float(old[ok].std()), rms_difference=float(dif.std()),
                              max_abs_difference=float(np.abs(dif).max()), corr=float(np.corrcoef(new[ok], old[ok])[0, 1]),
                              valid_frac_diff_max=float(np.abs(valid[B["b"]][np.isfinite(new)] - bv[np.isfinite(new)]).max()))
        log(f"{r}: {rep['runs'][r]}")
    json.dump(rep, open(os.path.join(out, f"collect_{part_tag(names, tag)}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "apply", "collect"])
    ap.add_argument("--name", default="lrg")
    ap.add_argument("--z0", default="0.5", help="window centres, comma separated: all are applied in one pass")
    ap.add_argument("--union", type=int, default=0, help="prep: 1 = tiles inside the ACT DR6 or the Planck PR4 lensing mask of kappa.py")
    ap.add_argument("--runs", default="cnn,cnn_flag")
    ap.add_argument("--nproc", type=int, default=24)
    ap.add_argument("--tag", default="", help="apply, collect: name of the part files (default: made from --runs)")
    a = ap.parse_args()
    z0s = [float(z) for z in a.z0.split(",")]
    if a.stage == "prep":
        prep(a.name, a.nproc, bool(a.union))
    elif a.stage == "apply":
        apply(a.name, z0s, a.runs.split(","), a.nproc, a.tag)
    else:
        collect(a.name, z0s, a.runs.split(","), a.tag)


if __name__ == "__main__":
    main()
