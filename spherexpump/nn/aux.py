"""Stage nn-aux: block-level maps taken from the Legacy Surveys product.

stars:  Gaia sources (12 < G < 20) counted on NSIDE 128 over all product tiles, interpolated to
        the block centres; log10 of the density per deg2. Smooth, so that it carries no
        information on individual galaxies.
photoz: reference map for the comparison only (never an input): galaxies brighter than z = 21
        (and 22) weighted by the same Gaussian window in the DR11 photo-z."""
import os

import h5py
import healpy as hp
import numpy as np

from .. import config as C
from ..geometry import load_layout
from ..parallel import log, pool_imap
from . import common as N
from .target import window

_G = {}


def _stars(tile):
    path = C.tile_file(N.PRODUCT, tile)
    with h5py.File(path, "r") as h:
        off = h["src/offsets"][:]
        g = h["src/GAIA_PHOT_G_MEAN_MAG"][:]
    k = np.repeat(np.arange(C.NPIX_TILE), np.diff(off))
    sel = (g > 12) & (g < 20)
    sub = _G["rel"][k[sel]] >> 14            # 4 x 4 NSIDE-128 cells per tile
    return tile, np.bincount(sub, minlength=16)


def _photoz(tile):
    lo, hi = _G["lo"][tile], _G["hi"][tile]
    bl = _G["b"][lo:hi] & 4095
    out = np.zeros((hi - lo, 2 * len(_G["z0s"])), np.float32)
    path = C.tile_file(N.PRODUCT, tile)
    if not os.path.exists(path):
        return tile, out
    with h5py.File(path, "r") as h:
        off = h["src/offsets"][:]
        typ = h["src/TYPE"][:]
        fz = h["src/FLUX_Z"][:]
        zp = h["src/Z_PHOT_MEDIAN"][:]
    k = np.repeat(np.arange(C.NPIX_TILE), np.diff(off))
    gal = (typ >= 2) & (typ <= 5) & (zp > 0)
    blk = _G["rel"][k] >> 6
    pos = np.searchsorted(bl, blk)
    pos[pos >= len(bl)] = 0
    inb = bl[pos] == blk
    for j, z0 in enumerate(_G["z0s"]):
        w = window(zp, z0)
        for i, mag in enumerate((21.0, 22.0)):
            s = gal & inb & (fz > 10 ** ((22.5 - mag) / 2.5))
            out[:, 2 * j + i] = np.bincount(pos[s], w[s], hi - lo)
    return tile, out


def run(name, z0s, nproc):
    out = N.root(name)
    rel, inv, cov_rel = load_layout(N.PRODUCT)
    _G["rel"] = rel.ravel()                                  # rel of flat image index k
    B = np.load(os.path.join(out, "blocks.npz"))
    b = B["b"]
    # stars
    tdir = os.path.join(C.version_dir(N.PRODUCT), "tiles")
    alltiles = sorted(int(f[5:10]) for f in os.listdir(tdir) if f.endswith(".h5"))
    star = np.zeros(hp.nside2npix(N.NSIDE_STAR))
    for tile, cnt in pool_imap(_stars, alltiles, nproc, "stars"):
        star[tile * 16:(tile + 1) * 16] = cnt
    star /= hp.nside2pixarea(N.NSIDE_STAR, degrees=True)
    th, ph = hp.pix2ang(N.NSIDE_MAP, b, nest=True)
    dens = hp.get_interp_val(star, th, ph, nest=True)
    np.save(os.path.join(out, "star_map_nside128.npy"), star.astype(np.float32))
    np.save(os.path.join(out, "stars.npy"), np.log10(np.maximum(dens, 10.0)).astype(np.float32))
    log(f"stars: density per deg2 percentiles 1/50/99 {np.percentile(dens, [1, 50, 99])}")
    # photo-z reference
    _G.update(b=b, z0s=z0s, lo=dict(zip(B["tiles"].tolist(), B["tile_start"].tolist())),
              hi=dict(zip(B["tiles"].tolist(), (B["tile_start"] + B["tile_nb"]).tolist())))
    ref = np.zeros((len(b), 2 * len(z0s)), np.float32)
    for tile, o in pool_imap(_photoz, B["tiles"].tolist(), nproc, "photoz"):
        ref[_G["lo"][tile]:_G["hi"][tile]] = o
    for j, z0 in enumerate(z0s):
        np.save(os.path.join(out, f"photoz_{N.ztag(z0)}.npy"), ref[:, 2 * j:2 * j + 2])
    log(f"photo-z reference: mean weight per block {ref.mean(0)}")
