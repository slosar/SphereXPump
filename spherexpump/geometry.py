"""SPHEREx HiPS tile geometry and the north/south rule."""
import os

import healpy as hp
import numpy as np

from . import config as C


def tile_path(i, root=C.SPHEREX_ROOT):
    return os.path.join(root, f"Dir{(i // 10000) * 10000}", f"Npix{i}_cube.fits")


def radec_to_p(ra, dec):
    """Full-resolution SPHEREx pixel (NESTED, NSIDE 16384)."""
    return hp.ang2pix(C.NSIDE_PIX, np.asarray(ra, np.float64), np.asarray(dec, np.float64), nest=True, lonlat=True)


def split_p(p):
    """(tile, index inside the tile) of full-resolution pixels."""
    p = np.asarray(p, np.int64)
    return p >> C.TILE_SHIFT, p & C.REL_MASK


def is_north(ra, dec):
    """DESI convention: BASS/MzLS imaging for Dec >= 32.375 north of the Galactic plane."""
    a, d = np.radians(192.85948), np.radians(27.12825)
    sinb = np.sin(np.radians(dec)) * np.sin(d) + np.cos(np.radians(dec)) * np.cos(d) * np.cos(np.radians(ra) - a)
    return (dec >= 32.375) & (sinb > 0)


def tile_layout(i, root=C.SPHEREX_ROOT):
    """rel[y, x]: index inside the tile (NESTED, relative to the first pixel of the tile) of every
    image pixel, from the tile's own WCS. Checked to be a permutation of 0..2**18-1."""
    from astropy.io import fits
    from astropy.wcs import WCS
    with fits.open(tile_path(i, root)) as h:
        hdr = h["IMAGE"].header
        w = WCS(hdr, h).celestial
        ny, nx = hdr["NAXIS2"], hdr["NAXIS1"]
    assert ny == nx == C.NSIDE_IMG
    yy, xx = np.indices((ny, nx))
    ra, dec = w.all_pix2world(xx.ravel(), yy.ravel(), 0)
    if not (np.isfinite(ra).all() and np.isfinite(dec).all()):
        raise ValueError(f"tile {i}: undefined coordinates (longitude seam)")
    rel = radec_to_p(ra, dec) - i * C.NPIX_TILE
    if not np.array_equal(np.sort(rel), np.arange(C.NPIX_TILE)):
        raise ValueError(f"tile {i}: image pixels are not the NESTED pixels of the tile")
    return rel.reshape(ny, nx).astype(np.int32)


def layout_products(rel):
    """inv[rel] = y * 512 + x, and the 128 x 128 image of NSIDE-4096 cells (index inside the
    tile, NESTED) after checking that aligned 4 x 4 blocks of the image are single cells."""
    inv = np.empty(C.NPIX_TILE, np.int32)
    inv[rel.ravel()] = np.arange(C.NPIX_TILE, dtype=np.int32)
    c = rel >> C.COV_SHIFT
    b = c.reshape(C.NCOV_TILE, 4, C.NCOV_TILE, 4)
    if not (b == b[:, :1, :, :1]).all():
        raise ValueError("4 x 4 image blocks are not NSIDE-4096 cells")
    cov_rel = b[:, 0, :, 0].astype(np.int32)
    assert np.array_equal(np.sort(cov_rel.ravel()), np.arange(C.NCOV_TILE ** 2))
    return inv, cov_rel


def load_layout(version):
    d = np.load(os.path.join(C.work_dir(version), "layout.npz"))
    return d["rel"], d["inv"], d["cov_rel"]
