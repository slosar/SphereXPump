"""Stage nn-cache: the SPHEREx spectra of the blocks, in the form the training keeps in GPU
memory.

Per tile with blocks:
  spec/tile_NNNNN.npy  float16 [nb, 8, 8, 102]  (I - background) / sigma_channel, 0 where invalid
  aux/tile_NNNNN.npy   uint8   [nb, 8, 8, 102]  bits 0-5 min(NHITS, 63) (0 = no data), bit 6 outlier
  stat/tile_NNNNN.npz  block-level summaries
Blocks are in the order of blocks.npz; [8, 8] is (y, x) inside the aligned image block.

With --input-mode brightness the numerator is I; the coverage cut and channel scales are identical.

Background: per channel, the median over the valid pixels of each aligned 64 x 64 image block (an
NSIDE-256 cell, 13.7 arcmin). sigma_channel: 1.4826 x MAD of the background-subtracted pixels,
median over a sample of tiles (sigma.npz).

Flags of the SPHEREx pipeline: a set is made with one mask of FLAGS bits (`flag_mask`). Pixels with
any of these bits are left out of the background and of sigma_channel, and bit 6 of aux marks them.
The mask of a set is stored in its cache.json and cannot be changed afterwards; a set made before
cache.json existed used N.FLAG_OUTLIER. New sets use 0 unless told otherwise: OUTLIER is computed
around the external reference catalogue (docs/NN.md) and the product should not depend on it."""
import json
import os
import tempfile

import fitsio
import numpy as np

from .. import config as C
from ..geometry import load_layout, tile_path
from ..parallel import log, my_items, pool_imap
from . import common as N

_G = {}
MIN_BG = 400      # usable pixels needed in a 64 x 64 cell for a background


def _cells(x):
    """[102, 512, 512] -> [102, 64 cells, 4096 pixels]."""
    return x.reshape(N.NCHAN, 8, 64, 8, 64).transpose(0, 1, 3, 2, 4).reshape(N.NCHAN, 64, 4096)


def _load(tile, measure_scatter=False):
    with fitsio.FITS(tile_path(tile)) as F:
        im = F["IMAGE"].read()
        nh = F["NHITS"].read()
        fl = F["FLAGS"].read()
    valid = np.isfinite(im) & (nh > 0)
    outl = (fl & _G["flag_mask"]) != 0
    if _G["input_mode"] == "brightness" and not measure_scatter:
        # Keep the production validity cut so the ablation changes flux alone.
        usable = (valid & ~outl).reshape(N.NCHAN, 8, 64, 8, 64).sum(axis=(2, 4))
        covered = (usable >= MIN_BG).repeat(64, axis=1).repeat(64, axis=2)
        return im, nh, valid & covered, outl
    x = _cells(np.where(valid & ~outl, im, np.nan))
    n = np.isfinite(x).sum(-1)
    x = np.sort(x, axis=-1)                                   # NaN last
    bg = np.take_along_axis(x, np.maximum((n - 1) // 2, 0)[..., None], -1)[..., 0]
    bg[n < MIN_BG] = np.nan
    bgim = np.repeat(np.repeat(bg.reshape(N.NCHAN, 8, 8), 64, 1), 64, 2)
    d = im - bgim
    valid &= np.isfinite(bgim)
    return d, nh, valid, outl


def _sigma(tile):
    d, nh, valid, outl = _load(tile, measure_scatter=True)
    x = np.where(valid & ~outl, d, np.nan).reshape(N.NCHAN, -1)
    return tile, 1.4826 * np.nanmedian(np.abs(x), axis=1), np.nanmedian(np.where(valid, nh, np.nan).reshape(N.NCHAN, -1), axis=1)


def _blocks(x):
    """[102, 512, 512] -> [4096 blocks (Y * 64 + X), 8, 8, 102]."""
    return x.reshape(N.NCHAN, 64, 8, 64, 8).transpose(1, 3, 2, 4, 0).reshape(4096, 8, 8, N.NCHAN)


def _tile(tile):
    out = _G["out"]
    fs = os.path.join(out, "spec", f"tile_{tile:05d}.npy")
    fa = os.path.join(out, "aux", f"tile_{tile:05d}.npy")
    ft = os.path.join(out, "stat", f"tile_{tile:05d}.npz")
    if os.path.exists(ft):
        return tile
    lo, hi = _G["lo"][tile], _G["hi"][tile]
    rows = _G["blk_inv"][_G["b"][lo:hi] & 4095]
    d, nh, valid, outl = _load(tile)
    f = np.where(valid, d / _G["sigma"][:, None, None], 0.0)
    f = _blocks(np.clip(f, -3e4, 3e4).astype(np.float16))[rows]
    a = np.where(valid, np.minimum(nh, 63), 0).astype(np.uint8) | (np.where(valid & outl, 64, 0).astype(np.uint8))
    a = _blocks(a)[rows]
    good = _G["good"]
    v = (a[..., good] & 63) > 0
    stat = dict(valid=v.mean((1, 2, 3)).astype(np.float32),
                nhits=(a[..., good] & 63).mean((1, 2, 3), dtype=np.float64).astype(np.float32),
                outlier=((a[..., good] >> 6) & 1).mean((1, 2, 3)).astype(np.float32),
                rms=np.sqrt((f[..., good].astype(np.float32).clip(-10, 10) ** 2).mean((1, 2, 3))).astype(np.float32))
    np.save(fs + ".tmp.npy", np.ascontiguousarray(f))
    np.save(fa + ".tmp.npy", np.ascontiguousarray(a))
    os.replace(fs + ".tmp.npy", fs)
    os.replace(fa + ".tmp.npy", fa)
    np.savez(ft, **stat)
    return tile


def use_set(name, flag_mask=None, input_mode=None):
    """Parameters of the cache of a set (cache.json), made on first use, and the flag mask every
    tile is then read with (_load). A set keeps the parameters it was started with: asking for
    another flag mask is an error, not a silent reuse of the files that exist."""
    out = N.root(name)
    fpar = os.path.join(out, "cache.json")
    if input_mode not in (None, "brightness", "contrast"):
        raise ValueError(f"unknown input mode {input_mode!r}")
    if not os.path.exists(fpar):
        old = os.path.exists(os.path.join(out, "sigma.npz"))  # predates cache.json
        par = dict(input_mode="contrast" if old else (input_mode or "contrast"),
                   product=N.PRODUCT, flag_mask=N.FLAG_OUTLIER if old else int(flag_mask or 0),
                   min_bg=MIN_BG, nside_bg=N.NSIDE_BG, bad_channels=N.BAD_CHANNELS,
                   code="before cache.json" if old else N.code_version())
        os.makedirs(out, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=out, delete=False) as stream:
            tmp = stream.name
            json.dump(par, stream, indent=1)
        try:
            os.link(tmp, fpar)  # all ranks must honour the same first writer
        except FileExistsError:
            pass
        finally:
            os.unlink(tmp)
    with open(fpar) as stream:
        par = json.load(stream)
    if flag_mask is not None and int(flag_mask) != par["flag_mask"]:
        raise SystemExit(f"set {name} was made with flag mask {par['flag_mask']}, asked for {int(flag_mask)}: use another set name")
    if (par["product"], par["min_bg"], par["nside_bg"], list(par["bad_channels"])) != (N.PRODUCT, MIN_BG, N.NSIDE_BG, N.BAD_CHANNELS):
        raise SystemExit(f"set {name} was made with other constants ({par}): use another set name")
    mode = par.get("input_mode", "contrast")
    if mode not in ("contrast", "brightness") or input_mode not in (None, mode):
        raise SystemExit(f"set {name} has input mode {mode}, requested {input_mode}: use another set name")
    _G["input_mode"] = mode
    _G["flag_mask"] = par["flag_mask"]
    return par


def run(name, nproc, tiles=None, nsample=64, sigma_only=False, flag_mask=None, input_mode=None):
    out = N.root(name)
    par = use_set(name, flag_mask, input_mode)  # forked workers inherit the input mode and flag mask
    log(f"set {name}: flag mask {par['flag_mask']}")
    for s in ("spec", "aux", "stat"):
        os.makedirs(os.path.join(out, s), exist_ok=True)
    B = np.load(os.path.join(out, "blocks.npz"))
    rel, inv, cov_rel = load_layout(N.PRODUCT)
    blk = rel >> 6
    q = blk.reshape(64, 8, 64, 8)
    assert (q == q[:, :1, :, :1]).all(), "8 x 8 image blocks are not NSIDE-2048 pixels"
    blk_inv = np.empty(4096, np.int64)
    blk_inv[q[:, 0, :, 0].ravel()] = np.arange(4096)
    good = np.ones(N.NCHAN, bool)
    good[N.BAD_CHANNELS] = False
    alltiles = B["tiles"].tolist()
    fsig = os.path.join(out, "sigma.npz")
    if not os.path.exists(fsig):
        sample = [alltiles[i] for i in np.linspace(0, len(alltiles) - 1, nsample).astype(int)]
        res = sorted(pool_imap(_sigma, sample, min(nproc, nsample), "sigma"))
        sig = np.array([r[1] for r in res])
        tab = fitsio.read(tile_path(alltiles[0]), ext="SPECTRAL_CHANNELS")
        np.savez(fsig, sigma=np.nanmedian(sig, 0), sigma_tiles=sig, tiles=np.array(sample),
                 nhits=np.array([r[2] for r in res]), wave=tab["WAVELENGTH"].astype(np.float64))
        log("sigma per channel (first 20):", np.round(np.nanmedian(sig, 0)[:20], 4))
    if sigma_only:
        return
    sigma = np.load(fsig)["sigma"].astype(np.float32)
    sigma[~(np.isfinite(sigma) & (sigma > 0))] = np.inf
    _G.update(out=out, b=B["b"], blk_inv=blk_inv, good=good, sigma=sigma,
              lo=dict(zip(alltiles, B["tile_start"].tolist())),
              hi=dict(zip(alltiles, (B["tile_start"] + B["tile_nb"]).tolist())))
    todo = my_items(tiles if tiles else alltiles)
    for _ in pool_imap(_tile, todo, nproc, "cache"):
        pass


def collect(name):
    """Block-level auxiliary table baux.npy [NB, 4]: log10 stellar density, valid fraction,
    mean NHITS, outlier fraction (raw values; the training standardises them)."""
    out = N.root(name)
    B = np.load(os.path.join(out, "blocks.npz"))
    nb = len(B["b"])
    baux = np.zeros((nb, 4), np.float32)
    rms = np.zeros(nb, np.float32)
    baux[:, 0] = np.load(os.path.join(out, "stars.npy"))
    for t, lo, n in zip(B["tiles"], B["tile_start"], B["tile_nb"]):
        s = np.load(os.path.join(out, "stat", f"tile_{t:05d}.npz"))
        baux[lo:lo + n, 1], baux[lo:lo + n, 2], baux[lo:lo + n, 3] = s["valid"], s["nhits"], s["outlier"]
        rms[lo:lo + n] = s["rms"]
    np.save(os.path.join(out, "baux.npy"), baux)
    fmask = os.path.join(out, "bad_mask_nside64.npy")           # whole-sky list of anomalous patches (patches.py), if given
    if os.path.exists(fmask):
        bad = np.load(fmask)[B["b"] >> 10]
        np.save(os.path.join(out, "bad_blocks.npy"), bad)
        log(f"anomalous patches: {bad.sum()} blocks ({bad.mean():.4f}) will not count (N.block_valid)")
    np.save(os.path.join(out, "rms.npy"), rms)
    log(f"baux: medians {np.median(baux, 0)}, blocks with valid > 0.5: {(baux[:, 1] > 0.5).mean():.4f}, rms median {np.median(rms):.3f}")
