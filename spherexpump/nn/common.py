"""Constants and paths of the training set."""
import os

import numpy as np

from .. import config as C

NSIDE_MAP = 2048         # output map: NESTED pixel b = p >> 6, an aligned 8 x 8 image block
BLOCK = 8
NBLK_TILE = 64           # 64 x 64 blocks per tile; b >> 12 = tile, b & 4095 = block inside the tile
BLK_TILE_SHIFT = 12
NSIDE_CELL = 8           # train / validation / test split and jackknife: b >> 16
CELL_SHIFT = 16
NSIDE_BG = 256           # background: median over the 64 x 64 image pixels of an NSIDE-256 cell
NSIDE_STAR = 128         # stellar density map
NCHAN = 102
BAD_CHANNELS = [14, 15, 16, 50, 51]      # He I airglow and the two blank channels
NRAN = 18                # random files per cap in the LSS clustering catalogues
KMAX = 0.4               # h / Mpc
LMIN = 30
DELTA_L = 50
SIGMA_Z = 0.05
FLAG_OUTLIER = (1 << 19) | (1 << 1)      # flags that occur on pixels with data (see docs/NN.md)
PRODUCT = "v1"


def code_version():
    """Commit of the code that is running, with "+changes" if the checkout differs from it;
    "unknown" if the code is not in a git checkout. Stored with every run."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        git = lambda *a: subprocess.run(("git", "-C", here) + a, capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        return git("rev-parse", "HEAD") + ("+changes" if git("status", "--porcelain", "--untracked-files=no") else "")
    except Exception:
        return "unknown"


def block_valid(root_dir, baux=None):
    """Blocks that count in the loss and in every score: at least half of the channel-pixels have
    data, and the block is not in an anomalous patch (bad_blocks.npy of the set, written by
    nn-collect when the set has a patch mask; a set without that file masks nothing)."""
    if baux is None:
        baux = np.load(os.path.join(root_dir, "baux.npy"))
    ok = baux[:, 1] >= 0.5
    f = os.path.join(root_dir, "bad_blocks.npy")
    return ok & ~np.load(f) if os.path.exists(f) else ok


def root(name="lrg"):
    return os.path.join(C.OUT_ROOT, "nn", name)


def ztag(z0):
    return f"z{int(round(1000 * z0)):04d}"


def shuffle_source(relb, tnb, seed):
    """Null test: the tile whose SPHEREx data each tile receives, and for every block the row of
    the block at the same place inside that tile (-1 if the source tile has no such block).
    relb: block index inside its tile, for all blocks in tile order; tnb: blocks per tile.
    Tiles are cycled inside groups of 64 of similar coverage, so that full tiles get full tiles;
    no tile keeps its own data."""
    off = np.concatenate([[0], np.cumsum(tnb)])
    src_tile, src = np.arange(len(tnb)), np.full(len(relb), -1, np.int64)
    rng = np.random.default_rng(seed)
    by = np.argsort(tnb + rng.random(len(tnb)))
    for grp in np.array_split(by, max(1, len(by) // 64)):
        grp = rng.permutation(grp)
        src_tile[grp] = np.roll(grp, 1)
    for i, j in enumerate(src_tile):
        ri, rj = relb[off[i]:off[i + 1]], relb[off[j]:off[j + 1]]
        pos = np.minimum(np.searchsorted(rj, ri), len(rj) - 1)
        src[off[i]:off[i + 1]] = np.where(rj[pos] == ri, off[j] + pos, -1)
    return src_tile, src


def standardise_baux(baux):
    """Block-level inputs [n, 4] (log10 stars per deg2, valid fraction, mean NHITS, outlier
    fraction) in the units the networks were trained with."""
    x = baux.astype(np.float32).copy()
    x[:, 0] = (x[:, 0] - 3.3) / 0.3
    x[:, 2] = x[:, 2] / 10.0
    x[:, 3] = x[:, 3] * 10.0
    return x
