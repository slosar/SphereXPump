"""Read access to the product.

    from spherexpump.reader import Product
    P = Product("/pscratch/sd/a/anze/spherex_ls/v1")
    P.tiles                       # tiles with a file
    t = P.tile(6000)              # open one tile (context manager / .close())
    t.counts()                    # [512, 512] number of LS sources per SPHEREx pixel
    t.src(["RA", "FLUX_W1"])      # dict of whole columns
    t.pixel(y, x)                 # dict: all columns of the sources of pixel (y, x)
    t.pixels(ys, xs, ["Z_DESI"])  # sources of many pixels, with the pixel number of each row
    t.desi()                      # DESI table of the tile
    t.cov()                       # coverage counts [NQ, 128, 128] and means [NM, 128, 128] by name
    P.locate(ra, dec)             # (tile, y, x) of sky positions

Image (y, x) is the pixel (y, x) of the IMAGE HDU of the SPHEREx cube of the same tile, read
as a numpy array ``cube[channel, y, x]``."""
import glob
import json
import os

import h5py
import numpy as np

from . import config as C
from . import geometry as G


class Tile:
    def __init__(self, path):
        self.h = h5py.File(path, "r")
        self.attrs = dict(self.h.attrs)
        self._off = self.h["src/offsets"][:].astype(np.int64)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        self.h.close()

    @property
    def columns(self):
        return [c for c in self.h["src"].keys() if c != "offsets"]

    def counts(self):
        return np.diff(self._off).reshape(C.NSIDE_IMG, C.NSIDE_IMG)

    def src(self, columns=None):
        cols = self.columns if columns is None else columns
        return {c: self.h["src"][c][:] for c in cols}

    def memmap(self, column, group="src"):
        """Zero-copy view of a column (datasets are contiguous and uncompressed)."""
        d = self.h[group][column]
        return np.memmap(self.h.filename, mode="r", dtype=d.dtype, shape=d.shape, offset=d.id.get_offset())

    def pixel(self, y, x, columns=None):
        k = y * C.NSIDE_IMG + x
        a, b = self._off[k], self._off[k + 1]
        cols = self.columns if columns is None else columns
        return {c: self.h["src"][c][a:b] for c in cols}

    def pixels(self, ys, xs, columns=None):
        """Sources of the pixels (ys[j], xs[j]); column 'PIX' gives j for every row."""
        k = np.asarray(ys) * C.NSIDE_IMG + np.asarray(xs)
        a, b = self._off[k], self._off[k + 1]
        n = b - a
        rows = np.concatenate([np.arange(u, v) for u, v in zip(a, b)] + [np.zeros(0, np.int64)])
        cols = self.columns if columns is None else columns
        out = {c: self.memmap(c)[rows] for c in cols}
        out["PIX"] = np.repeat(np.arange(len(k)), n)
        return out

    def desi(self, columns=None):
        g = self.h["desi"]
        cols = [c for c in g.keys() if c != "offsets"] if columns is None else columns
        return {c: g[c][:] for c in cols}

    def desi_counts(self):
        return np.diff(self.h["desi/offsets"][:].astype(np.int64)).reshape(C.NSIDE_IMG, C.NSIDE_IMG)

    def cov(self):
        g = self.h["cov"]
        cn, mn = json.loads(g.attrs["count_names"]), json.loads(g.attrs["mean_names"])
        c, m = g["counts"][:], g["means"][:]
        return {**{n: c[i] for i, n in enumerate(cn)}, **{n: m[i] for i, n in enumerate(mn)}}


class Product:
    def __init__(self, root):
        self.root = root
        self.index_path = os.path.join(root, "index.h5")
        if os.path.exists(self.index_path):
            with h5py.File(self.index_path, "r") as h:
                self.index = {k: h[f"tiles/{k}"][:] for k in h["tiles"].keys()}
                self.rel, self.inv = h["layout/rel"][:], h["layout/inv"][:]
                self.meta = {k: (json.loads(v) if isinstance(v, str) and v[:1] in "[{" else v) for k, v in h.attrs.items()}
            self.tiles = self.index["tile"]
        else:   # before stage 'index'
            d = np.load(os.path.join(root, "work", "layout.npz"))
            self.rel, self.inv = d["rel"], d["inv"]
            self.tiles = np.array(sorted(int(os.path.basename(f)[5:10]) for f in glob.glob(os.path.join(root, "tiles", "tile_*.h5"))))
            self.index, self.meta = None, {}

    def path(self, i):
        return os.path.join(self.root, "tiles", f"tile_{i:05d}.h5")

    def tile(self, i):
        return Tile(self.path(i))

    def locate(self, ra, dec):
        """(tile, y, x) of sky positions."""
        t, rel = G.split_p(G.radec_to_p(ra, dec))
        k = self.inv[rel]
        return t, k // C.NSIDE_IMG, k % C.NSIDE_IMG

    def sky_pixel(self, i):
        """Full-resolution NESTED pixel of every image pixel of tile i, [512, 512]."""
        return (np.int64(i) << C.TILE_SHIFT) + self.rel
