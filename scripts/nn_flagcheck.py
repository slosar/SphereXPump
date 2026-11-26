"""Do the auxiliary inputs of the network (NHITS, outlier bit) know about sources?

    python scripts/nn_flagcheck.py [n_tiles] [out.npz]

For a sample of tiles: the outlier bit, NHITS and the cached flux of the pixels that hold a DESI
LRG (clustering catalogue) in the window 0.45 < z < 0.55, of LRG pixels at 0.65 < z < 0.85, of
the pixels with a bright (z < 20) LS galaxy, and of all pixels."""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spherexpump import config as C
from spherexpump.geometry import load_layout
from spherexpump.nn import common as N

nt = int(sys.argv[1]) if len(sys.argv) > 1 else 40
root = N.root("lrg")
B = np.load(os.path.join(root, "blocks.npz"))
rel, inv, cov_rel = load_layout(N.PRODUCT)
blk_rel = (rel >> 6).reshape(64, 8, 64, 8)[:, 0, :, 0]
good = np.ones(N.NCHAN, bool)
good[N.BAD_CHANNELS] = False
full = np.flatnonzero(B["tile_nb"] > 3900)
pick = full[np.linspace(0, len(full) - 1, nt).astype(int)]
names = ["LRG 0.45<z<0.55", "LRG 0.65<z<0.85", "LS galaxy z<20", "all pixels"]
acc = {n: dict(n=0, out=np.zeros(N.NCHAN), nh=np.zeros(N.NCHAN), val=np.zeros(N.NCHAN), flux=np.zeros(N.NCHAN)) for n in names}
rng = np.random.default_rng(0)
for ti in pick:
    tile, lo = int(B["tiles"][ti]), int(B["tile_start"][ti])
    nbt = int(B["tile_nb"][ti])
    row = np.full(4096, -1, np.int64)
    row[B["b"][lo:lo + nbt] & 4095] = np.arange(nbt)
    rowmap = row[blk_rel]                                    # [Y, X] -> row in the cache
    aux = np.load(os.path.join(root, "aux", f"tile_{tile:05d}.npy"), mmap_mode="r")
    spec = np.load(os.path.join(root, "spec", f"tile_{tile:05d}.npy"), mmap_mode="r")
    with h5py.File(C.tile_file(N.PRODUCT, tile), "r") as h:
        off = h["src/offsets"][:]
        zd, fl = h["src/Z_DESI"][:], h["src/DESI_FLAG"][:]
        typ, fz = h["src/TYPE"][:], h["src/FLUX_Z"][:]
    k = np.repeat(np.arange(C.NPIX_TILE), np.diff(off))
    lrg = (fl & 4) != 0
    sel = {"LRG 0.45<z<0.55": k[lrg & (zd > 0.45) & (zd < 0.55)], "LRG 0.65<z<0.85": k[lrg & (zd > 0.65) & (zd < 0.85)],
           "LS galaxy z<20": k[(typ >= 2) & (typ <= 5) & (fz > 10.0)], "all pixels": rng.integers(0, C.NPIX_TILE, 4000)}
    for n, kk in sel.items():
        kk = np.unique(kk)
        y, x = kk // 512, kk % 512
        r = rowmap[y // 8, x // 8]
        y, x, r = y[r >= 0], x[r >= 0], r[r >= 0]
        o = np.argsort(r)
        a = np.stack([aux[r[i], y[i] % 8, x[i] % 8] for i in o]) if len(o) else np.zeros((0, N.NCHAN), np.uint8)
        f = np.stack([spec[r[i], y[i] % 8, x[i] % 8] for i in o]).astype(np.float32) if len(o) else np.zeros((0, N.NCHAN), np.float32)
        v = (a & 63) > 0
        d = acc[n]
        d["n"] += len(o)
        d["out"] += (((a >> 6) & 1) * v).sum(0)
        d["nh"] += (a & 63).sum(0)
        d["val"] += v.sum(0)
        d["flux"] += np.clip(f, -50, 50).sum(0)
print(f"{nt} tiles with more than 3900 of 4096 blocks")
print(f"{'sample':18s} {'pixels':>8s} {'outlier frac':>12s} {'mean NHITS':>10s} {'valid frac':>10s} {'mean flux/sigma':>15s}")
res = {}
for n in names:
    d = acc[n]
    v = d["val"][good].sum()
    print(f"{n:18s} {d['n']:8d} {d['out'][good].sum() / v:12.4f} {d['nh'][good].sum() / v:10.3f} "
          f"{v / (d['n'] * good.sum()):10.4f} {d['flux'][good].sum() / v:15.3f}")
    res[n] = np.stack([d["out"] / np.maximum(d["val"], 1), d["nh"] / np.maximum(d["val"], 1), d["flux"] / np.maximum(d["val"], 1)])
wave = np.load(os.path.join(root, "sigma.npz"))["wave"]
print("outlier fraction by wavelength range (micron):")
edges = [0.7, 1.1, 1.6, 2.4, 3.8, 4.4, 5.1]
for n in names:
    print(f"  {n:18s}", " ".join(f"{res[n][0][good & (wave >= a) & (wave < b)].mean():.3f}" for a, b in zip(edges[:-1], edges[1:])))
if len(sys.argv) > 2:
    np.savez(sys.argv[2], wave=wave, names=np.array(names), stats=np.stack([res[n] for n in names]),
             n=np.array([acc[n]["n"] for n in names]))
