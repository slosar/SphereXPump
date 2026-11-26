"""Check of the bad-patch list (spherexpump/nn/patches.py) against 2MASS: the brightest K-band
source near every group of bad pixels, and the fraction of pixels flagged around bright stars.
The list itself uses no catalogue; this is only a check of what it found.

    srun -n 1 -c 64 $PYNN scripts/nn_patch_identify.py [name]
"""
import glob
import multiprocessing as mp
import os
import sys

import fitsio
import healpy as hp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spherexpump.nn import common as N  # noqa: E402

TM = "/global/cfs/cdirs/cosmo/data/2mass/healpix"
KLIM = 4.0


def _read(f):
    d = fitsio.read(f, columns=["RA", "DEC", "J_MAG", "K_MAG"])
    d = d[np.isfinite(d["K_MAG"]) & (d["K_MAG"] < KLIM) & (d["K_MAG"] > -9)]
    return np.column_stack([d["RA"], d["DEC"], d["J_MAG"], d["K_MAG"]]).astype(np.float64)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "lrg"
    out = os.path.join(N.root(name), "patches")
    fb = os.path.join(out, "twomass_bright.npy")
    if not os.path.exists(fb):
        files = sorted(glob.glob(os.path.join(TM, "2mass_hp*.fits")))
        with mp.get_context("fork").Pool(48) as pool:
            np.save(fb, np.concatenate(pool.map(_read, files, chunksize=4)))
    S = np.load(fb)
    print(f"2MASS sources with K < {KLIM}: {len(S)}", flush=True)
    P = np.load(os.path.join(out, "pixels.npz"))
    ratio, bad, gb = P["ratio"], P["bad"], P["b"]
    sp = hp.ang2pix(64, S[:, 0], S[:, 1], nest=True, lonlat=True)
    sv = np.array(hp.ang2vec(S[:, 0], S[:, 1], lonlat=True))

    # groups of bad pixels: brightest K source within 0.9 deg of the centre of any pixel of the group
    L = np.genfromtxt(os.path.join(out, "bad_patches.csv"), delimiter=",", names=True)
    with open(os.path.join(out, "bad_groups.csv"), "w") as f:
        f.write("group,pixels,ra,dec,l,b,max_ratio,train_blocks,val_blocks,test_blocks,star_ra,star_dec,star_K,star_JK,sep_deg\n")
        for g in np.unique(L["group"]):
            m = L[L["group"] == g]
            pk = m[np.argmax(m["ratio"])]
            v = np.array(hp.ang2vec(m["ra"], m["dec"], lonlat=True)).reshape(-1, 3)
            near = (sv @ v.T).max(1) > np.cos(np.radians(0.9))
            star = "nan,nan,nan,nan,nan"
            if near.any():
                k = np.flatnonzero(near)[np.argmin(S[near, 3])]
                sep = np.degrees(np.arccos(np.clip(sv[k] @ hp.ang2vec(pk["ra"], pk["dec"], lonlat=True), -1, 1)))
                star = f"{S[k, 0]:.3f},{S[k, 1]:.3f},{S[k, 3]:.2f},{S[k, 2] - S[k, 3]:.2f},{sep:.2f}"
            f.write(f"{int(g)},{len(m)},{pk['ra']:.3f},{pk['dec']:.3f},{pk['l']:.3f},{pk['b']:.3f},{pk['ratio']:.3f},"
                    f"{int(m['train_blocks'].sum())},{int(m['val_blocks'].sum())},{int(m['test_blocks'].sum())},{star}\n")

    # the other way: pixels that hold a bright star, by K magnitude, at |b| >= 20
    hi = (np.abs(gb[sp]) >= 20) & np.isfinite(ratio[sp])
    print("K range      stars   pixel flagged   median ratio   (|b| >= 20)")
    for lo, up in ((-9, -2), (-2, -1), (-1, 0), (0, 1), (1, 2), (2, 3), (3, 4)):
        k = hi & (S[:, 3] >= lo) & (S[:, 3] < up)
        if k.any():
            print(f"{lo:3d} to {up:3d}  {k.sum():7d}   {bad[sp[k]].mean():.3f}           {np.median(ratio[sp[k]]):.3f}")
    # brightest star per pixel against the ratio
    best = np.full(len(ratio), np.nan)
    o = np.argsort(-S[:, 3])
    best[sp[o]] = S[o, 3]
    np.save(os.path.join(out, "pixel_brightest_K.npy"), best.astype(np.float32))
    k = bad & (np.abs(gb) >= 20)
    print(f"bad pixels at |b| >= 20: {k.sum()}, with a K < {KLIM} source inside: {np.isfinite(best[k]).sum()}, with K < 1: {(best[k] < 1).sum()}")


if __name__ == "__main__":
    main()
