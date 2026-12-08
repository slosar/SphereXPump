"""Delete-one jackknife of band powers on the DESI overlap against the true scatter, Gaussian fields.

    python scripts/jackknife_simulation.py <number of simulations> <red|white>

Result of 2026-12-08 (200 simulations): jackknife variance / true variance = 1.6 to 1.7 for the bands of 4
multipoles, 1.4 for those of 10 and 1.25 for those of 20, for both spectra of the first field.

Two independent fields (a 'map' with a red spectrum and a white 'slice'), pseudo-C_l / fsky in the bands of the
response fit, 32 regions of equal area in NESTED order as in slice_bands.py."""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, healpy as hp
from multiprocessing import Pool
from pathlib import Path
f = np.load(Path(__file__).resolve().parents[1] / "reports/nn_sigma8/data/lowres_256.npz")
area = f["area"]; nside = 256
print("area codes:", np.unique(area, return_counts=True))
foot = (area >= 1) & (area <= 3) & (f["cover"] > 0)        # training, validation, held-out
print("footprint fsky", foot.mean())
nest = hp.reorder(foot.astype(float), r2n=True) > 0
rows = np.flatnonzero(nest); K = 32; q = len(rows)
region_nest = np.full(len(nest), -1); 
for k in range(K):
    region_nest[rows[q*k//K:q*(k+1)//K]] = k
region = hp.reorder(region_nest.astype(float), n2r=True).astype(int)
edges = np.r_[np.arange(30, 82, 4), np.arange(90, 201, 10), np.arange(220, 621, 20)]
lmax = int(edges[-1]) - 1
ell = np.arange(lmax + 1)
red = sys.argv[2] == "red"
c1 = (1.0 + (60.0 / np.maximum(ell, 2))**1.2) if red else np.ones(lmax + 1)
c2 = np.ones(lmax + 1)
wl = (2*ell + 1.0)
def bands(mask, a, b):
    fa = hp.map2alm(a * mask, lmax=lmax, iter=0); fb = hp.map2alm(b * mask, lmax=lmax, iter=0)
    cl = hp.alm2cl(fa, fb) / mask.mean()
    return np.array([(wl[lo:hi] * cl[lo:hi]).sum() / wl[lo:hi].sum() for lo, hi in zip(edges[:-1], edges[1:])])
def one(seed):
    np.random.seed(seed)
    a = hp.synfast(c1, nside, lmax=lmax, verbose=False) if red else np.random.standard_normal(hp.nside2npix(nside))
    b = np.random.standard_normal(hp.nside2npix(nside))
    full = bands(foot.astype(float), a, b)
    jk = np.array([bands((foot & (region != k)).astype(float), a, b) for k in range(K)])
    return full, (K-1)/K * ((jk - jk.mean(0))**2).sum(0)
if __name__ == "__main__":
    n = int(sys.argv[1])
    with Pool(20) as pool:
        out = pool.map(one, range(n))
    full = np.array([o[0] for o in out]); vj = np.array([o[1] for o in out])
    true = full.var(0, ddof=1)
    print("spectrum of field 1:", sys.argv[2], " simulations:", n)
    print("band        dl   JK variance / true variance (error from the scatter of the true variance ~ %.0f%%)" % (100*np.sqrt(2/(n-1))))
    for i in range(len(edges)-1):
        print(f" l={edges[i]:4d}-{edges[i+1]-1:4d} {edges[i+1]-edges[i]:3d}   {vj[:, i].mean()/true[i]:.2f}")
    for lo, hi, name in ((0, 12, "dl=4 (l<78)"), (12, 24, "dl=10..12 (78-199)"), (24, len(edges)-1, "dl=20 (l>=200)")):
        print(f"  mean ratio {name}: {np.mean(vj[:, lo:hi].mean(0)/true[lo:hi]):.2f}")
