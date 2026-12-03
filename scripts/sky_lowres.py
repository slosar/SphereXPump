"""Whole-sky maps of sky.py at low resolution, for pictures (CPU, a minute; on NERSC):

    $PY scripts/sky_lowres.py --name prod --z0 0.1,...,1.0 --runs lam0ft_s0,lam3ft_s0 [--nside 256]

Per map: the mean over the valid NSIDE-2048 blocks of every NSIDE-<nside> pixel (NaN where there is none). Also the
fraction of valid blocks, the mean number of exposures, log10 stellar density, E(B-V), and the area of every pixel:
0 no data, 1 training, 2 validation, 3 held-out (majority of the blocks of the set in the pixel), 4 outside the
footprint of the set; `cut` marks the pixels outside the stellar density and reddening of the training set (the cut
of spectra.py); `kmask_act_dr6`, `kmask_planck_pr4`: fraction of the pixel inside the lensing masks. Everything NESTED, equatorial. Writes <set>/sky/lowres_<nside>.npz."""
import argparse
import os
import sys

import healpy as hp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spherexpump.nn import common as N  # noqa: E402
from spherexpump.nn import kappa as KP  # noqa: E402
from spherexpump.nn.sky import sky_dir  # noqa: E402
from spherexpump.nn.spectra import sfd_ebv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="prod")
ap.add_argument("--z0", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
ap.add_argument("--runs", default="lam0ft_s0,lam3ft_s0")
ap.add_argument("--nside", type=int, default=256)
a = ap.parse_args()
root, sd = N.root(a.name), sky_dir(a.name)
k = (N.NSIDE_MAP // a.nside) ** 2
npix = hp.nside2npix(a.nside)
valid = np.load(os.path.join(sd, "valid.npy"))
ok = valid >= 0.5
B = np.load(os.path.join(root, "blocks.npz"))
baux = np.load(os.path.join(root, "baux.npy"))
okset = N.block_valid(root, baux)
bad = np.zeros(len(valid), bool)
bad[B["b"][~okset & (baux[:, 1] >= 0.5)]] = True              # anomalous patches of the set
ok &= ~bad
cnt = ok.reshape(npix, k).sum(1)
down = lambda x: np.where(cnt > 0, np.where(ok, x, 0.0).reshape(npix, k).sum(1, dtype=np.float64) / np.maximum(cnt, 1), np.nan).astype(np.float32)
out = dict(nside=a.nside, cover=(cnt / k).astype(np.float32), nhits=down(np.load(os.path.join(sd, "nhits.npy"))))
star = np.load(os.path.join(sd, "star_map_nside128.npy")).astype(np.float64)
th, ph = hp.pix2ang(a.nside, np.arange(npix), nest=True)
out["stars"] = np.log10(np.maximum(hp.get_interp_val(star, th, ph, nest=True), 10.0)).astype(np.float32)
ra, dec = hp.pix2ang(a.nside, np.arange(npix), nest=True, lonlat=True)
out["ebv"] = sfd_ebv(ra, dec)
rs, ds = hp.pix2ang(N.NSIDE_MAP, B["b"][okset][::50], nest=True, lonlat=True)
lim_s, lim_e = float(np.percentile(baux[okset, 0], 99.9)), float(np.percentile(sfd_ebv(rs, ds), 99.9))
out["cut"], out["lim_stars"], out["lim_ebv"] = (out["stars"] > lim_s) | (out["ebv"] > lim_e), lim_s, lim_e
votes = np.zeros((npix, 3))
np.add.at(votes, (B["b"] // k, B["split"].astype(int)), 1.0)
area = np.where(cnt > 0, 4, 0)
area[votes.sum(1) > 0] = 1 + votes.argmax(1)[votes.sum(1) > 0]
area[cnt == 0] = 0
out["area"] = area.astype(np.uint8)
for src in ("act_dr6", "planck_pr4"):                       # fraction of the pixel inside the lensing mask used by spectra.py
    km = np.load(os.path.join(KP.kdir(src), "mask.npy")) > KP.MASK_THR[src]
    out[f"kmask_{src}"] = km.reshape(npix, k).mean(1).astype(np.float32)
names = []
for r in a.runs.split(","):
    for z in a.z0.split(","):
        nm = f"{N.ztag(float(z))}_{r}"
        out[f"map_{nm}"] = down(np.load(os.path.join(sd, f"map_{nm}.npy")))
        names.append(nm)
        print(nm, flush=True)
out["names"] = np.array(names)
np.savez(os.path.join(sd, f"lowres_{a.nside}.npz"), **out)
print("wrote", os.path.join(sd, f"lowres_{a.nside}.npz"))
