"""Stage nn-targets: the production targets. One block set on the union of the DESI tracer
footprints, and for every Gaussian redshift window one target that combines the tracers.

Weight of a galaxy of tracer T at redshift z in a pixel of class k (k = the set of tracers with
randoms in the NSIDE-512 pixel):

    u = W(z) b_T(z) / S_k(z),      S_k(z) = sum over T in k of b_T(z)^2 nbar_T(z)

with nbar_T(z) the weighted number of galaxies of T per unit redshift and per deg2 of its
footprint, and b_T(z) the measured bias (desi_bias.json, held at the ends of its range; for the
quasars above the measured range, z > 2.04, it follows the redshift dependence of Laurent et al.
2017, `bias_ext`). With
these weights the sum over the galaxies responds to the matter overdensity as W(z), whatever the
tracers, with the least shot noise. Where S_k is small the weights explode, so S_k is floored at
FLOOR x its W-weighted mean; the kernel the target really has in class k is then
K_k = W S_k / max(S_k, floor), stored with the target. A class whose kernel holds less than
QMIN of the integral of W (its tracers do not cover the window) is left out of that window.

Per block: D = sum of w u over the galaxies, R = the same over the randoms scaled per tracer and
cap to the galaxies, R2 = the same with u b_T, which is how D - R responds to matter. Stored in
the format of target.py: t = (D - R) / R2bar, comp = R2 / R2bar (at NSIDE 512), nvar = sum of
(w u)^2 / R2bar^2.

The blocks are the NSIDE-2048 pixels with randoms of any tracer. NSIDE-8 cells that an older set
(--base) has keep their place in train / validation / test, so its test area stays unseen."""
import json
import os

import fitsio
import healpy as hp
import numpy as np

from .. import config as C
from ..parallel import log, pool_imap
from . import common as N
from .bias import DATA as BIAS_DATA, bias_of
from .target import SPLIT_NAMES, lmax_of, make_split

TRACERS = ["BGS_BRIGHT", "LRG", "ELG_LOPnotqso", "QSO"]
ZMAX, DZ = 2.4, 0.02           # grid of nbar(z); --zmax for windows that reach beyond (quasars go to z = 3.5)
FLOOR, QMIN = 0.1, 0.9
SIGMA_REL = 0.06               # sigma_z = SIGMA_REL (1 + z0), unless a width is given (--sigma-abs)
_G = {}


def bias_ext(tracer, z):
    """bias_of(clip=True), and for the quasars above the measured range the last measured value times
    the growth of b(z) = 0.278 ((1 + z)^2 - 6.565) + 2.393 (Laurent et al. 2017) from there."""
    b = bias_of(tracer, z, clip=True)
    if tracer == "QSO":
        zhi = json.load(open(BIAS_DATA))["tracers"][tracer]["z_hi"]
        lau = lambda x: 0.278 * ((1 + x) ** 2 - 6.565) + 2.393
        b = np.where(z > zhi, b * lau(np.maximum(z, zhi)) / lau(zhi), b)
    return b


def kernels(z0s, sigmas, nbar, bias, floor=FLOOR):
    """nbar, bias [ntracer, nz] on the centres zc of the grid. Returns zc, W [nwin, nz],
    Sreg [nwin, nclass, nz] (inf where the class has nothing) and K [nwin, nclass, nz], the kernel of
    each class of pixels; class = bit mask of the tracers present."""
    nt, nz = nbar.shape
    zc = (np.arange(nz) + 0.5) * DZ
    W = np.exp(-0.5 * ((zc[None] - np.asarray(z0s)[:, None]) / np.asarray(sigmas)[:, None]) ** 2)
    S = np.zeros((1 << nt, nz))
    for k in range(1 << nt):
        for t in range(nt):
            if k >> t & 1:
                S[k] += bias[t] ** 2 * nbar[t]
    sbar = (W[:, None] * S[None]).sum(-1) / W.sum(-1)[:, None]            # [nwin, nclass]
    Sreg = np.maximum(S[None], floor * sbar[..., None])
    Sreg = np.where(sbar[..., None] > 0, Sreg, np.inf)
    return zc, W, Sreg, W[:, None] * S[None] / Sreg


def _scan(args):
    """Pass 1: where a file has objects, and for the galaxies their redshift histogram."""
    path, it, is_data, zmax = args
    d = fitsio.read(path, columns=["RA", "DEC", "Z", "WEIGHT"])
    p = hp.ang2pix(N.NSIDE_MAP, d["RA"], d["DEC"], nest=True, lonlat=True)
    u, inv = np.unique(p, return_inverse=True)
    out = dict(it=it, is_data=is_data, pix=u, w=np.bincount(inv, d["WEIGHT"].astype(np.float64), len(u)))
    if is_data:
        out["nz"] = np.histogram(d["Z"], bins=int(round(zmax / DZ)), range=(0, zmax), weights=d["WEIGHT"].astype(np.float64))[0]
        out["zlim"] = (float(d["Z"].min()), float(d["Z"].max()))
    return out


def _sum(args):
    """Pass 2: per window the sums of w u, (w u)^2 (galaxies) and w u, w u b (randoms) per pixel."""
    path, it, cap, is_data = args
    d = fitsio.read(path, columns=["RA", "DEC", "Z", "WEIGHT"])
    p = hp.ang2pix(N.NSIDE_MAP, d["RA"], d["DEC"], nest=True, lonlat=True)
    u, inv = np.unique(p, return_inverse=True)
    w = d["WEIGHT"].astype(np.float64)
    iz = np.clip((d["Z"] / DZ).astype(np.int64), 0, _G["Sreg"].shape[-1] - 1)
    cls = _G["cls512"][p >> 4]
    b = np.interp(d["Z"], _G["zc"], _G["bias"][it])
    ok = (cls >> it & 1) == 1                                   # the tracer counts where its randoms are
    out = dict(it=it, cap=cap, is_data=is_data, pix=u)
    for i, (z0, sig) in enumerate(zip(_G["z0s"], _G["sigmas"])):
        wu = np.where(ok & _G["use"][i][cls], w * np.exp(-0.5 * ((d["Z"] - z0) / sig) ** 2) * b / _G["Sreg"][i][cls, iz], 0.0)
        if wu.any():                                            # most windows have nothing of a given tracer
            out[f"a{i}"] = np.bincount(inv, wu, len(u))
            out[f"b{i}"] = np.bincount(inv, wu ** 2 if is_data else wu * b, len(u))
    return out


def _files(tracer, cap):
    yield os.path.join(C.LSS_DIR, f"{tracer}_{cap}_clustering.dat.fits"), True
    for i in range(N.NRAN):
        yield os.path.join(C.LSS_DIR, f"{tracer}_{cap}_{i}_clustering.ran.fits"), False


def run(name, z0s, nproc, base="", sigma_rel=SIGMA_REL, zmax=ZMAX, sigma_abs=0.0):
    out = N.root(name)
    os.makedirs(out, exist_ok=True)
    fb = os.path.join(out, "blocks.npz")
    if os.path.exists(fb):
        raise SystemExit(f"{fb} exists: the production targets define their own set, use a new name")
    sigmas = [sigma_abs if sigma_abs > 0 else sigma_rel * (1 + z) for z in z0s]      # --sigma-abs: the same width for all windows
    npix, nt, nz = hp.nside2npix(N.NSIDE_MAP), len(TRACERS), int(round(zmax / DZ))
    area512 = hp.nside2pixarea(512, degrees=True)

    # pass 1: footprints and nbar(z)
    rall, pres, fz = np.zeros(npix, np.float32), np.zeros((nt, hp.nside2npix(512)), bool), np.zeros((nt, nz))
    jobs = [(p, it, d, zmax) for it, t in enumerate(TRACERS) for cap in ("NGC", "SGC") for p, d in _files(t, cap)]
    for r in pool_imap(_scan, jobs, min(nproc, len(jobs)), "footprints"):
        if r["is_data"]:
            fz[r["it"]] += r["nz"]
            log(f"{TRACERS[r['it']]}: redshifts {r['zlim'][0]:.3f} to {r['zlim'][1]:.3f}")
        else:
            rall[r["pix"]] += r["w"]
            pres[r["it"], np.unique(r["pix"] >> 4)] = True
    area = pres.sum(1) * area512
    nbar = fz / DZ / area[:, None]                               # per unit z per deg2 of the tracer's footprint
    zc = (np.arange(nz) + 0.5) * DZ
    bias = np.array([bias_ext(t, zc) for t in TRACERS])
    cls512 = (pres * (1 << np.arange(nt))[:, None]).sum(0).astype(np.uint8)
    zc, W, Sreg, K = kernels(z0s, sigmas, nbar, bias)
    q = K.sum(-1) / W.sum(-1)[:, None]                           # [nwin, nclass]
    use = q >= QMIN
    carea = np.bincount(cls512, minlength=1 << nt) * area512
    for it, t in enumerate(TRACERS):
        log(f"{t}: {area[it]:.0f} deg2, {fz[it].sum():.0f} weighted galaxies")
    for k in np.flatnonzero(carea[1:] > 0) + 1:
        log(f"class {'+'.join(t for it, t in enumerate(TRACERS) if k >> it & 1)}: {carea[k]:.0f} deg2")

    # blocks and split
    b = np.flatnonzero(rall > 0).astype(np.int64)
    cell, split = make_split(b)
    if base:                                                     # cells of the older set keep their place
        Bo = np.load(os.path.join(N.root(base), "blocks.npz"))
        uo, io = np.unique(Bo["cell"], return_index=True)
        new = ~np.isin(cell, uo)
        split = Bo["split"][io][np.minimum(np.searchsorted(uo, cell), len(uo) - 1)].astype(np.uint8)
        split[new] = make_split(b[new])[1]
        log(f"split: {len(uo)} cells from set {base}, {len(np.unique(cell[new]))} new cells ({new.mean():.3f} of the blocks)")
    tile = (b >> N.BLK_TILE_SHIFT).astype(np.int32)
    tiles, start, nb = np.unique(tile, return_index=True, return_counts=True)
    np.savez(fb, b=b, ring=hp.nest2ring(N.NSIDE_MAP, b), cell=cell, split=split, tiles=tiles, tile_start=start, tile_nb=nb,
             rall=rall[b], cls=cls512[b >> 4])
    pixarea = hp.nside2pixarea(N.NSIDE_MAP, degrees=True)
    meta = dict(tracer="+".join(TRACERS), tracers=TRACERS, base=base, sigma_rel=sigma_rel, sigma_abs=sigma_abs, zmax=zmax, floor=FLOOR, qmin=QMIN, code=N.code_version(),
                n_blocks=int(len(b)), area_deg2=len(b) * pixarea, n_tiles=int(len(tiles)),
                tracer_area_deg2=dict(zip(TRACERS, area.tolist())), class_area_deg2={str(k): float(carea[k]) for k in range(1 << nt) if carea[k] > 0},
                split_frac={s: float((split == i).mean()) for i, s in enumerate(SPLIT_NAMES)},
                n_cells={s: int(len(np.unique(cell[split == i]))) for i, s in enumerate(SPLIT_NAMES)})
    log(f"{len(b)} blocks, {len(b) * pixarea:.0f} deg2, {len(tiles)} tiles, split {meta['split_frac']}")
    np.savez(os.path.join(out, "target_kernels.npz"), z0=np.array(z0s), sigma=np.array(sigmas), zc=zc, W=W, K=K, q=q, use=use,
             nbar=nbar, bias=bias, class_area=carea, tracers=np.array(TRACERS))

    # pass 2: the sums
    _G.update(z0s=z0s, sigmas=sigmas, zc=zc, bias=bias, cls512=cls512, Sreg=Sreg, use=use)
    nw = len(z0s)
    D, D2, R, R2 = (np.zeros((nw, len(b))) for _ in range(4))
    row = np.full(npix, -1, np.int64)
    row[b] = np.arange(len(b))
    for it, t in enumerate(TRACERS):
        for cap in ("NGC", "SGC"):
            jobs = [(p, it, cap, d) for p, d in _files(t, cap)]
            dsum, ra, rb, rsum = np.zeros(nw), np.zeros((nw, len(b))), np.zeros((nw, len(b))), np.zeros(nw)
            for r in pool_imap(_sum, jobs, min(nproc, len(jobs)), f"sums {t} {cap}"):
                rows = row[r["pix"]]
                m = rows >= 0                                    # a galaxy in a pixel without randoms is not in the set
                rows = rows[m]
                for i in range(nw):
                    if f"a{i}" not in r:
                        continue
                    if r["is_data"]:
                        D[i, rows] += r[f"a{i}"][m]
                        D2[i, rows] += r[f"b{i}"][m]
                        dsum[i] = r[f"a{i}"][m].sum()
                    else:
                        ra[i, rows] += r[f"a{i}"][m]
                        rb[i, rows] += r[f"b{i}"][m]
                        rsum[i] += r[f"a{i}"][m].sum()
            alpha = np.where(rsum > 0, dsum / np.maximum(rsum, 1e-300), 0.0)
            R += alpha[:, None] * ra
            R2 += alpha[:, None] * rb
            log(f"{t} {cap}: weighted galaxies per window {np.round(dsum, 1).tolist()}")

    for i, z in enumerate(z0s):
        r2 = R2[i]
        on = r2 > 0
        r2bar = r2[on].mean()
        r512 = np.bincount(b >> 4, r2, hp.nside2npix(512))[b >> 4] / 16.0
        lmax, chi = lmax_of(z)
        wsum = D[i].sum()
        # the kernel of the target: the classes weighted by their share of the response
        share = np.bincount(cls512[b >> 4], r2, minlength=1 << nt)
        kern = (share[:, None] * K[i] / np.maximum(K[i].sum(-1), 1e-300)[:, None]).sum(0) / share.sum()
        info = dict(z0=z, sigma_z=sigmas[i], tracer="+".join(TRACERS), lmax=lmax, lmin=N.LMIN, chi_mpc_h=chi, rbar=float(r2bar),
                    n_eff=float(wsum ** 2 / D2[i].sum()), sum_w=float(wsum), area_deg2=float(on.sum() * pixarea),
                    classes={str(k): dict(used=bool(use[i, k]), q=float(q[i, k]), share=float(share[k] / share.sum()))
                             for k in range(1 << nt) if carea[k] > 0},
                    kernel_mean_z=float((kern * zc).sum() / kern.sum()),
                    kernel_rms=float(np.sqrt((kern * zc ** 2).sum() / kern.sum() - ((kern * zc).sum() / kern.sum()) ** 2)),
                    kernel_frac_of_W=float((share * q[i]).sum() / share.sum()))
        np.savez(os.path.join(out, f"target_{N.ztag(z)}.npz"), t=((D[i] - R[i]) / r2bar).astype(np.float32),
                 comp=(r512 / r2bar).astype(np.float32), nvar=(D2[i] / r2bar ** 2).astype(np.float32),
                 D=D[i].astype(np.float32), R=R[i].astype(np.float32), R2=r2.astype(np.float32), kernel=kern, zc=zc,
                 info=json.dumps(info))
        meta[N.ztag(z)] = info
        log(f"z0 {z}: sigma {sigmas[i]:.3f}, lmax {lmax}, area {info['area_deg2']:.0f} deg2, N_eff {info['n_eff']:.0f}, kernel mean z "
            f"{info['kernel_mean_z']:.3f} rms {info['kernel_rms']:.3f}, {info['kernel_frac_of_W']:.3f} of W")
    json.dump(meta, open(os.path.join(out, "target.json"), "w"), indent=1)
