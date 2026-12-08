"""Auto- and cross-spectra of the production maps and their cross-spectra with CMB lensing, with NaMaster and with
systematics templates projected out (docs/SIGMA8_PLAN.md, section 1). CPU, environment of scripts/env.sh:

    python -m spherexpump.nn.spectra --name prodw --z0 0.1,0.2,...,1.0 --runs lam0ft_s0,lam3ft_s0 --out <directory>

Area (`--area`): the valid blocks of the set in the training and validation areas (default), in one of the three
areas, or in all of them (the held-out area is in use since 2026-12-02, decision of the user); or the whole-sky maps
of sky.py (`sky`, `skyout` = outside the footprint of the set), cut to the stellar density and dust reddening found
in the training set. Blocks with a mean number of exposures of 18 or more are left out (`--nhits-max`; decision of
the user, 2026-12-02: the deep fields at the ecliptic poles stay in the training but not in the spectra for
sigma_8). There the maps depart from the rest of the sky: per NSIDE-256 pixel the mean of a map is shifted by less
than 0.13 of the pixel rms below 18 exposures, and by 0.2 to 1.75 above 20 (z0 = 0.7 to 1.0), which the linear
deprojection of the exposure map does not take out; 18 is the 98.5th percentile of the training set and removes 2%
of the sky. The NSIDE-2048 blocks are averaged to NSIDE 1024; the mask of a field is the fraction of valid blocks in the pixel (no
apodisation), times, for the spectra with lensing, the binary lensing mask (kappa.py). Fields are band-limited to
l <= LMAX = 1535; the pixel window of NSIDE 1024 is divided out of the map spectra.

Templates projected out of every map (NaMaster deprojection; each is standardised inside the mask):
    nhits     mean number of SPHEREx exposures of the block (baux.npy)
    rms       rms of the noise-scaled spectra of the block (rms.npy)
    valid     fraction of channel-pixels with data
    outlier   fraction of channel-pixels with the OUTLIER / OVERFLOW flags
    stars     log10 of the Gaia stellar density (stars.npy)
    ebv       SFD E(B-V)
    zodi      1 / max(|sin(ecliptic latitude)|, 0.05)
The bias of the deprojection is removed for the auto-spectra and the lensing cross-spectra (first guess of the
true spectrum: the measured one), not for the cross-spectra between two maps. Every spectrum is also stored
without deprojection.

Lensing configurations: `act` (ACT DR6 on the map area inside its mask), `planck` (Planck PR4, the same),
`planck_noact` (Planck outside the ACT mask: independent of `act`). For each the transfer function of the
reconstruction T_b = <C_b(rec, inp)> / <C_b(inp, inp)> from the simulation pairs with the mask of the analysis; the
stored C^{kappa m} are divided by it. The same simulations against the real maps give the scatter of C^{kappa m}
that does not come from the lensing signal correlated with the map (stored per simulation).

Covariances: Gaussian, from NaMaster with the measured spectra (signal and noise): the auto-spectra, the
cross-spectra of every pair of maps of a run, the lensing cross-spectra, and lensing cross against auto. The same
between different windows of a run (`covj_*`: auto with auto, lensing cross with lensing cross, lensing cross with
auto), which gives the covariance of sigma_8 between windows.

`--target 1` (block areas): the DESI target of every window as one more field. The target of target_multi.py is
t = comp x (overdensity that responds to matter with the window W and unit bias), so its field has the mask
cover x comp; its shot noise (`nvar`) is subtracted as a white coupled spectrum. Stored: `cl_tt` (noise subtracted),
`cl_tt_raw`, `n_tt`, `cl_mt` (map x target), `cl_mm_tfoot` (the map on the footprint of the target, completeness
above 0.5), and the Gaussian covariance blocks `tcov_<a>_<b>` between the three (one mask for all of them).
Also the cross-spectra of the targets with the lensing maps, `cl_kt_<c>`, with `cov_kt_<c>` (the covariance uses the
shot noise of the whole footprint).

`--clean-maps <nside>`: no spectra; writes the maps with the templates projected out on the mask `all`, averaged to
NSIDE <nside>, as clean_<name><tag>_<nside>.npz (pictures: scripts/paper/fig_maps.py).

Output <directory>/spectra_<name>.npz; the fits are made locally (spherexpump/nn/sigma8.py)."""
import argparse
import json
import os
import time

import numpy as np

from .. import config as C
from . import common as N
from . import kappa as KP

NSIDE = 1024
LMAX = 1535
EDGES = np.array([30, 46, 62, 78, 94, 110, 135, 160, 185, 210, 235, 260, 285, 310, 360, 410, 460, 510, 560, 610, 660, 710,
                  760, 810, 860, 910, 960, 1010, 1060, 1110, 1210, 1310, 1410, LMAX + 1])
SFD = "/global/cfs/cdirs/cosmo/data/dust/v0_1/maps/SFD_dust_4096_%s.fits"
TEMPLATES = ["nhits", "rms", "valid", "outlier", "stars", "ebv", "zodi"]
KCONF = {"act": ("act_dr6", None), "planck": ("planck_pr4", None), "planck_noact": ("planck_pr4", "act_dr6")}
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:7.0f} s]", *a, flush=True)


def sfd_ebv(ra, dec):
    """SFD E(B-V) at equatorial positions (degrees): nearest pixel of the two Lambert maps."""
    import fitsio
    import healpy as hp
    l, b = hp.Rotator(coord=["C", "G"])(ra, dec, lonlat=True)
    l, b = np.radians(l), np.radians(b)
    out = np.zeros(len(ra), np.float32)
    for cap, north in (("ngp", True), ("sgp", False)):
        img, h = fitsio.read(SFD % cap, header=True)
        n, s = int(h["LAM_NSGP"]), float(h["LAM_SCAL"])
        sel = (b >= 0) if north else (b < 0)
        r = s * np.sqrt(1 - n * np.sin(b[sel]))
        x = np.clip(np.rint(r * np.cos(l[sel]) + h["CRPIX1"] - 1).astype(int), 0, img.shape[1] - 1)
        y = np.clip(np.rint(-n * r * np.sin(l[sel]) + h["CRPIX2"] - 1).astype(int), 0, img.shape[0] - 1)
        out[sel] = img[y, x]
    return out


class Grid:
    """Blocks of the set (NESTED NSIDE 2048) to RING maps at NSIDE 1024."""

    def __init__(self, b, ok):
        import healpy as hp
        self.hp, self.npix = hp, hp.nside2npix(NSIDE)
        self.par, self.ok = (b >> 2)[ok], ok
        self.cnt = np.bincount(self.par, minlength=self.npix).astype(np.float64)
        self.cover = hp.reorder(self.cnt / 4.0, n2r=True)

    def __call__(self, v):
        s = np.bincount(self.par, np.asarray(v, np.float64)[self.ok], self.npix)
        return self.hp.reorder(s / np.maximum(self.cnt, 1.0), n2r=True)


def wmean(x, w):
    return float((x * w).sum() / w.sum())


def full_ell(leff, clb):
    """Band powers to all multipoles 0 .. LMAX (linear between band centres, flat outside)."""
    return np.interp(np.arange(LMAX + 1), leff, clb)


def gcov(nmt, cw, c11, c12, c21, c22, wa, wb):
    """Gaussian covariance of the spectrum of fields (a1, a2) with that of (b1, b2): c11 = C(a1, b1), c12 = C(a1, b2),
    c21 = C(a2, b1), c22 = C(a2, b2), all coupled-level spectra on every multipole."""
    return nmt.gaussian_covariance(cw, 0, 0, 0, 0, [c11], [c12], [c21], [c22], wa, wb=wb)


def clean_maps(a, hp, G, M, T, tnames, maps, z0s, runs):
    """`--clean-maps <nside>`: every map with the templates projected out as NaMaster does it on the mask `all` (least
    squares with the square of the mask as weight, at NSIDE 1024), then averaged to NSIDE <nside> with the mask as
    weight. Writes clean_<set><tag>_<nside>.npz (NESTED): `cover`, `raw_<window>_<run>` and `clean_<window>_<run>`
    (mean taken out, NaN outside the mask), the normalised templates `tmpl_<name>` and the coefficients `alphas`
    [run, window, template]."""
    on = M > 0
    low = lambda x: hp.ud_grade(np.where(on, x, 0.0) * M, a.clean_maps, order_in="RING", order_out="NESTED")
    cover = low(np.ones_like(M))
    down = lambda x: np.where(cover > 0, low(x) / np.maximum(cover, 1e-6), np.nan).astype(np.float32)
    Tc = []
    for t in tnames:
        x = np.where(on, T[t] - wmean(T[t], M), 0.0)
        Tc.append(x / np.sqrt(wmean(x ** 2, M)))
    w2 = M ** 2
    A = np.array([[(w2 * ti * tj).sum() for tj in Tc] for ti in Tc])
    out = dict(nside=a.clean_maps, cover=cover.astype(np.float32), templates=np.array(tnames), z0=np.array(z0s), runs=np.array(runs),
               template_cov=A / w2.sum())
    for t, x in zip(tnames, Tc):
        out[f"tmpl_{t}"] = down(x)
    alphas, varfrac = np.zeros((len(runs), len(z0s), len(tnames))), np.zeros((len(runs), len(z0s)))
    for ir, r in enumerate(runs):
        for iz, z in enumerate(z0s):
            x = G(maps[r, z])
            x = np.where(on, x - wmean(x, M), 0.0)
            al = np.linalg.solve(A, np.array([(w2 * t * x).sum() for t in Tc]))
            clean = x - sum(c * t for c, t in zip(al, Tc))
            alphas[ir, iz], varfrac[ir, iz] = al, 1.0 - wmean(clean ** 2, w2) / wmean(x ** 2, w2)
            out[f"raw_{N.ztag(z)}_{r}"], out[f"clean_{N.ztag(z)}_{r}"] = down(x), down(clean)
            say(f"{r} z0 = {z}: coefficients {al.round(5).tolist()}, fraction of the variance taken out {varfrac[ir, iz]:.4f}")
    out.update(alphas=alphas, varfrac=varfrac)
    os.makedirs(a.out, exist_ok=True)
    f = os.path.join(a.out, f"clean_{a.name}{a.tag}_{a.clean_maps}.npz")
    np.savez(f, **out)
    say(f"wrote {f}")


def run(a):
    import healpy as hp
    import pymaster as nmt

    root = N.root(a.name)
    z0s, runs = [float(z) for z in a.z0.split(",")], a.runs.split(",")
    B = np.load(os.path.join(root, "blocks.npz"))
    baux = np.load(os.path.join(root, "baux.npy"))
    okset = N.block_valid(root, baux)
    npix2 = hp.nside2npix(N.NSIDE_MAP)
    maps = {}
    if a.area in ("sky", "skyout"):                                          # whole-sky maps of sky.py
        from .sky import sky_dir
        sd = sky_dir(a.name)
        va = np.load(os.path.join(sd, "valid.npy"))
        b = np.flatnonzero(va > 0).astype(np.int64)
        t_valid, t_nhits, t_rms = va[b], np.load(os.path.join(sd, "nhits.npy"))[b], np.load(os.path.join(sd, "rms.npy"))[b]
        t_outl = np.zeros(len(b), np.float32)
        star = np.load(os.path.join(sd, "star_map_nside128.npy")).astype(np.float64)
        t_stars = np.empty(len(b), np.float32)
        for lo in range(0, len(b), 1 << 22):
            th, ph = hp.pix2ang(N.NSIDE_MAP, b[lo:lo + (1 << 22)], nest=True)
            t_stars[lo:lo + (1 << 22)] = np.log10(np.maximum(hp.get_interp_val(star, th, ph, nest=True), 10.0))
        inset, bad = np.zeros(npix2, bool), np.zeros(npix2, bool)
        inset[B["b"]] = True
        bad[B["b"][~okset & (baux[:, 1] >= 0.5)]] = True                     # anomalous patches of the set
        ok = (t_valid >= 0.5) & ~bad[b]
        if a.area == "skyout":
            ok &= ~inset[b]
        for r in runs:
            for z in z0s:
                m = np.load(os.path.join(sd, f"map_{N.ztag(z)}_{r}.npy"))[b]
                ok &= np.isfinite(m)
                maps[r, z] = m
    else:                                                                    # the blocks of the set, by area
        b = B["b"]
        sel = dict(trainval=B["split"] < 2, train=B["split"] == 0, val=B["split"] == 1, test=B["split"] == 2, all=np.ones(len(b), bool))[a.area]
        ok = okset & sel
        t_valid, t_nhits, t_outl, t_stars, t_rms = baux[:, 1], baux[:, 2], baux[:, 3], baux[:, 0], np.load(os.path.join(root, "rms.npy"))
        for r in runs:
            for z in z0s:
                m = np.load(os.path.join(root, "runs", f"{N.ztag(z)}_{r}", "map.npy"))
                ok &= np.isfinite(m)
                maps[r, z] = m
    ra, dec = hp.pix2ang(N.NSIDE_MAP, b, nest=True, lonlat=True)
    ebv = sfd_ebv(ra, dec)
    if a.area in ("sky", "skyout"):                                          # stay inside the conditions of the training set
        rs, ds = hp.pix2ang(N.NSIDE_MAP, B["b"][okset][::50], nest=True, lonlat=True)
        lim_s, lim_e = float(np.percentile(baux[okset, 0], 99.9)), float(np.percentile(sfd_ebv(rs, ds), 99.9))
        cut = (t_stars <= lim_s) & (ebv <= lim_e)
        say(f"sky: {int(ok.sum())} valid blocks; inside log10 stellar density <= {lim_s:.2f} and E(B-V) <= {lim_e:.3f} (99.9th percentiles of the "
            f"training set): {int((ok & cut).sum())}")
        ok &= cut
    if a.nhits_max > 0:                                                      # the deep fields at the ecliptic poles (see the module text)
        deep = t_nhits >= a.nhits_max
        say(f"blocks with a mean number of exposures of {a.nhits_max:g} or more, left out: {int((ok & deep).sum())} "
            f"({(ok & deep).sum() * hp.nside2pixarea(N.NSIDE_MAP, degrees=True):.0f} deg2)")
        ok &= ~deep
    if a.jk_count:
        if not 0 <= a.jk_delete < a.jk_count or a.jk_count < 2:
            raise ValueError("specify a valid --jk-delete region and --jk-count >= 2")
        # Equal numbers of accepted native pixels in contiguous runs of NESTED order.
        rows = np.flatnonzero(ok)
        if np.any(np.diff(b[rows]) < 0):
            rows = rows[np.argsort(b[rows])]
        lo, hi = len(rows) * a.jk_delete // a.jk_count, len(rows) * (a.jk_delete + 1) // a.jk_count
        ok[rows[lo:hi]] = False
    elif a.jk_delete != -1:
        raise ValueError("--jk-delete requires --jk-count")
    G = Grid(b, ok)
    M = G.cover
    area = hp.nside2pixarea(NSIDE, degrees=True)
    say(f"set {a.name}, area {a.area}: {ok.sum()} valid blocks, {M.sum() * area:.0f} deg2; {len(z0s)} windows x {len(runs)} runs")

    # ---- templates on the blocks
    elat = hp.Rotator(coord=["C", "E"])(ra, dec, lonlat=True)[1]
    tb = dict(nhits=t_nhits, rms=t_rms, valid=t_valid, outlier=t_outl, stars=t_stars,
              ebv=ebv, zodi=1.0 / np.maximum(np.abs(np.sin(np.radians(elat))), 0.05))
    tnames = [t for t in TEMPLATES if t not in a.skip.split(",")]
    for t in list(tnames):
        v = tb[t][ok]
        say(f"template {t}: percentiles 1/50/99 on the blocks {np.percentile(v, [1, 50, 99]).round(4).tolist()}, rms {v.std():.3g}")
        if not v.std() > 0:                                                  # e.g. `outlier` in a set cached without the pipeline flags
            say(f"template {t} is constant on this set: left out")
            tnames.remove(t)
    T = {t: G(tb[t]) for t in tnames}
    gb = hp.Rotator(coord=["C", "G"])(ra[ok][::997], dec[ok][::997], lonlat=True)[1]
    say(f"check of the dust map: correlation of E(B-V) with 1 / sin|b| {np.corrcoef(tb['ebv'][ok][::997], 1 / np.abs(np.sin(np.radians(gb))))[0, 1]:.3f}")

    if a.clean_maps:                                                         # pictures only: no spectra
        return clean_maps(a, hp, G, M, T, tnames, maps, z0s, runs)

    # ---- masks
    masks = {"all": M}
    kmask = {}
    for src in ("act_dr6", "planck_pr4"):
        km = np.load(os.path.join(KP.kdir(src), "mask.npy")) > KP.MASK_THR[src]
        kmask[src] = hp.reorder(km.reshape(-1, 4).all(1).astype(np.float64), n2r=True)
        kmask[src + "_any"] = hp.reorder(km.reshape(-1, 4).any(1).astype(np.float64), n2r=True)
    for c, (src, veto) in KCONF.items():
        masks[c] = M * kmask[src] * (1.0 - kmask[veto + "_any"] if veto else 1.0)
    for c, w in masks.items():
        say(f"mask {c}: {w.sum() * area:.0f} deg2 (sky fraction {w.mean():.4f})")

    bins = nmt.NmtBin.from_edges(EDGES[:-1], EDGES[1:])
    leff = bins.get_effective_ells()
    nb = len(leff)
    pw = hp.pixwin(NSIDE)[:LMAX + 1]
    fmask = {c: nmt.NmtField(w, None, spin=0, lmax=LMAX, n_iter_mask=1) for c, w in masks.items()}                  # no beam
    fmask_b = {c: nmt.NmtField(w, None, spin=0, lmax=LMAX, beam=pw, n_iter_mask=1) for c, w in masks.items()}      # map fields
    W_mm = {c: nmt.NmtWorkspace.from_fields(fmask_b[c], fmask_b[c], bins) for c in masks}
    W_km = {c: nmt.NmtWorkspace.from_fields(fmask[c], fmask_b[c], bins) for c in KCONF}
    W_kk = {c: nmt.NmtWorkspace.from_fields(fmask[c], fmask[c], bins) for c in KCONF}
    say("coupling matrices done")
    dec_ = lambda w, pcl, bias=None: w.decouple_cell(np.atleast_2d(pcl), cl_bias=None if bias is None else np.atleast_2d(bias))[0]
    acl = lambda x, y: hp.alm2cl(x, y, lmax=LMAX)
    out = dict(z0=np.array(z0s), runs=np.array(runs), edges=EDGES, leff=leff, templates=np.array(tnames), lmax=LMAX, nside=NSIDE,
               configs=np.array(list(masks)), area_deg2=np.array([masks[c].sum() * area for c in masks]),
               fsky=np.array([masks[c].mean() for c in masks]), fsky2=np.array([(masks[c] ** 2).mean() for c in masks]))
    for c in masks:
        out[f"bpw_mm_{c}"] = W_mm[c].get_bandpower_windows()[0, :, 0, :].astype(np.float32)
    for c in KCONF:
        out[f"bpw_km_{c}"] = W_km[c].get_bandpower_windows()[0, :, 0, :].astype(np.float32)

    # ---- lensing data
    l_, m_ = hp.Alm.getlm(LMAX)
    cut = hp.Alm.getidx(KP.LMAX, l_, m_)
    kmap = lambda x: hp.alm2map(np.ascontiguousarray(x[cut]), NSIDE, lmax=LMAX, pol=False)
    kdat = {src: kmap(KP.load(src)[0]) for src in ("act_dr6", "planck_pr4")}
    ids = {src: KP.load(src)[3]["sims"][:a.nsim] for src in ("act_dr6", "planck_pr4")}
    kcen = lambda x, w: np.where(w > 0, x - wmean(x, w), 0.0)
    kalm = lambda x, w: hp.map2alm(kcen(x, w) * w, lmax=LMAX, iter=0)
    fk = {c: nmt.NmtField(masks[c], [kcen(kdat[src], masks[c])], lmax=LMAX, n_iter=0, n_iter_mask=0) for c, (src, _) in KCONF.items()}
    kd = {c: fk[c].alm[0].copy() for c in KCONF}
    cl_km, cl_km0 = ({c: np.zeros((len(runs), len(z0s), nb)) for c in KCONF} for _ in range(2))
    cl_kk = {c: dec_(W_kk[c], acl(kd[c], kd[c])) for c in KCONF}

    # ---- map fields per mask: alm with and without deprojection, auto-spectra, deprojection bias
    nz, nr, nt = len(z0s), len(runs), len(tnames)
    alm, alm0 = {}, {}                                                       # [config][run index, window index]
    cl_auto, cl_auto0, dbias_frac, alphas, varfrac = (dict() for _ in range(5))
    rt = np.zeros((nr, nz, nt, nb))                                          # correlation of the raw map with each template, mask `all`
    for c, w in masks.items():
        on = w > 0
        Tc = []
        for t in tnames:
            x = np.where(on, T[t] - wmean(T[t], w), 0.0)
            Tc.append(x / np.sqrt(wmean(x ** 2, w)))
        if c == "all":
            talm = [hp.map2alm(x * w, lmax=LMAX, iter=0) for x in Tc]
            tt = np.array([bins.bin_cell(np.atleast_2d(acl(x, x)))[0] for x in talm])
        alm[c], alm0[c] = np.zeros((nr, nz, hp.Alm.getsize(LMAX)), np.complex128), np.zeros((nr, nz, hp.Alm.getsize(LMAX)), np.complex128)
        cl_auto[c], cl_auto0[c], dbias_frac[c] = (np.zeros((nr, nz, nb)) for _ in range(3))
        alphas[c], varfrac[c] = np.zeros((nr, nz, nt)), np.zeros((nr, nz))
        for ir, r in enumerate(runs):
            for iz, z in enumerate(z0s):
                x = G(maps[r, z])
                x = np.where(on, x - wmean(x, w), 0.0)
                f0 = nmt.NmtField(w, [x], lmax=LMAX, beam=pw, n_iter=0, n_iter_mask=0)
                alm0[c][ir, iz] = f0.alm[0]
                p0 = acl(f0.alm[0], f0.alm[0])
                cl_auto0[c][ir, iz] = dec_(W_mm[c], p0)
                if nt:
                    f = nmt.NmtField(w, [x], templates=[[t] for t in Tc], lmax=LMAX, beam=pw, n_iter=0, n_iter_mask=0)
                    alm[c][ir, iz] = f.alm[0]
                    p = acl(f.alm[0], f.alm[0])
                    first = dec_(W_mm[c], p)
                    db = nmt.deprojection_bias(f, f, np.atleast_2d(full_ell(leff, first) * pw ** 2), n_iter=0)[0] if a.dbias else None
                    cl_auto[c][ir, iz] = dec_(W_mm[c], p, db)
                    dbias_frac[c][ir, iz] = cl_auto[c][ir, iz] / first - 1.0
                    alphas[c][ir, iz] = np.ravel(f.alphas)[:nt]
                    clean = x - sum(al * t for al, t in zip(alphas[c][ir, iz], Tc))
                    varfrac[c][ir, iz] = 1.0 - wmean(clean ** 2, w ** 2) / wmean(x ** 2, w ** 2)
                    if c in KCONF:                                           # lensing cross-spectrum on this mask
                        pk = acl(kd[c], f.alm[0])
                        dbk = nmt.deprojection_bias(fk[c], f, np.atleast_2d(full_ell(leff, dec_(W_km[c], pk)) * pw), n_iter=0)[0] if a.dbias else None
                        cl_km[c][ir, iz] = dec_(W_km[c], pk, dbk)
                    if c == "all":
                        p0b = bins.bin_cell(np.atleast_2d(p0))[0]
                        for k in range(nt):
                            rt[ir, iz, k] = bins.bin_cell(np.atleast_2d(acl(f0.alm[0], talm[k])))[0] / np.sqrt(p0b * tt[k])
                    del f
                else:
                    alm[c][ir, iz], cl_auto[c][ir, iz] = alm0[c][ir, iz], cl_auto0[c][ir, iz]
                    if c in KCONF:
                        cl_km[c][ir, iz] = dec_(W_km[c], acl(kd[c], f0.alm[0]))
                if c in KCONF:
                    cl_km0[c][ir, iz] = dec_(W_km[c], acl(kd[c], f0.alm[0]))
                del f0
            say(f"mask {c}, run {r}: fields done; auto-spectrum with / without deprojection, first band, per window "
                f"{(cl_auto[c][ir, :, 0] / cl_auto0[c][ir, :, 0]).round(3).tolist()}")
        out[f"cl_auto_{c}"], out[f"cl_auto_raw_{c}"], out[f"dbias_frac_{c}"], out[f"alphas_{c}"] = cl_auto[c], cl_auto0[c], dbias_frac[c], alphas[c]
        out[f"varfrac_{c}"] = varfrac[c]
    out["template_corr"] = rt

    # ---- all pairs of maps of a run, mask `all`
    cl_mm, cl_mm0 = np.zeros((nr, nz, nz, nb)), np.zeros((nr, nz, nz, nb))
    for ir in range(nr):
        for i in range(nz):
            for j in range(i, nz):
                cl_mm[ir, i, j] = cl_mm[ir, j, i] = cl_auto["all"][ir, i] if i == j else dec_(W_mm["all"], acl(alm["all"][ir, i], alm["all"][ir, j]))
                cl_mm0[ir, i, j] = cl_mm0[ir, j, i] = dec_(W_mm["all"], acl(alm0["all"][ir, i], alm0["all"][ir, j]))
    out["cl_mm"], out["cl_mm_raw"] = cl_mm, cl_mm0
    if nr > 1:                                                               # the two maps of a window against each other
        out["cl_runs"] = np.array([dec_(W_mm["all"], acl(alm["all"][0, i], alm["all"][1, i])) for i in range(nz)])
    say("map spectra done")

    # ---- the DESI target of every window as a field (`--target 1`): auto-spectrum without its shot noise, cross-spectrum
    # with the map, the auto-spectrum of the map on the footprint of the target, and their Gaussian covariance
    if a.target:
        if a.area in ("sky", "skyout"):
            raise SystemExit("--target needs the blocks of the set (an area inside the footprint)")
        opix = hp.nside2pixarea(NSIDE)
        cl_tt, cl_tt_raw, n_tt, area_t = np.zeros((nz, nb)), np.zeros((nz, nb)), np.zeros((nz, nb)), np.zeros(nz)
        cl_mt, cl_mmt = np.zeros((nr, nz, nb)), np.zeros((nr, nz, nb))
        bpw_tt = np.zeros((nz, nb, LMAX + 1), np.float32)
        tcov = {k: np.zeros((nr, nz, nb, nb), np.float32) for k in ("mt_mt", "mm_mm", "tt_tt", "mt_mm", "mt_tt", "mm_tt")}
        for iz, z in enumerate(z0s):
            Tz = np.load(os.path.join(root, f"target_{N.ztag(z)}.npz"))
            gcomp = G(Tz["comp"])                                            # mean completeness of the valid blocks of a pixel
            wt = M * gcomp                                                   # t = comp x overdensity: the mask of the target field
            wm = M * (gcomp > 0.5)                                           # the map on the footprint of the target
            dl = np.where(gcomp > 1e-3, G(Tz["t"]) / np.maximum(gcomp, 1e-3), 0.0)
            dl = np.where(wt > 0, dl - wmean(dl, wt), 0.0)
            # shot noise: the masked map is the sum of t over the valid blocks of a pixel / 4, so its variance is the sum of nvar / 16
            nvar_pix = np.bincount(G.par, np.asarray(Tz["nvar"], np.float64)[ok], G.npix) / 16.0
            nl = np.full(LMAX + 1, opix * nvar_pix.mean())                   # coupled noise spectrum (white)
            ft = nmt.NmtField(wt, [dl], lmax=LMAX, beam=pw, n_iter=0, n_iter_mask=1)
            fmk = nmt.NmtField(wm, None, spin=0, lmax=LMAX, n_iter_mask=1)
            w_tt = nmt.NmtWorkspace.from_fields(ft, ft, bins)
            ptt = acl(ft.alm[0], ft.alm[0])
            cl_tt[iz], cl_tt_raw[iz] = dec_(w_tt, ptt, nl), dec_(w_tt, ptt)
            n_tt[iz] = cl_tt_raw[iz] - cl_tt[iz]
            area_t[iz] = wm.sum() * area
            bpw_tt[iz] = w_tt.get_bandpower_windows()[0, :, 0, :]
            on = wm > 0
            Tc = []
            for t in tnames:
                x = np.where(on, T[t] - wmean(T[t], wm), 0.0)
                Tc.append(x / np.sqrt(wmean(x ** 2, wm)))
            cw = nmt.NmtCovarianceWorkspace.from_fields(fmk, fmk, fmk, fmk)   # one mask for all blocks: the completeness is close to 1
            w_mm = w_mt = None
            for ir, r in enumerate(runs):
                x = G(maps[r, z])
                x = np.where(on, x - wmean(x, wm), 0.0)
                fm = nmt.NmtField(wm, [x], templates=[[t] for t in Tc] if nt else None, lmax=LMAX, beam=pw, n_iter=0, n_iter_mask=1)
                if w_mm is None:
                    w_mm, w_mt = nmt.NmtWorkspace.from_fields(fm, fm, bins), nmt.NmtWorkspace.from_fields(fm, ft, bins)
                pmm, pmt = acl(fm.alm[0], fm.alm[0]), acl(fm.alm[0], ft.alm[0])
                first = dec_(w_mm, pmm)
                db = nmt.deprojection_bias(fm, fm, np.atleast_2d(full_ell(leff, first) * pw ** 2), n_iter=0)[0] if (a.dbias and nt) else None
                cl_mmt[ir, iz] = dec_(w_mm, pmm, db)
                cl_mt[ir, iz] = dec_(w_mt, pmt)                              # no deprojection bias for the cross-spectrum
                fmm = full_ell(leff, cl_mmt[ir, iz]) * pw ** 2
                ftt = full_ell(leff, cl_tt[iz]) * pw ** 2 + nl               # with the shot noise
                fmt = full_ell(leff, cl_mt[ir, iz]) * pw ** 2
                tcov["mt_mt"][ir, iz] = gcov(nmt, cw, fmm, fmt, fmt, ftt, w_mt, w_mt)
                tcov["mm_mm"][ir, iz] = gcov(nmt, cw, fmm, fmm, fmm, fmm, w_mm, w_mm)
                tcov["tt_tt"][ir, iz] = gcov(nmt, cw, ftt, ftt, ftt, ftt, w_tt, w_tt)
                tcov["mt_mm"][ir, iz] = gcov(nmt, cw, fmm, fmm, fmt, fmt, w_mt, w_mm)
                tcov["mt_tt"][ir, iz] = gcov(nmt, cw, fmt, fmt, ftt, ftt, w_mt, w_tt)
                tcov["mm_tt"][ir, iz] = gcov(nmt, cw, fmt, fmt, fmt, fmt, w_mm, w_tt)
                del fm
            hi = leff > 900
            say(f"target z0 = {z}: footprint {area_t[iz]:.0f} deg2; shot noise / auto-spectrum at l > 900: {(n_tt[iz][hi] / cl_tt_raw[iz][hi]).mean():.3f}; "
                f"correlation map x target / sqrt(auto auto - noise), bands 3 to 8, per run "
                f"{[round(float((cl_mt[ir, iz, 3:8] / np.sqrt(np.abs(cl_mmt[ir, iz, 3:8] * cl_tt[iz, 3:8]))).mean()), 3) for ir in range(nr)]}")
            del ft, fmk, cw, w_tt, w_mm, w_mt
        out.update(cl_tt=cl_tt, cl_tt_raw=cl_tt_raw, n_tt=n_tt, cl_mt=cl_mt, cl_mm_tfoot=cl_mmt, area_tfoot=area_t, bpw_tt=bpw_tt)
        for k, v in tcov.items():
            out[f"tcov_{k}"] = v
        say("target spectra done")

    # ---- lensing simulations: transfer function, and the scatter of the cross-spectra with the real maps
    del fk
    tnum, tden, sims = ({c: [] for c in KCONF} for _ in range(3))
    for src in ("act_dr6", "planck_pr4"):
        for n_, i in enumerate(ids[src]):
            rec, inp = (kmap(x) for x in KP.sim(src, i))
            for c in [c for c in KCONF if KCONF[c][0] == src]:
                ar, ai = kalm(rec, masks[c]), kalm(inp, masks[c])
                tnum[c].append(dec_(W_kk[c], acl(ar, ai)))
                tden[c].append(dec_(W_kk[c], acl(ai, ai)))
                sims[c].append([[dec_(W_km[c], acl(ar, alm[c][ir, iz])) for iz in range(nz)] for ir in range(nr)])
            if n_ % 20 == 0:
                say(f"{src}: simulation {n_ + 1} of {len(ids[src])}")
    for c in KCONF:
        num, den = np.array(tnum[c]), np.array(tden[c])
        Tb = num.mean(0) / den.mean(0)
        Te = (num / den).std(0, ddof=1) / np.sqrt(len(num)) if len(num) > 1 else np.zeros(nb)
        out[f"transfer_{c}"], out[f"transfer_err_{c}"], out[f"ckk_input_{c}"] = Tb, Te, den.mean(0)
        out[f"cl_km_{c}"], out[f"cl_km_raw_{c}"], out[f"cl_kk_{c}"] = cl_km[c] / Tb, cl_km0[c] / Tb, cl_kk[c]
        out[f"cl_km_sims_{c}"] = (np.array(sims[c]) / Tb).astype(np.float32)            # [nsim, nrun, nwindow, nband]
        say(f"{c}: transfer function, first bands {Tb[:8].round(3).tolist()} (+- {Te[:8].round(3).tolist()})")

    # ---- Gaussian covariances
    if a.cov:
        cw_mm = nmt.NmtCovarianceWorkspace.from_fields(fmask["all"], fmask["all"], fmask["all"], fmask["all"])
        cw_k = {c: nmt.NmtCovarianceWorkspace.from_fields(fmask[c], fmask[c], fmask[c], fmask[c]) for c in KCONF}
        cw_x = {c: nmt.NmtCovarianceWorkspace.from_fields(fmask[c], fmask[c], fmask["all"], fmask["all"]) for c in KCONF}
        say("covariance workspaces done")
        gc = lambda cw, c11, c12, c21, c22, wa, wb: nmt.gaussian_covariance(cw, 0, 0, 0, 0, [c11], [c12], [c21], [c22], wa, wb=wb)
        Fm = np.array([[[full_ell(leff, cl_mm[ir, i, j]) * pw ** 2 for j in range(nz)] for i in range(nz)] for ir in range(nr)])
        cov_auto, cov_cross = np.zeros((nr, nz, nb, nb)), np.zeros((nr, nz, nz, nb, nb))
        for ir in range(nr):
            for i in range(nz):
                cov_auto[ir, i] = gc(cw_mm, Fm[ir, i, i], Fm[ir, i, i], Fm[ir, i, i], Fm[ir, i, i], W_mm["all"], W_mm["all"])
                for j in range(i + 1, nz):
                    cov_cross[ir, i, j] = cov_cross[ir, j, i] = gc(cw_mm, Fm[ir, i, i], Fm[ir, i, j], Fm[ir, i, j], Fm[ir, j, j], W_mm["all"], W_mm["all"])
        out["cov_auto"], out["cov_cross"] = cov_auto, cov_cross
        for c in KCONF:
            Fk = full_ell(leff, cl_kk[c])
            cov_km, cov_km_mm = np.zeros((nr, nz, nb, nb)), np.zeros((nr, nz, nb, nb))
            for ir in range(nr):
                for i in range(nz):
                    fkm = full_ell(leff, cl_km[c][ir, i]) * pw                           # as measured (with the transfer function)
                    fmm = full_ell(leff, cl_auto[c][ir, i]) * pw ** 2
                    cov_km[ir, i] = gc(cw_k[c], Fk, fkm, fkm, fmm, W_km[c], W_km[c])
                    cov_km_mm[ir, i] = gc(cw_x[c], fkm, fkm, Fm[ir, i, i], Fm[ir, i, i], W_km[c], W_mm["all"])
            Tb = out[f"transfer_{c}"]
            out[f"cov_km_{c}"] = cov_km / np.outer(Tb, Tb)
            out[f"cov_km_mm_{c}"] = cov_km_mm / Tb[:, None]
        # ---- blocks between different windows of a run (for the covariance of sigma_8 between windows). All map spectra
        # here are those of the mask `all`, also for the same window, so that the blocks form one consistent matrix.
        Fkm = {c: np.array([[full_ell(leff, cl_km[c][ir, i]) * pw for i in range(nz)] for ir in range(nr)]) for c in KCONF}
        jmm = np.zeros((nr, nz, nz, nb, nb), np.float32)
        jkk = {c: np.zeros((nr, nz, nz, nb, nb), np.float32) for c in KCONF}
        jkm = {c: np.zeros((nr, nz, nz, nb, nb), np.float32) for c in KCONF}
        for ir in range(nr):
            for i in range(nz):
                for j in range(nz):
                    if j >= i:                                           # cov(C^ii, C^jj), symmetric under exchange with transposition
                        jmm[ir, i, j] = gc(cw_mm, Fm[ir, i, j], Fm[ir, i, j], Fm[ir, i, j], Fm[ir, i, j], W_mm["all"], W_mm["all"])
                        jmm[ir, j, i] = jmm[ir, i, j].T
                    for c in KCONF:
                        Fk = full_ell(leff, cl_kk[c])
                        if j >= i:                                       # cov(C^{kappa i}, C^{kappa j})
                            jkk[c][ir, i, j] = gc(cw_k[c], Fk, Fkm[c][ir, j], Fkm[c][ir, i], Fm[ir, i, j], W_km[c], W_km[c]) / np.outer(out[f"transfer_{c}"], out[f"transfer_{c}"])
                            jkk[c][ir, j, i] = jkk[c][ir, i, j].T
                        # cov(C^{kappa i}, C^jj)
                        jkm[c][ir, i, j] = gc(cw_x[c], Fkm[c][ir, j], Fkm[c][ir, j], Fm[ir, i, j], Fm[ir, i, j], W_km[c], W_mm["all"]) / out[f"transfer_{c}"][:, None]
        out["covj_mm"] = jmm
        for c in KCONF:
            out[f"covj_kk_{c}"], out[f"covj_km_{c}"] = jkk[c], jkm[c]
        say("covariances done")
    # ---- the DESI targets against lensing (`--target 1`): the same estimator as for the maps, no templates
    if a.target:
        ckt = {c: np.zeros((nz, nb)) for c in KCONF}
        cov_kt = {c: np.zeros((nz, nb, nb), np.float32) for c in KCONF}
        for iz, z in enumerate(z0s):
            Tz = np.load(os.path.join(root, f"target_{N.ztag(z)}.npz"))
            gcomp = G(Tz["comp"])
            dl0 = np.where(gcomp > 1e-3, G(Tz["t"]) / np.maximum(gcomp, 1e-3), 0.0)
            for c in KCONF:
                wtc = masks[c] * gcomp                                       # target mask inside the lensing mask
                dl = np.where(wtc > 0, dl0 - wmean(dl0, wtc), 0.0)
                ft = nmt.NmtField(wtc, [dl], lmax=LMAX, beam=pw, n_iter=0, n_iter_mask=1)
                w_kt = nmt.NmtWorkspace.from_fields(fmask[c], ft, bins)
                Tb = out[f"transfer_{c}"]
                ckt[c][iz] = dec_(w_kt, acl(kd[c], ft.alm[0])) / Tb
                if a.cov:
                    nvar_pix = np.bincount(G.par, np.asarray(Tz["nvar"], np.float64)[ok], G.npix) / 16.0
                    ftt = full_ell(leff, out["cl_tt"][iz]) * pw ** 2 + hp.nside2pixarea(NSIDE) * nvar_pix.mean()
                    fkt = full_ell(leff, ckt[c][iz] * Tb) * pw
                    cov_kt[c][iz] = gcov(nmt, cw_k[c], full_ell(leff, cl_kk[c]), fkt, fkt, ftt, w_kt, w_kt) / np.outer(Tb, Tb)
                del ft, w_kt
            say(f"target z0 = {z} x lensing done")
        for c in KCONF:
            out[f"cl_kt_{c}"], out[f"cov_kt_{c}"] = ckt[c], cov_kt[c]
    os.makedirs(a.out, exist_ok=True)
    f = os.path.join(a.out, f"spectra_{a.name}{a.tag}" + (f"_jk{a.jk_delete:03d}of{a.jk_count:03d}" if a.jk_count else "") + ".npz")
    np.savez(f, meta=json.dumps(dict(vars(a), code=N.code_version(), nsim={s: len(v) for s, v in ids.items()})), **out)
    say(f"wrote {f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="prodw")
    ap.add_argument("--z0", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    ap.add_argument("--runs", default="lam0ft_s0,lam3ft_s0")
    ap.add_argument("--out", default=os.path.join(C.OUT_ROOT, "nn", "prodw", "runs", "spectra"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--area", default="trainval", choices=["trainval", "train", "val", "test", "all", "sky", "skyout"],
                    help="blocks of the set by area (all = training, validation and held-out areas), or the whole-sky maps of sky.py "
                         "(sky; skyout = outside the footprint of the set)")
    ap.add_argument("--nhits-max", type=float, default=18.0, help="blocks with this mean number of SPHEREx exposures or more are left out "
                    "(the deep fields); 0: no cut")
    ap.add_argument("--nsim", type=int, default=100, help="simulation pairs per lensing map (transfer function, scatter)")
    ap.add_argument("--skip", default="", help="templates left out of the deprojection, e.g. zodi,ebv")
    ap.add_argument("--dbias", type=int, default=1, help="0: no deprojection bias")
    ap.add_argument("--jk-count", type=int, default=0, help="number of equal-area regions in the accepted footprint")
    ap.add_argument("--jk-delete", type=int, default=-1, help="omit this region before estimating the spectra and transfer")
    ap.add_argument("--target", type=int, default=0, help="1: also the DESI target of every window as a field (auto-spectrum without shot "
                    "noise, cross-spectrum with the map, covariance); block areas only")
    ap.add_argument("--cov", type=int, default=1, help="0: no Gaussian covariances")
    ap.add_argument("--clean-maps", type=int, default=0, help="NSIDE: no spectra; write the maps with the templates projected out, at "
                    "this resolution (for pictures)")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
