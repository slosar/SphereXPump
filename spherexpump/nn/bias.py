"""Bias of the DESI clustering tracers against redshift, from the angular auto-spectra of the
galaxies weighted with Gaussian windows in redshift.

    python -m spherexpump.nn.bias run --tracer LRG                                      # one GPU
    python -m spherexpump.nn.bias fit <directory with bias_<tracer>.npz> [out.json]     # numpy + CAMB

Windows: G_j(z) = exp(-(z - z_j)^2 / 2 sigma^2), centres 2 sigma apart and at least 2 sigma
inside the redshift limits of the tracer (`windows`). Gaussian rather than top-hat slices (user,
2026-11-24): a window with hard edges rings in l and neither the Limber approximation nor CAMB
handles it well.

run: every tracer on its own footprint (the NSIDE-2048 pixels with randoms, both caps). Window j
has the field t_j = (D_j - R_j) / Rbar_j, with D the sum of WEIGHT x G_j over the galaxies and R
the same over the randoms, scaled to the galaxies per cap. The sums over modes come from
kernel.ModeSums, with a delete-one-cell jackknife (NSIDE-8 cells). The spectrum of a window is

    C_j(band) = (sum |a_j|^2 / modes - Q_j / 4 pi) x 4 pi Omega_pix / W_j,

Q_j = sum over pixels of (sum (w G)^2 of the galaxies + alpha^2 sum (w G)^2 of the randoms)
/ Rbar_j^2 (shot noise of galaxies and randoms) and W_j = sum over pixels of (R_j^2 - alpha^2
sum (w G)^2 of the randoms) / Rbar_j^2, the sum of the squared completeness without the
Poisson term of the randoms.

fit: the model of a window is b^2 A + b B + C0 per band: A the spectrum of the matter (cold dark
matter + baryons, halofit) seen through n(z) x G_j(z), B and C0 the cross and auto terms of the
redshift-space distortion, all from CAMB without the Limber approximation at low l. No
magnification. b is fitted over the bands with l <= kmax x chi(z), with diagonal jackknife
errors, and then smoothed over redshift with a quadratic in z per tracer."""
import argparse
import glob
import json
import os

import numpy as np

from . import common as N

DZ_FINE = 0.005
# tracer: zmin, zmax of the clustering catalogue, sigma of the Gaussian windows
TRACERS = {"BGS_BRIGHT": (0.01, 0.5, 0.03), "LRG": (0.4, 1.1, 0.03), "ELG_LOPnotqso": (0.8, 1.6, 0.04), "QSO": (0.8, 2.1, 0.06),
           "QSO_z35": (0.8, 3.5, 0.06)}
CATALOGUE = {"QSO_z35": "QSO"}         # a second measurement of a tracer over another range: the catalogue it is made from
KMAX_FIT = (0.4, 0.15)                 # h / Mpc: the range of the training loss, and a nearly linear one
NSIG = 5.0                             # the windows are cut at this many sigma
SHOT_PRIOR = 0.2                       # prior width of the white term, in units of the Poisson shot noise
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "desi_bias.json")


def windows(tracer):
    """Centres of the Gaussian windows of a tracer and their sigma."""
    zmin, zmax, sig = TRACERS[tracer]
    lo, hi = zmin + 2 * sig, zmax - 2 * sig
    return np.linspace(lo, hi, int(round((hi - lo) / (2 * sig))) + 1), sig


def gauss(z, z0, sig):
    x = (z - z0) / sig
    return np.where(np.abs(x) < NSIG, np.exp(-0.5 * x ** 2), 0.0)


# ------------------------------------------------------------------ lookup
def bias_of(tracer, z, path=DATA, key="b_fit", clip=False):
    """Smoothed bias of a tracer at redshift z (array), from the stored fit; outside the
    redshift range in which it was measured NaN, or with clip the value at the end of the range."""
    d = json.load(open(path))["tracers"][tracer]
    z = np.asarray(z, np.float64)
    if clip:
        return np.polyval(d[key]["coef"], np.clip(z, d["z_lo"], d["z_hi"]) - d[key]["zp"])
    b = np.polyval(d[key]["coef"], z - d[key]["zp"])
    return np.where((z >= d["z_lo"]) & (z <= d["z_hi"]), b, np.nan)


# ------------------------------------------------------------------ window maps (CPU)
_BB = None


def _pix(path):
    import fitsio
    import healpy as hp
    d = fitsio.read(path, columns=["RA", "DEC"])
    return np.unique(hp.ang2pix(N.NSIDE_MAP, d["RA"], d["DEC"], nest=True, lonlat=True))


def _read(args):
    import fitsio
    import healpy as hp
    path, is_data = args
    d = fitsio.read(path, columns=["RA", "DEC", "Z", "WEIGHT"])
    p = hp.ang2pix(N.NSIDE_MAP, d["RA"], d["DEC"], nest=True, lonlat=True)
    row = np.minimum(np.searchsorted(_BB, p), len(_BB) - 1)
    keep = _BB[row] == p
    return row[keep].astype(np.int32), d["Z"][keep].astype(np.float32), d["WEIGHT"][keep].astype(np.float32), is_data


def window_maps(tracer, nproc):
    """Footprint bb (NESTED pixels with randoms) and, on it, per window: D, sum of squared
    weights of the galaxies, R (randoms scaled per cap) and the Poisson variance of R,
    [nw, NB] float32."""
    from .. import config as C
    from ..parallel import log, pool_imap
    global _BB
    zmin, zmax, _ = TRACERS[tracer]
    z0, sig = windows(tracer)
    cat = CATALOGUE.get(tracer, tracer)
    rans = {cap: sorted(glob.glob(os.path.join(C.LSS_DIR, f"{cat}_{cap}_*_clustering.ran.fits"))) for cap in ("NGC", "SGC")}
    allr = rans["NGC"] + rans["SGC"]
    bb = np.unique(np.concatenate(list(pool_imap(_pix, allr, min(nproc, len(allr)), f"footprint {tracer}"))))
    _BB = bb                                                # read by _read in the forked workers
    nw, NB = len(z0), len(bb)
    D, D2, R, R2 = (np.zeros((nw, NB), np.float32) for _ in range(4))
    fine = DZ_FINE * np.arange(int(np.floor(zmin / DZ_FINE)), int(np.ceil(zmax / DZ_FINE)) + 1)
    fn, wsum, w2sum = np.zeros(len(fine) - 1), np.zeros(nw), np.zeros(nw)
    for cap in ("NGC", "SGC"):
        jobs = [(os.path.join(C.LSS_DIR, f"{cat}_{cap}_clustering.dat.fits"), True)] + [(f, False) for f in rans[cap]]
        rcap, rcap2, dsum = np.zeros((nw, NB), np.float32), np.zeros((nw, NB), np.float32), np.zeros(nw)
        for row, z, w, is_data in pool_imap(_read, jobs, min(nproc, len(jobs)), f"windows {tracer} {cap}"):
            z, w = z.astype(np.float64), w.astype(np.float64)
            if is_data:
                fn += np.histogram(z, fine, weights=w)[0]
            for j in range(nw):
                m = np.abs(z - z0[j]) < NSIG * sig
                ww = w[m] * np.exp(-0.5 * ((z[m] - z0[j]) / sig) ** 2)
                a, a2 = np.bincount(row[m], ww, NB), np.bincount(row[m], ww ** 2, NB)
                if is_data:
                    D[j] += a
                    D2[j] += a2
                    dsum[j], wsum[j], w2sum[j] = ww.sum(), wsum[j] + ww.sum(), w2sum[j] + (ww ** 2).sum()
                else:
                    rcap[j] += a
                    rcap2[j] += a2
        alpha = (dsum / np.maximum(rcap.sum(1, dtype=np.float64), 1e-30)).astype(np.float32)
        R += rcap * alpha[:, None]
        R2 += rcap2 * alpha[:, None] ** 2
        log(f"{tracer} {cap}: {len(rans[cap])} random files, alpha {np.round(alpha, 4).tolist()}, "
            f"weighted galaxies per window {np.round(dsum).astype(int).tolist()}")
    info = dict(z0=z0, sigma=sig, zmin=zmin, zmax=zmax, fine_edges=fine, fine_n=fn, neff=wsum ** 2 / np.maximum(w2sum, 1e-30))
    return bb, D, D2, R, R2, info


# ------------------------------------------------------------------ sums over modes (GPU)
def run(a):
    import healpy as hp
    import torch
    from astropy.cosmology import Planck18

    from ..parallel import log
    from .kernel import ModeSums
    from .sht import SHT
    zmin, zmax, _ = TRACERS[a.tracer]
    out = os.path.join(N.root(a.name), "bias")
    os.makedirs(out, exist_ok=True)
    lmax = int(max(KMAX_FIT) * Planck18.comoving_distance(zmax).value * Planck18.h)
    bb, D, D2, R, R2, sl = window_maps(a.tracer, a.nproc)
    ns, NB, dev = D.shape[0], len(bb), "cuda"
    rall = R.sum(0, dtype=np.float64)
    r512 = np.bincount(bb >> 4, rall, hp.nside2npix(512))[bb >> 4] / 16.0
    comp = r512 / rall.mean()
    rbar = np.maximum(R.mean(1, dtype=np.float64), 1e-30)
    log(f"{a.tracer}: {NB} pixels ({NB * hp.nside2pixarea(N.NSIDE_MAP, degrees=True):.0f} deg2), {ns} windows at "
        f"{np.round(sl['z0'], 3).tolist()} (sigma {sl['sigma']}), lmax {lmax}, effective galaxies {np.round(sl['neff']).astype(int).tolist()}")

    F = torch.zeros((1 + ns, NB), dtype=torch.float32, device=dev)
    F[0] = torch.as_tensor(comp.astype(np.float32), device=dev)
    X = torch.zeros((2 * ns, NB), dtype=torch.float32, device=dev)
    for j in range(ns):
        F[1 + j] = torch.as_tensor((D[j] - R[j]) / np.float32(rbar[j]), device=dev)
        X[j] = torch.as_tensor((D2[j] + R2[j]) / np.float32(rbar[j] ** 2), device=dev)                       # shot noise
        X[ns + j] = torch.as_tensor((R[j].astype(np.float64) ** 2 - R2[j]).astype(np.float32) / np.float32(rbar[j] ** 2), device=dev)
    del D, D2, R, R2
    ms = ModeSums(SHT(N.NSIDE_MAP, lmax, dev), hp.nest2ring(N.NSIDE_MAP, bb), a.lmin, lmax, a.dl)
    sel = torch.ones(NB, dtype=torch.bool, device=dev)
    cell = torch.as_tensor((bb >> N.CELL_SHIFT).astype(np.int64), device=dev)
    res = dict(names=np.array(["ones"] + [f"slice{j}" for j in range(ns)]), ref=np.array([-1] + [0] * ns), ns=ns,
               rbar=rbar, nmodes=ms.nmodes, edges=ms.edges, tracer=a.tracer, lmax=lmax, npix=NB, **sl)
    res.update({f"all_{k}": v for k, v in ms.domain(F, sel, cell, X, a.tracer).items()})
    path = os.path.join(out, f"bias_{a.tracer}.npz")
    np.savez(path, **res)
    log(f"wrote {path}")


# ------------------------------------------------------------------ fit (numpy + CAMB)
def spectra(path):
    """Shot-subtracted auto-spectra of the windows per band, [ns, nb], their jackknife samples
    [ncell, ns, nb], signal / (signal + shot noise) [ns, nb], and the file."""
    import healpy as hp

    from .kernel import Sums
    s = Sums(path, "all")
    ns = int(s.d["ns"])
    fs = [s.names.index(f"slice{j}") for j in range(ns)]
    f = 4 * np.pi * hp.nside2pixarea(N.NSIDE_MAP)

    def one(M, X):
        auto = np.array([M[:, k, k] for k in fs]) / s.nmodes[None]
        return (auto - X[:ns, None] / (4 * np.pi)) * f / X[ns:2 * ns, None], auto

    full = [one(M, X) for M, X in s.samples()]
    cl = full[0][0]
    snr = 1 - (s.X[:ns, None] / (4 * np.pi)) / full[0][1]
    return cl, np.array([x[0] for x in full[1:]]), snr, s


def window_nz(z0, sig, zmin, zmax, fine_edges, fine_n):
    """n(z) x G(z) of one window on the cells of the n(z) histogram, cut at NSIG sigma and at the
    redshift limits of the tracer: cell centres, values, and the mean redshift weighted by the
    square of the window."""
    zf = 0.5 * (fine_edges[1:] + fine_edges[:-1])
    m = (zf > max(zmin, z0 - NSIG * sig)) & (zf < min(zmax, z0 + NSIG * sig))
    w = np.maximum(fine_n[m], 0.0) * np.exp(-0.5 * ((zf[m] - z0) / sig) ** 2)
    return zf[m], w, float((zf[m] * w ** 2).sum() / (w ** 2).sum())


def theory(z0, sig, zmin, zmax, fine_edges, fine_n, edges, lmax, cosmo):
    """A, B, C0 [nw, nb] of the model b^2 A + b B + C0 (band averages weighted by 2l + 1), from
    three CAMB runs: density only at b = 1, density + redshift-space distortion at b = 1 and 2.
    CAMB gets n(z) x G(z) on the histogram cells as a spline; where the window is cut by a
    redshift limit of the tracer the table is closed with one zero a cell outside. Checked for
    sigma = 0.03 against a direct Limber integral with the cdm + baryon halofit spectrum: equal
    to 0.3% at l >= 150, also for a window cut at 2 sigma."""
    import camb
    from camb.sources import SplinedSourceWindow
    wins = []
    for j in range(len(z0)):
        zz, ww, _ = window_nz(z0[j], sig, zmin, zmax, fine_edges, fine_n)
        d = zz[1] - zz[0]
        if z0[j] - NSIG * sig < zmin and zz[0] - d > 0:
            zz, ww = np.concatenate([[zz[0] - d], zz]), np.concatenate([[0.0], ww])
        if z0[j] + NSIG * sig > zmax:
            zz, ww = np.concatenate([zz, [zz[-1] + d]]), np.concatenate([ww, [0.0]])
        wins.append((zz, ww))

    def cls(rsd, bias):
        pars = camb.set_params(H0=cosmo["H0"], ombh2=cosmo["ombh2"], omch2=cosmo["omch2"], ns=cosmo["ns"], As=cosmo["As"])
        pars.Want_CMB = False
        pars.NonLinear = camb.model.NonLinear_both
        pars.set_for_lmax(lmax + 50, lens_potential_accuracy=1)
        st = pars.SourceTerms
        st.counts_density, st.counts_redshift = True, rsd
        st.counts_lensing = st.counts_velocity = st.counts_radial = st.counts_timedelay = False
        st.counts_ISW = st.counts_potential = st.counts_evolve = False
        st.limber_windows, st.limber_phi_lmin = True, 100
        pars.SourceWindows = [SplinedSourceWindow(z=z, W=w, source_type="counts", bias=bias) for z, w in wins]
        r = camb.get_results(pars).get_source_cls_dict(lmax=lmax + 20, raw_cl=True)
        return np.array([r[f"W{j + 1}xW{j + 1}"] for j in range(len(wins))])

    A, c1, c2 = cls(False, 1.0), cls(True, 1.0), cls(True, 2.0)
    Bt = (c2 - c1) - 3 * A                                   # c2 - c1 = 3 A + B
    C0 = c1 - A - Bt
    ell = np.arange(A.shape[1])
    nb = len(edges) - 1
    out = np.zeros((3, len(z0), nb))
    for b in range(nb):
        s = (ell >= edges[b]) & (ell < edges[b + 1])
        w = 2 * ell[s] + 1
        for k, T in enumerate((A, Bt, C0)):
            out[k, :, b] = (T[:, s] * w).sum(1) / w.sum()
    return out[0], out[1], out[2]


def fit_b(c, err, A, B, C0, S=None, prior=SHOT_PRIOR):
    """Least squares of c = b^2 A + b B + C0 [+ s S] over the bands for b > 0. With S (the shot
    noise that was subtracted, per band) the amplitude s of a remaining white term is fitted
    too, linearly for every b, with a Gaussian prior of width `prior` around 0. c may carry
    leading dimensions (jackknife samples). Returns b, chi2 and s."""
    w = 1.0 / err ** 2
    grid = np.linspace(0.05, 8.0, 1591)
    model = grid[:, None] ** 2 * A + grid[:, None] * B + C0                       # [ng, nb]
    r = np.asarray(c)[..., None, :] - model                                       # [..., ng, nb]
    if S is None:
        chi = (w * r ** 2).sum(-1)                                                # [..., ng]
    else:
        den_s = (w * S ** 2).sum() + 1.0 / prior ** 2
        sh = (w * S * r).sum(-1) / den_s
        chi = (w * r ** 2).sum(-1) - sh ** 2 * den_s                              # minimum over s, prior included
    i = np.clip(chi.argmin(-1), 1, len(grid) - 2)
    y0, y1, y2 = (np.take_along_axis(chi, (i + d)[..., None], -1)[..., 0] for d in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    b = grid[i] + 0.5 * (y0 - y2) / np.where(den > 0, den, np.inf) * (grid[1] - grid[0])
    if S is None:
        return b, y1, np.zeros_like(b)
    rb = np.asarray(c) - (b[..., None] ** 2 * A + b[..., None] * B + C0)
    return b, y1, (w * S * rb).sum(-1) / den_s


def fit(src, out_json, nmin=20000.0):
    import healpy as hp
    from astropy.cosmology import Planck18

    from .kernel import jk_err
    from .lensing import COSMO
    pw = hp.pixwin(N.NSIDE_MAP, lmax=3000) ** 2
    res = {"cosmo": COSMO, "kmax_fit": list(KMAX_FIT), "tracers": {}}
    for path in sorted(glob.glob(os.path.join(src, "bias_*.npz"))):
        cl, jk, snr, s = spectra(path)
        d, tr = s.d, str(s.d["tracer"])
        z0, sig, zmin, zmax, edges, ns = d["z0"], float(d["sigma"]), float(d["zmin"]), float(d["zmax"]), d["edges"], int(d["ns"])
        lc = 0.5 * (edges[1:] + edges[:-1] - 1)
        pwb = np.array([pw[edges[b]:edges[b + 1]].mean() for b in range(len(lc))])
        cl, jk = cl / pwb, jk / pwb
        err = jk_err(jk)
        A, B, C0 = theory(z0, sig, zmin, zmax, d["fine_edges"], d["fine_n"], edges, int(d["lmax"]), COSMO)
        zeff = np.array([window_nz(z, sig, zmin, zmax, d["fine_edges"], d["fine_n"])[2] for z in z0])
        chi = Planck18.comoving_distance(zeff).value * Planck18.h
        T = dict(z0=z0.tolist(), sigma=sig, zmin=zmin, zmax=zmax, z=zeff.tolist(), neff=d["neff"].tolist(), ell=lc.tolist(),
                 area_deg2=float(d["npix"]) * hp.nside2pixarea(N.NSIDE_MAP, degrees=True),
                 cl=cl.tolist(), err=err.tolist(), snr=snr.tolist(), A=A.tolist(), B=B.tolist(), C0=C0.tolist(), n_cells=int(jk.shape[0]))
        ok = d["neff"] >= nmin
        # the shot noise that was subtracted, per band, in the units of cl
        f = 4 * np.pi * hp.nside2pixarea(N.NSIDE_MAP)
        S = ((s.X[:ns] / (4 * np.pi)) * f / s.X[ns:2 * ns])[:, None] / pwb[None]
        T["shot_cl"] = S.tolist()
        nj = jk.shape[0]
        shot, shot_jk = np.zeros(ns), np.zeros((nj, ns))

        def store(key, b, be, chi2, nband, npar):
            T[key], T[key + "_err"], T[key + "_chi2"] = b.tolist(), be.tolist(), chi2.tolist()
            T[key + "_nband"], T[key + "_dof"] = nband.tolist(), (nband - npar).tolist()
            g = np.isfinite(b) & (be > 0)
            if g.sum() >= 4:                                # smooth: quadratic in z, weights 1 / err^2
                zp = float(np.average(zeff[g], weights=1 / be[g] ** 2))
                coef = np.polyfit(zeff[g] - zp, b[g], 2, w=1 / be[g])
                T[key + "_fit"] = dict(coef=coef.tolist(), zp=zp, chi2=float((((b[g] - np.polyval(coef, zeff[g] - zp)) / be[g]) ** 2).sum()),
                                       dof=int(g.sum() - 3))
                if key == "b":
                    T["z_lo"], T["z_hi"] = float(max(zmin, zeff[g][0] - sig)), float(min(zmax, zeff[g][-1] + sig))

        # 1. k < KMAX_FIT[0]: bias and the white term together ("b"); with Poisson shot noise ("b0")
        # 2. k < KMAX_FIT[1]: bias with the white term of step 1 ("b_lin"); with Poisson shot noise ("b0_lin")
        for kmax, key, free in ((KMAX_FIT[0], "b", True), (KMAX_FIT[0], "b0", False), (KMAX_FIT[1], "b_lin", True), (KMAX_FIT[1], "b0_lin", False)):
            b, be, chi2, nband = (np.full(ns, np.nan) for _ in range(4))
            se = np.full(ns, np.nan)
            for j in np.flatnonzero(ok):
                m = (edges[1:] - 1) <= kmax * chi[j]
                if m.sum() < 2:
                    continue
                nband[j] = m.sum()
                if key == "b":                              # fit the white term
                    b[j], chi2[j], shot[j] = fit_b(cl[j, m], err[j, m], A[j, m], B[j, m], C0[j, m], S[j, m])
                    bj, _, shot_jk[:, j] = fit_b(jk[:, j, m], err[j, m], A[j, m], B[j, m], C0[j, m], S[j, m])
                    se[j] = jk_err(shot_jk[:, j])
                else:                                       # white term held: from step 1, or none
                    s0, sj = (shot[j], shot_jk[:, j]) if free else (0.0, np.zeros(nj))
                    b[j], chi2[j], _ = fit_b(cl[j, m] - s0 * S[j, m], err[j, m], A[j, m], B[j, m], C0[j, m])
                    bj = fit_b(jk[:, j, m] - sj[:, None] * S[j, m], err[j, m], A[j, m], B[j, m], C0[j, m])[0]
                be[j] = jk_err(bj)
            store(key, b, be, chi2, nband, 2 if key == "b" else 1)
            if key == "b":
                T["shot"], T["shot_err"] = np.where(np.isfinite(b), shot, np.nan).tolist(), se.tolist()
        # bias per band, for the scale dependence
        with np.errstate(invalid="ignore", divide="ignore"):
            disc = B ** 2 - 4 * A * (C0 - (cl - shot[:, None] * S))
            T["b_band"] = np.where(disc > 0, (-B + np.sqrt(np.abs(disc))) / (2 * A), np.nan).tolist()
        T["k_band"] = (lc[None] / chi[:, None]).tolist()
        res["tracers"][tr] = T
        print(tr, "z", np.round(zeff, 3), flush=True)
        for key, lab in (("b", "k < %.2f, white term free" % KMAX_FIT[0]), ("b0", "k < %.2f, Poisson" % KMAX_FIT[0]),
                         ("b_lin", "k < %.2f, white term of the first" % KMAX_FIT[1]), ("b0_lin", "k < %.2f, Poisson" % KMAX_FIT[1])):
            print(f"  b ({lab})", np.round(T[key], 3), "\n    err", np.round(T[key + "_err"], 3),
                  "\n    chi2", np.round(T[key + "_chi2"], 1), "dof", np.array(T[key + "_dof"]), flush=True)
        print("  white term / Poisson shot noise", np.round(T["shot"], 3), "\n    err", np.round(T["shot_err"], 3), flush=True)
    json.dump(res, open(out_json, "w"), indent=1)
    print("wrote", out_json)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", default="lrg", help="output goes to <set>/bias/")
    r.add_argument("--tracer", required=True, choices=list(TRACERS))
    r.add_argument("--lmin", type=int, default=20)
    r.add_argument("--dl", type=int, default=20)
    r.add_argument("--nproc", type=int, default=16)
    f = sub.add_parser("fit")
    f.add_argument("src")
    f.add_argument("out", nargs="?", default=DATA)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    else:
        fit(a.src, a.out)


if __name__ == "__main__":
    main()
