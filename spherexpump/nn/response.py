"""Response of the maps to matter against redshift, with the magnification of the quasars taken out
(numpy + CAMB, from the xkernel_fit_<ztag>.npz files of spherexpump.nn.xkernel):

    python -m spherexpump.nn.response <directory with xkernel_fit_z*.npz> [--splits train,val] [--bands lin]

Data (decision of the user, 2026-11-30): per map the window-averaged response d_j on the grid of xkernel.py, from
BGS (z = 0.1 to 0.4), LRG (0.5 to 0.8) and quasars (0.9 upwards), each through its own noise-subtracted
auto-spectrum. ELGs are not used for the redshift response (their bias from the auto-spectrum is off, their
cross-spectra with LRGs and with the maps fall below the linear expectation, and they compete for fibres with
foreground targets); they stay in the targets of the training. Where quasars exist the LRG windows are left out
(the maps contain the LRGs themselves).

Model, as in the clustering-redshift analysis of DES Y6 (d'Assignies et al. 2025, arXiv:2510.23565, their
magnification matrices D): the counts of the quasars of window j are changed by alpha kappa_j, alpha = 5 s - 2,
kappa_j the convergence of the matter in front of them. With m = int dz R(z) delta(z),

    d_j = R_j + alpha sum_k B_jk R_k,
    B_jk = I_j / (b_j int dz p_j^2 Wb_j) x int dz phi_k(z) g_j(z) Wb_j(z),
    g_j(z) = 3/2 Omega_m (H0/c)^2 (1 + z) chi(z) dchi/dz x int_z dz' p_j(z') (chi(z') - chi(z)) / chi(z'),

p_j the selection of window j, I_j the integral of p_j^2, b_j the quasar bias, Wb_j(z) = sum over the multipoles
of the bands of window j of (2l + 1) P(k = (l + 1/2) / chi, z) H / (c chi^2) (Limber; non-linear matter power of
CAMB), and phi_k the piecewise-linear interpolation between the grid redshifts. B is lower triangular up to the
overlap of neighbouring windows. Only this term is taken out. The other one, the magnification of the sources of
the map by matter in front of them, is a response of the map to that matter and enters C^{kappa m} and C^{mm} in
the same way, so it stays in R.

alpha is one number for all quasar windows. It is fitted on the anchor maps (the penalised maps of the narrow
windows with z0 <= 0.9), whose response is taken to be zero in the quasar windows at least 1.0 above z0: there
d_j = alpha sum_k B_jk R_k, with R_k from the same map. alpha is fitted per area (jackknife error) and the areas
are combined (`run`). All maps are then corrected with the combined value by solving the linear system without
the anchor assumption. Errors of R: delete-one-cell jackknife at fixed alpha; the effect of the error of alpha is
stored separately (R at alpha + error).

The quasar bias above z = 2.04 is extrapolated (target_multi.bias_ext); the measurement to z = 3.1 made on
2026-11-30 (desi_bias_qso_z35.json, `bias.py run --tracer QSO_z35`) agrees with the extrapolation within its
errors (largest difference 2.96 +- 0.07 against 2.80 at z = 2.15).

The LRG and BGS windows are not corrected (alpha = 0 for them)."""
import argparse
import glob
import json
import os

import numpy as np

from . import kernel as K
from . import xkernel as XK
from .lensing import C_KMS, COSMO

FAR = 1.0                   # anchor: no response in the quasar windows at least this far above z0. Not 0.5: the maps of
                            # z0 = 0.5 to 0.8 have a negative lobe 0.7 above z0 (-0.05 to -0.1 of the peak, moving with z0)
ANCHOR_RUN, ANCHOR_ZMAX, ANCHOR_SIGMA = "lam3ft_s0", 0.9, 0.2
LRG_ZMAX = 0.85             # LRG windows are used below this redshift


def jk_err(x):
    return np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))


class Theory:
    """Background and matter power on a fine redshift grid."""

    def __init__(self, cosmo=COSMO, zmax=3.6, nonlinear=True):
        import camb
        pars = camb.set_params(H0=cosmo["H0"], ombh2=cosmo["ombh2"], omch2=cosmo["omch2"], ns=cosmo["ns"], As=cosmo["As"], DoLensing=False)
        bg = camb.get_background(pars)
        self.pk = camb.get_matter_power_interpolator(pars, zmax=zmax, kmax=20.0, nonlinear=nonlinear, hubble_units=False, k_hunit=False)
        self.dz = K.DZ_FINE
        self.z = np.arange(0.0, zmax, self.dz) + self.dz / 2
        self.chi = bg.comoving_radial_distance(self.z)                      # Mpc
        self.hc = bg.hubble_parameter(self.z) / C_KMS                       # H / c, 1 / Mpc
        h = cosmo["H0"] / 100
        self.pref = 1.5 * (cosmo["ombh2"] + cosmo["omch2"]) / h ** 2 * (cosmo["H0"] / C_KMS) ** 2

    def wbar(self, ells):
        """sum over l of (2l + 1) P(k = (l + 1/2) / chi, z) H / (c chi^2) on the fine grid."""
        k = (ells[None] + 0.5) / self.chi[:, None]
        zz = np.broadcast_to(self.z[:, None], k.shape)
        ok = (k < 19.0) & (zz > 0.01)
        p = np.zeros(k.shape)
        p[ok] = self.pk.P(zz[ok], k[ok], grid=False)
        return (p * (2 * ells[None] + 1)).sum(1) * self.hc / self.chi ** 2


def mag_matrix(F, zg, th):
    """B[j, k] for the quasar windows j (in the order of the file) and the grid redshifts zg; also the clustering
    matrix A[j, k] = I_j int phi_k p_j Wb_j / int p_j^2 Wb_j, whose rows should sum to about 1 (a check)."""
    tr = [str(x) for x in F["tracers"]]
    q = tr.index("QSO")
    sl = np.flatnonzero((F["sl_tr"] == q) & F["ok"])                    # as in data(): windows that were fitted
    zq, sigw, edges, lin = F["sl_z"][sl], float(F["sigw"]), F["edges"], F["lin"]
    bq = XK.bias_at(tr, F["sl_tr"][sl], zq)
    n = np.zeros(len(th.z))
    e = F[f"fine_edges_{q}"]
    i0 = int(round(e[0] / th.dz))
    n[i0:i0 + len(e) - 1] = np.maximum(F[f"fine_n_{q}"], 0.0)
    step = zg[1] - zg[0]
    phi = np.maximum(0.0, 1.0 - np.abs(th.z[None] - zg[:, None]) / step)                 # [nk, nzf]
    B, A = np.zeros((len(sl), len(zg))), np.zeros((len(sl), len(zg)))
    wcache = {}
    for j, s in enumerate(sl):
        bands = tuple(np.flatnonzero(lin[:, s]))
        if bands not in wcache:
            wcache[bands] = th.wbar(np.concatenate([np.arange(edges[b], edges[b + 1]) for b in bands]).astype(np.float64))
        wb = wcache[bands]
        p = n * K.gauss(th.z, zq[j], sigw)
        p /= p.sum() * th.dz
        a1 = (np.cumsum(p[::-1])[::-1] - 0.5 * p) * th.dz                                 # int_z dz' p
        a2 = (np.cumsum((p / th.chi)[::-1])[::-1] - 0.5 * p / th.chi) * th.dz             # int_z dz' p / chi'
        g = th.pref * (1 + th.z) * th.chi / th.hc * (a1 - th.chi * a2)
        den = (p * p * wb).sum() * th.dz
        I = (p * p).sum() * th.dz
        B[j] = I / (bq[j] * den) * (phi * (g * wb)[None]).sum(1) * th.dz
        A[j] = I / den * (phi * (p * wb)[None]).sum(1) * th.dz
    return zq, B, A


def data(F, sp, bn):
    """Grid redshifts, d [nmaps, nz], jackknife samples [ncell, nmaps, nz], and which grid points are quasar windows.
    Each map is divided by its rms over all bands of the loss on the quasar footprint."""
    tr = [str(x) for x in F["tracers"]]
    R, J = XK.responses(F, sp, bn)["S"], XK.responses(F, sp, bn, jk=True)["S"]
    st, sz = F["sl_tr"], np.round(F["sl_z"], 3)
    q = tr.index("QSO")
    q0 = int(np.flatnonzero(st == q)[0])
    rms, rms_j = np.sqrt(F[f"{sp}_all_mm"][:, q0]), np.sqrt(F[f"{sp}_all_mm_jk"][:, :, q0].astype(np.float64))
    use = F["ok"] & ((st == q) | (st == tr.index("BGS_BRIGHT")) | ((st == tr.index("LRG")) & (sz < LRG_ZMAX)))
    o = np.flatnonzero(use)
    o = o[np.argsort(sz[o])]
    if len(np.unique(sz[o])) != len(o):
        raise SystemExit("two windows at the same redshift in the data of the response")
    return sz[o], R[:, o] / rms[:, None], J[:, :, o] / rms_j[:, :, None], st[o] == q


def solve(d, isq, B, alpha, zero=None):
    """R on the grid from d [..., nz]: R = d outside the quasar windows; on them (1 + alpha B_qq) R_q =
    d_q - alpha B_q,rest d_rest. zero: quasar grid points where R is set to 0 (anchor)."""
    R = np.array(d, np.float64)
    free = isq.copy() if zero is None else isq & ~zero
    fixed = ~free
    if zero is not None:
        R[..., zero] = 0.0
    Bq = B[np.flatnonzero(free[isq])]                                # rows of B of the free quasar windows
    lhs = np.eye(int(free.sum())) + alpha * Bq[:, free]
    rhs = d[..., free] - alpha * R[..., fixed] @ Bq[:, fixed].T
    R[..., free] = np.linalg.solve(lhs, rhs[..., None])[..., 0] if rhs.ndim == 1 else np.linalg.solve(lhs, rhs.T).T
    return R


def fit_alpha(items, niter=6, zsel=None):
    """items: per anchor map (z0, zg, d [nz], dj [ncell, nz], isq, B). Returns alpha, its jackknife samples, and
    per map the far windows, the data there and the template sum_k B_jk R_k (for alpha = the fit)."""
    def one(ds, alpha0):
        a = alpha0
        for _ in range(niter):
            num = den = 0.0
            for (z0, zg, d, dj, isq, B), dd in zip(items, ds):
                far = isq & (zg > z0 + FAR - 1e-6)
                Rm = solve(dd, isq, B, a, zero=far)
                rows = np.flatnonzero(far[isq])
                if zsel is not None:
                    rows = rows[(zg[isq][rows] >= zsel[0]) & (zg[isq][rows] < zsel[1])]
                M = B[rows] @ Rm
                w = 1.0 / jk_err(dj[:, isq][:, rows]) ** 2
                num += (w * dd[isq][rows] * M).sum()
                den += (w * M * M).sum()
            a = num / den
        return a
    a = one([it[2] for it in items], -1.0)
    nc = items[0][3].shape[0]
    aj = np.array([one([it[3][c] for it in items], a) for c in range(nc)])
    return a, aj


def load(d, split, bands, th):
    maps, cells = [], None
    for f in sorted(glob.glob(os.path.join(d, "xkernel_fit_z*.npz"))):
        F = np.load(f)
        zg, dd, dj, isq = data(F, split, bands)
        zq, B, A = mag_matrix(F, zg, th)
        if not np.allclose(zq, zg[isq]):
            raise SystemExit("quasar windows of the data and of the magnification matrix differ")
        c = F[f"{split}_cells"]
        if cells is not None and not np.array_equal(c, cells):
            raise SystemExit("the files have different jackknife cells")
        cells = c
        maps.append(dict(z0=float(F["z0"]), sigma_z=float(F["sigma_z"]), runs=[str(x) for x in F["maps"]], zg=zg, d=dd, dj=dj, isq=isq, B=B,
                         A_rowsum=A.sum(1)))
    return maps


def anchors(maps):
    return [(m["z0"], m["zg"], m["d"][m["runs"].index(ANCHOR_RUN)], m["dj"][:, m["runs"].index(ANCHOR_RUN)], m["isq"], m["B"])
            for m in maps if ANCHOR_RUN in m["runs"] and m["z0"] <= ANCHOR_ZMAX + 1e-6 and m["sigma_z"] < ANCHOR_SIGMA]


def run(d, splits=("train", "val"), bands="lin", fixed=None, suffix=""):
    """Fits alpha on every area, combines the areas (inverse-variance mean; the error is scaled by sqrt(chi2 / dof)
    when the areas disagree), and corrects every map on every area with the combined value. Written per area:
    response_<split>.json (R, its jackknife error at the combined alpha, and R at alpha + its error, `R_hi`) and
    response_<split>_jk.npz."""
    th = Theory()
    M, fits = {}, {}
    for sp in splits:
        M[sp] = load(d, sp, bands, th)
        anc = anchors(M[sp])
        a, aj = fit_alpha(anc)
        fits[sp] = dict(alpha=float(a), alpha_err=float(jk_err(aj)), anchors=[x[0] for x in anc], per_map={}, per_zrange={})
        print(f"{sp} area, bands {bands}: alpha = 5s - 2 of the quasars {a:+.3f} +- {jk_err(aj):.3f} from {len(anc)} anchor maps "
              f"(clustering matrix row sums {np.min([m['A_rowsum'].min() for m in M[sp]]):.3f} to {np.max([m['A_rowsum'].max() for m in M[sp]]):.3f})")
        for x in anc:
            v, vj = fit_alpha([x])
            fits[sp]["per_map"][f"{x[0]:.1f}"] = [float(v), float(jk_err(vj))]
        for lo, hi in ((1.0, 1.8), (1.8, 2.4), (2.4, 3.0)):
            v, vj = fit_alpha(anc, zsel=(lo, hi))
            fits[sp]["per_zrange"][f"{lo}-{hi}"] = [float(v), float(jk_err(vj))]
        print("   per anchor map: " + "  ".join(f"{k}: {v[0]:+.2f}±{v[1]:.2f}" for k, v in fits[sp]["per_map"].items()))
        print("   per range of the quasar windows: " + "  ".join(f"{k}: {v[0]:+.2f}±{v[1]:.2f}" for k, v in fits[sp]["per_zrange"].items()))
    w = np.array([1 / fits[sp]["alpha_err"] ** 2 for sp in splits])
    av = np.array([fits[sp]["alpha"] for sp in splits])
    alpha, err = float((w * av).sum() / w.sum()), float(1 / np.sqrt(w.sum()))
    chi2 = float((w * (av - alpha) ** 2).sum())
    if len(splits) > 1 and chi2 > len(splits) - 1:
        err *= np.sqrt(chi2 / (len(splits) - 1))
    print(f"combined: alpha {alpha:+.3f} +- {err:.3f} (chi2 {chi2:.1f} for {len(splits) - 1} degree of freedom; error scaled if chi2 is larger)")
    if fixed is not None:                                                     # e.g. the value of all areas together, for every area
        alpha, err = fixed
        print(f"used instead: alpha {alpha:+.3f} +- {err:.3f} (given)")
    tag = ("" if bands == "lin" else "_" + bands) + suffix
    for sp in splits:
        res = dict(split=sp, bands=bands, alpha=alpha, alpha_err=err, alpha_chi2=chi2, alpha_areas={s: fits[s] for s in splits},
                   anchor_run=ANCHOR_RUN, far=FAR, maps={})
        jk = {}
        for m in M[sp]:
            R, Rhi = solve(m["d"], m["isq"], m["B"], alpha), solve(m["d"], m["isq"], m["B"], alpha + err)
            Rj = np.array([solve(m["dj"][c], m["isq"], m["B"], alpha) for c in range(m["dj"].shape[0])])
            key = f"{m['z0']:.1f}"
            res["maps"][key] = dict(z0=m["z0"], sigma_z=m["sigma_z"], z=m["zg"].tolist(), quasar=m["isq"].tolist(), runs=m["runs"],
                                    d=m["d"].tolist(), d_err=jk_err(m["dj"]).tolist(), R=R.tolist(), R_err=jk_err(Rj).tolist(), R_hi=Rhi.tolist())
            jk[f"R_{key}"] = Rj.astype(np.float32)
        out = os.path.join(d, f"response_{sp}{tag}.json")
        json.dump(res, open(out, "w"), indent=1)
        np.savez(out[:-5] + "_jk.npz", **jk)
        print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--splits", default="train,val", help="areas; never the test area before the final model is chosen")
    ap.add_argument("--bands", default="lin", choices=["lin", "all"])
    ap.add_argument("--anchor", default=ANCHOR_RUN, help="run whose maps anchor alpha (the penalised maps), e.g. lam3ft2_s0 for the refined maps")
    ap.add_argument("--alpha", default="", help="value,error: correct with this coefficient in place of the one fitted on the given areas")
    ap.add_argument("--suffix", default="", help="appended to the names of the output files")
    a = ap.parse_args()
    globals()["ANCHOR_RUN"] = a.anchor
    run(a.dir, tuple(a.splits.split(",")), a.bands, tuple(float(x) for x in a.alpha.split(",")) if a.alpha else None, a.suffix)


if __name__ == "__main__":
    main()
