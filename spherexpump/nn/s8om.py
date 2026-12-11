"""sigma_8 and Omega_m from all windows together (paper, section "Fitting sigma_8 and Omega_m"). Local: numpy,
scipy, CAMB.

    python -m spherexpump.nn.s8om <spectra_<set>.npz> <directory with xkernel_fit_z*.npz> <output directory> \
        [--split all] [--zmin 0.2] [--zmax 1.0] [--nreal 300] [--tag _sky]

One sigma_8 and one Omega_m (flat LCDM; h, omega_b, n_s and the neutrino mass fixed at the fiducial values) for
the windows zmin <= z0 <= zmax of a run, lensing data set `act+planck_noact`. Data, band selection (l <= kmax x
chi(z0) at the fiducial cosmology) and the covariance of the data of all windows together are those of sigma8.py
(`Spectra.joint`: Gaussian blocks between windows, so neighbouring windows are not counted twice).

Two normalisations of the maps:

`auto`   C^{kappa m} = b T1(theta), C^{mm} = b^2 T2(theta) + N per window, with the bias b and the white noise N free
         per window (N with the prior of sigma8.py). T1 = int r W_cmb w_l, T2 = int r^2 w_l with the matter power,
         distances and lensing kernel of the cosmology theta.
`desi`   C^{kappa m} alone, with the kernel in the units of the map as measured against DESI, no free parameter
         per window.

The kernel was measured with DESI biases fitted in the fiducial cosmology. In another cosmology the same
measurement means a bias-weighted kernel R(z) s(z), s(z) = sqrt(Wbar_fid(z) / Wbar_theta(z)), where Wbar is the sum
of (2l + 1) P(k, z) H / (c chi^2) over the linear multipoles of the DESI slices (30 <= l <= kmax x chi_fid(z)): for
a change of sigma_8 alone s = sigma_8,fid / sigma_8. This is applied in both normalisations (in `auto` only the
change of shape across the kernel matters). The magnification correction and the smooth model of the kernel are
kept as fitted in the fiducial cosmology.

Uncertainty of the kernel: `nreal` joint realisations of the kernels of all windows (jackknife noise of the DESI
slices, the magnification coefficient, the scale of the LRG and BGS slices, as in sigma8.py). The covariance of
the model vector over the realisations, at the best fit, is added to the covariance of the data (a marginalisation
over the kernel in the linear approximation). chi2 is profiled over b and N on a grid of (Omega_m, sigma_8), with
and without this term.

Output: s8om<tag>.npz (grids of chi2) and s8om<tag>.json (best fits, intervals)."""
import argparse
import json
import os
import time

import numpy as np

from . import sigma8 as S8
from .lensing import COSMO

CS = ["act", "planck_noact"]
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f} s]", *a, flush=True)


def make_theory(om, s8, base=COSMO):
    """Theory of sigma8.py for a flat LCDM with this Omega_m (neutrinos included) and sigma_8."""
    import camb
    h = base["H0"] / 100
    p0 = camb.set_params(H0=base["H0"], ombh2=base["ombh2"], omch2=base["omch2"], ns=base["ns"], As=base["As"], DoLensing=False)
    omch2 = om * h * h - base["ombh2"] - p0.omnuh2
    pars = camb.set_params(H0=base["H0"], ombh2=base["ombh2"], omch2=omch2, ns=base["ns"], As=base["As"], DoLensing=False)
    pars.set_matter_power(redshifts=[0.0], kmax=2.0)
    s0 = float(np.atleast_1d(camb.get_results(pars).get_sigma8_0())[0])        # sigma_8 is proportional to sqrt(As)
    return S8.Theory(dict(base, omch2=omch2, As=base["As"] * (s8 / s0) ** 2))


class Ops:
    """Operators that turn a kernel on the fine redshift grid into band powers, for one cosmology; and Wbar(z)."""

    def __init__(self, SP, th, bands, lcut):
        S = SP.S
        lmax = int(S["lmax"])
        nodes = np.unique(np.round(np.geomspace(2, lmax, 70)).astype(int))
        ell = np.arange(lmax + 1)
        IL = np.zeros((lmax + 1, len(nodes)))
        x, xn = np.log(np.maximum(ell, 2)), np.log(nodes)
        j = np.clip(np.searchsorted(xn, x) - 1, 0, len(nodes) - 2)
        t = (x - xn[j]) / (xn[j + 1] - xn[j])
        IL[ell, j], IL[ell, j + 1] = 1 - t, t
        IL[:2] = 0
        full = IL @ th.w(nodes)                                               # [l, z]
        self.mm = ((S["bpw_mm_all"][bands].astype(float) @ full) * th.dz).astype(np.float32)
        self.km = {c: ((S[f"bpw_km_{c}"][bands].astype(float) @ (full * th.wcmb[None])) * th.dz).astype(np.float32) for c in CS}
        cum = np.cumsum(np.where(ell[:, None] >= 30, (2 * ell[:, None] + 1) * full, 0.0), axis=0)
        self.wbar = cum[lcut, np.arange(full.shape[1])]
        self.sigma8, self.omegam = th.sigma8, None


class Problem:
    """Data, covariance and kernels of the windows of one run."""

    def __init__(self, SP, RS, run, zs, cut):
        self.SP, self.RS, self.run, self.zs, self.cut = SP, RS, run, zs, cut
        self.ir = SP.runs.index(run)
        root, sl, _ = SP.joint(self.ir, CS)
        Call = root @ root.T
        idx = np.concatenate([np.arange(sl[z].start, sl[z].stop) for z in zs])
        self.C = Call[np.ix_(idx, idx)]
        self.y = np.concatenate([SP.data(self.ir, SP.z0.index(z), CS) for z in zs])
        self.sel = {z: SP.sel(z) for z in zs}
        self.nb = {z: int(self.sel[z].sum()) for z in zs}
        self.bands = np.any([self.sel[z] for z in zs], axis=0)
        self.selb = {z: self.sel[z][self.bands] for z in zs}                    # selection inside the kept bands
        n, self.sl = 0, {}
        for z in zs:
            m = (len(CS) + 1) * self.nb[z]
            self.sl[z], n = slice(n, n + m), n + m
        self.iskm = np.concatenate([np.r_[np.ones(len(CS) * self.nb[z], bool), np.zeros(self.nb[z], bool)] for z in zs])
        self.one = {z: SP.one_mm[self.sel[z]] for z in zs}
        self.npl = {z: float(SP.S["cl_mm"][self.ir, SP.z0.index(z), SP.z0.index(z)][SP.leff > 900].min()) for z in zs}
        self.shape = {z: RS.shape((run, z), cut) for z in zs}                   # central kernels

    def templates(self, O, s, shapes=None):
        """Per window: T1 [bands of the two lensing sets], T2 [bands], and the lensing model of the DESI normalisation."""
        shapes = self.shape if shapes is None else shapes
        dz = self.RS.th.dz
        out = {}
        for z in self.zs:
            sh = shapes[z]
            rs = sh["r"] * s
            rn = rs / (rs.sum() * dz)
            b = self.selb[z]
            T1 = np.concatenate([(O.km[c] @ rn)[b] for c in CS])
            T2 = (O.mm @ rn ** 2)[b]
            D = np.sqrt(sh["p2_desi"]) * np.concatenate([(O.km[c] @ rs)[b] for c in CS])
            out[z] = (T1, T2, D)
        return out

    def model_auto(self, T, b, N):
        return np.concatenate([np.r_[b[i] * T[z][0], b[i] ** 2 * T[z][1] + N[i] * self.one[z]] for i, z in enumerate(self.zs)])

    def model_desi(self, T):
        return np.concatenate([T[z][2] for z in self.zs])

    def fit_auto(self, T, Li, x0=None):
        """Profile over b and N of all windows. Li: inverse Cholesky factor of the covariance. Returns chi2, b, N."""
        from scipy.optimize import least_squares
        nw = len(self.zs)
        pw = np.array([np.sqrt(12.0) / self.npl[z] for z in self.zs])           # N uniform in [0, plateau] as a Gaussian
        pm = np.array([0.5 * self.npl[z] for z in self.zs])

        def res(p):
            return np.r_[Li @ (self.y - self.model_auto(T, p[:nw], p[nw:])), (p[nw:] - pm) * pw]

        def jac(p):
            J = np.zeros((len(self.y), 2 * nw))
            for i, z in enumerate(self.zs):
                a, n1 = self.sl[z], len(T[z][0])
                J[a.start:a.start + n1, i] = T[z][0]
                J[a.start + n1:a.stop, i] = 2 * p[i] * T[z][1]
                J[a.start + n1:a.stop, nw + i] = self.one[z]
            return np.vstack([-Li @ J, np.hstack([np.zeros((nw, nw)), np.diag(pw)])])
        if x0 is None:                                                           # b from the lensing spectra alone, N in the middle
            b0 = []
            for z in self.zs:
                a, n1 = self.sl[z], len(T[z][0])
                e = np.sqrt(np.diag(self.C)[a.start:a.start + n1])
                b0.append(max(float((T[z][0] / e) @ (self.y[a.start:a.start + n1] / e) / ((T[z][0] / e) @ (T[z][0] / e))), 1e-6))
            x0 = np.r_[b0, pm]
        sc = np.r_[np.abs(x0[:nw]), pm]
        sol = least_squares(res, x0, jac=jac, x_scale=sc, method="lm", xtol=1e-10, ftol=1e-10)
        return float((sol.fun ** 2).sum()), sol.x[:nw], sol.x[nw:]

    def chi2_desi(self, T, Li):
        r = Li @ (self.y[self.iskm] - self.model_desi(T))
        return float(r @ r)


def interval(x, c2, d=1.0):
    """Minimum of a profile chi2(x) and the range where it is below min + d (linear interpolation; nan at an edge)."""
    xf = np.linspace(x[0], x[-1], 4001)
    from scipy.interpolate import CubicSpline
    cf = CubicSpline(x, c2)(xf)
    i = int(cf.argmin())
    ok = cf <= cf[i] + d
    lo, hi = xf[ok][0], xf[ok][-1]
    return float(xf[i]), float(lo) if lo > x[0] else float("nan"), float(hi) if hi < x[-1] else float("nan"), float(cf[i])


def run(a):
    th = S8.Theory()
    SP = S8.Spectra(a.spectra, th, a.kmax, 1)
    if a.gaussian:
        from .gaussian_kernels import GaussianResponse
        RS = GaussianResponse(a.response, th)
    else:
        RS = S8.Response(a.response, th, a.split)
    zs = [z for z in SP.z0 if a.zmin - 1e-6 <= z <= a.zmax + 1e-6]
    oms, s8s = np.round(np.arange(a.om[0], a.om[1] + 1e-9, a.om[2]), 4), np.round(np.arange(a.s8[0], a.s8[1] + 1e-9, a.s8[2]), 4)
    lcut = np.clip(np.round(a.kmax * th.chi * th.h).astype(int), 46, int(SP.S["lmax"]))
    runs = [r for r in SP.runs if all((r, z) in RS.maps for z in zs)]
    P = {r: Problem(SP, RS, r, zs, a.cut) for r in runs}
    bands = np.any([P[r].bands for r in runs], axis=0)
    for r in runs:                                                              # one set of kept bands for all runs
        P[r].bands, P[r].selb = bands, {z: P[r].sel[z][bands] for z in zs}
    O0 = Ops(SP, th, bands, lcut)
    s_of = lambda O: np.where((O.wbar > 0) & (O0.wbar > 0), np.sqrt(O0.wbar / np.maximum(O.wbar, 1e-300)), 1.0)
    import camb
    om_fid = float(camb.set_params(H0=COSMO["H0"], ombh2=COSMO["ombh2"], omch2=COSMO["omch2"], ns=COSMO["ns"], As=COSMO["As"]).omegam)
    say(f"fiducial Omega_m {om_fid:.4f}, sigma_8 {th.sigma8:.4f}; windows {zs}; runs {runs}; data points per run {[len(P[r].y) for r in runs]}; "
        f"grid {len(oms)} x {len(s8s)}")

    # ---- operators on the grid, and on the line Omega_m = fiducial
    grid = {}
    for i, om in enumerate(oms):
        for j, s8 in enumerate(s8s):
            grid[i, j] = Ops(SP, make_theory(om, s8), bands, lcut)
        if i % 5 == 0:
            say(f"theory: Omega_m = {om:.3f} done")
    line = [Ops(SP, make_theory(om_fid, s8), bands, lcut) for s8 in s8s]
    say("theory done")

    def scan(p, Lia, Lid):
        """chi2 of both normalisations on the grid and on the line of fiducial Omega_m."""
        ca, cd, ba = np.zeros((len(oms), len(s8s))), np.zeros((len(oms), len(s8s))), np.zeros((len(oms), len(s8s), len(zs)))
        for (i, j), O in grid.items():
            T = p.templates(O, s_of(O))
            ca[i, j], ba[i, j], _ = p.fit_auto(T, Lia)
            cd[i, j] = p.chi2_desi(T, Lid)
        la, ld = np.zeros(len(s8s)), np.zeros(len(s8s))
        for j, O in enumerate(line):
            T = p.templates(O, s_of(O))
            la[j], ld[j] = p.fit_auto(T, Lia)[0], p.chi2_desi(T, Lid)
        return ca, cd, ba, la, ld

    def best(c2):
        from scipy.interpolate import RectBivariateSpline
        sp = RectBivariateSpline(oms, s8s, c2, kx=3, ky=3)
        of, sf = np.linspace(oms[0], oms[-1], 801), np.linspace(s8s[0], s8s[-1], 801)
        cf = sp(of, sf)
        i, j = np.unravel_index(cf.argmin(), cf.shape)
        return float(of[i]), float(sf[j]), float(cf[i, j])

    rng = np.random.default_rng(a.seed)
    draws = [(rng.standard_normal(RS.ncell), RS.alpha + rng.standard_normal() * RS.alpha_err, rng.uniform(*S8.F_RANGE), rng.uniform(*S8.F_RANGE))
             for _ in range(a.nreal)]
    res = dict(spectra=a.spectra, response_area=a.split, windows=zs, kmax=a.kmax, cut=a.cut, nreal=a.nreal, sigma8_fid=th.sigma8, omegam_fid=om_fid,
               datasets=CS, runs={})
    arr = dict(om=oms, s8=s8s, om_fid=om_fid, s8_fid=th.sigma8)
    for r in runs:
        p = P[r]
        Lc = np.linalg.cholesky(p.C)
        Ck = p.C[np.ix_(p.iskm, p.iskm)]
        Li, Lik = np.linalg.inv(Lc), np.linalg.inv(np.linalg.cholesky(Ck))
        ca, cd, ba, la, ld = scan(p, Li, Lik)                                   # data covariance only
        # ---- covariance of the model over the realisations of the kernels, at the best fit of each normalisation
        fa, fd = best(ca), best(cd)
        Oa, Od = Ops(SP, make_theory(fa[0], fa[1]), bands, lcut), Ops(SP, make_theory(fd[0], fd[1]), bands, lcut)
        Ta = p.templates(Oa, s_of(Oa))
        _, b_, N_ = p.fit_auto(Ta, Li)
        ma, md = [], []
        for xi, al, fl, fb in draws:
            sh = {z: RS.shape((r, z), a.cut, al, fl, fb, xi, x0=p.shape[z]["par"]) for z in zs}
            ma.append(p.model_auto(p.templates(Oa, s_of(Oa), sh), b_, N_))
            md.append(p.model_desi(p.templates(Od, s_of(Od), sh)))
        Ka, Kd = np.cov(np.array(ma).T), np.cov(np.array(md).T)
        say(f"{r}: kernel realisations done; rms of the kernel term / data error, median over the data: auto {np.median(np.sqrt(np.diag(Ka) / np.diag(p.C))):.2f}, "
            f"desi {np.median(np.sqrt(np.diag(Kd) / np.diag(Ck))):.2f}")
        Lia, Lid = np.linalg.inv(np.linalg.cholesky(p.C + Ka)), np.linalg.inv(np.linalg.cholesky(Ck + Kd))
        ca2, cd2, ba2, la2, ld2 = scan(p, Lia, Lid)
        out = dict(ndata_auto=int(len(p.y)), npar_auto=2 * len(zs) + 2, ndata_desi=int(p.iskm.sum()), npar_desi=2)
        for name, c2, l2 in (("auto_data", ca, la), ("desi_data", cd, ld), ("auto", ca2, la2), ("desi", cd2, ld2)):
            o, s, m = best(c2)
            po, ps = c2.min(1), c2.min(0)                                       # profiles
            out[name] = dict(omegam=o, sigma8=s, chi2=m, omegam_interval=interval(oms, po)[1:3], sigma8_interval=interval(s8s, ps)[1:3],
                             sigma8_at_fid_omegam=interval(s8s, l2)[:3], chi2_at_fid=float(np.interp(th.sigma8, s8s, l2)))
            arr[f"chi2_{name}_{r}"], arr[f"line_{name}_{r}"] = c2, l2
            say(f"{r} {name:10s}: best Omega_m {o:.3f}, sigma_8 {s:.3f}, chi2 {m:.1f}; at fiducial Omega_m: sigma_8 = {out[name]['sigma8_at_fid_omegam'][0]:.3f} "
                f"({out[name]['sigma8_at_fid_omegam'][1]:.3f} to {out[name]['sigma8_at_fid_omegam'][2]:.3f}); chi2 at the fiducial point {out[name]['chi2_at_fid']:.1f}")
        arr[f"bias_auto_{r}"] = ba2
        res["runs"][r] = out
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"s8om{a.tag}.json"), "w"), indent=1)
    np.savez(os.path.join(a.out, f"s8om{a.tag}.npz"), **arr)
    say("wrote", os.path.join(a.out, f"s8om{a.tag}.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spectra")
    ap.add_argument("response")
    ap.add_argument("out")
    ap.add_argument("--split", default="all", help="area on which the kernels were measured")
    ap.add_argument("--kmax", type=float, default=0.15)
    ap.add_argument("--zmin", type=float, default=0.2)
    ap.add_argument("--zmax", type=float, default=1.0)
    ap.add_argument("--cut", type=int, default=0, help="1: kernel zero beyond about z0 + 1")
    ap.add_argument("--nreal", type=int, default=300)
    ap.add_argument("--om", type=float, nargs=3, default=[0.12, 0.60, 0.02], help="grid of Omega_m: first, last, step")
    ap.add_argument("--s8", type=float, nargs=3, default=[0.45, 1.25, 0.025], help="grid of sigma_8")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--gaussian", action="store_true", help="`response` is a directory of Gaussian response fits; "
                    "the `desi` normalisation is then not meaningful")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
