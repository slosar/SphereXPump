"""sigma_8 per redshift slice from the lensing cross-spectrum and the auto-spectrum of a map, with the uncertainty of
the redshift response carried into it (docs/SIGMA8_PLAN.md). Local: numpy, scipy, CAMB.

    python -m spherexpump.nn.sigma8 <spectra_<set>.npz> <directory with xkernel_fit_z*.npz> <output directory> \
        [--kmax 0.15] [--nreal 200] [--cut 0]

Inputs: the band powers, band-power windows and Gaussian covariances of spherexpump/nn/spectra.py, and the window
grid of spherexpump/nn/xkernel.py (training area, bands with k < 0.15 h/Mpc), from which the response of every map
is modelled.

**Response.** r(z) = a Gaussian core (centre and width free) + broad Gaussians of width 0.25 centred 0.5 below and
0.4, 0.8, 1.3, 2.0 above z0 (amplitudes free, of either sign); `--cut 1` leaves out the two farthest, so that
the response vanishes beyond about z0 + 1. The model is fitted through the grid windows: for window j of tracer T

    d_j = (1 / f_T) int dz A_j(z) r(z)  +  alpha int dz B_j(z) r(z)        (the second term for quasar windows only)

A_j: the selection of the window weighted with the matter power of its bands (the clustering term), B_j: the
magnification of the quasars of window j by the matter the map responds to (response.py), alpha = 5s - 2, and
f_T <= 1 for the LRG and BGS windows, whose measured response is an upper limit (the maps contain those galaxies).
Central values: alpha = -1.43 (response_train.json), f = 0.85.

**Spectra.** Limber, non-linear matter power of the fiducial cosmology, w_l(z) = P((l + 1/2) / chi, z) H / (c chi^2):

    C^{kappa m}_l = p1 int dz r W_cmb w_l,        C^{mm}_l = p2 int dz r^2 w_l + N,        r normalised to int r dz = 1

p1 = b A, p2 = b^2 A, A = (sigma_8 / fiducial)^2. The three numbers enter linearly, so the fit is a generalised
least squares on the bands with l <= kmax x chi(z0), with the Gaussian covariance of the lensing cross-spectra, of
the auto-spectrum and between them; sigma_8 = fiducial x p1 / sqrt(p2), b = p2 / p1. The few linear bands do not
fix N, so by default it is kept between zero and the measured auto-spectrum at l > 900, where the spectrum is flat
(`--nprior 0`: free). Lensing data sets: `act`,
`planck`, and `act+planck_noact` (ACT and, outside its mask, Planck: independent areas).

**Second route (a check).** The grid data give the response in the units of the map: R(z) = sqrt(A) b r(z), because
the DESI biases behind it were fitted in the fiducial cosmology. So p2 is known without the auto-spectrum,
p2(DESI) = (int R dz)^2, and sigma_8 = fiducial x p1 / sqrt(p2(DESI)) from the lensing cross-spectrum alone. It needs
no N but scales as 1 / f_T. `p2_over_desi` is the amplitude of the signal in the auto-spectrum in units of p2(DESI).

**Uncertainty of the response.** `nreal` joint realisations of all maps: the grid data moved by its jackknife
covariance (the same random combination of cells for all maps), alpha drawn from its error, f_LRG and f_BGS drawn
uniformly from 0.7 to 1.0. Every realisation is fitted again; the scatter of sigma_8 is sigma_nz, and
sigma_total^2 = sigma_fit^2 + sigma_nz^2. One ingredient at a time gives the budget.

**Maps against each other.** Predicted cross-spectrum of two maps from their fitted auto-spectra and responses,
sqrt(p2_i p2_j) int r_i r_j w_l, against the measured one: amplitude of the measurement in units of the
prediction over the bands with l <= kmax x chi of the lower window. A second prediction adds the white parts of
the two auto-spectra with the same overlap, O_ij sqrt(N_i N_j), O_ij = int r_i r_j / sqrt(int r_i^2 int r_j^2): what
is expected if N is the shot noise of galaxies that both maps see.

**Windows together.** Weighted mean of sigma_8 over the windows from `--zmin-comb`. Two versions. The simple one
takes the fit errors as independent between windows. The joint one (when the spectra file holds the covariance
blocks between windows, `covj_*`) draws, in every realisation, the spectra of all windows together from their
Gaussian covariance and the responses of all maps together as above, refits every window, and takes the covariance
matrix of sigma_8 from the realisations (kinds `data`: spectra only, `total`: everything); the mean is the
generalised least squares one with that matrix.

Output: sigma8<tag>.json (numbers) and sigma8<tag>.npz (curves for scripts/make_sigma8_plots.py)."""
import argparse
import glob
import json
import os

import numpy as np

from . import kernel as K
from . import response as R
from .lensing import C_KMS, COSMO

BROAD, SB = (-0.5, 0.4, 0.8, 1.3, 2.0), 0.25
F_CENTRAL, F_RANGE = 0.85, (0.7, 1.0)
DATASETS = {"act": ["act"], "planck": ["planck"], "act+planck_noact": ["act", "planck_noact"]}


class Theory(R.Theory):
    def __init__(self, cosmo=COSMO, zmax=3.6):
        super().__init__(cosmo, zmax)
        import camb
        pars = camb.set_params(H0=cosmo["H0"], ombh2=cosmo["ombh2"], omch2=cosmo["omch2"], ns=cosmo["ns"], As=cosmo["As"], DoLensing=False)
        pars.set_matter_power(redshifts=[0.0], kmax=2.0)
        res = camb.get_results(pars)
        self.sigma8 = float(np.atleast_1d(res.get_sigma8_0())[0])
        self.h = cosmo["H0"] / 100
        chis = res.comoving_radial_distance(1089.0)
        self.wcmb = 1.5 * pars.omegam * (cosmo["H0"] / C_KMS) ** 2 * (1 + self.z) * self.chi * (chis - self.chi) / chis / self.hc
        self.chi_of = lambda z: float(res.comoving_radial_distance(z)) * self.h          # Mpc / h

    def w(self, ells):
        """[nl, nz]: P(k = (l + 1/2) / chi, z) H / (c chi^2)."""
        k = (np.asarray(ells, float)[:, None] + 0.5) / self.chi[None]
        zz = np.broadcast_to(self.z[None], k.shape)
        ok = (k < 19.0) & (zz > 0.01)
        p = np.zeros(k.shape)
        p[ok] = self.pk.P(zz[ok], k[ok], grid=False)
        return p * (self.hc / self.chi ** 2)[None]


def operators(F, th):
    """The grid windows used for the response (BGS, LRG below LRG_ZMAX, quasars; sorted by redshift): their
    redshifts, tracer numbers, and the operators A, B [nwin, nz fine] of the module text (B is zero off the quasars)."""
    tr = [str(x) for x in F["tracers"]]
    st, sz = F["sl_tr"], np.round(F["sl_z"], 3)
    q = tr.index("QSO")
    use = F["ok"] & ((st == q) | (st == tr.index("BGS_BRIGHT")) | ((st == tr.index("LRG")) & (sz < R.LRG_ZMAX)))
    o = np.flatnonzero(use)
    o = o[np.argsort(sz[o])]
    sigw, edges, lin = float(F["sigw"]), F["edges"], F["lin"]
    bq = R.XK.bias_at(tr, st, sz)
    A, B, wcache, ncache = np.zeros((len(o), len(th.z))), np.zeros((len(o), len(th.z))), {}, {}
    for i, s in enumerate(o):
        t = int(st[s])
        if t not in ncache:
            n = np.zeros(len(th.z))
            e = F[f"fine_edges_{t}"]
            i0 = int(round(e[0] / th.dz))
            n[i0:i0 + len(e) - 1] = np.maximum(F[f"fine_n_{t}"], 0.0)
            ncache[t] = n
        bands = tuple(np.flatnonzero(lin[:, s]))
        if bands not in wcache:
            wcache[bands] = th.wbar(np.concatenate([np.arange(edges[b], edges[b + 1]) for b in bands]).astype(np.float64))
        wb = wcache[bands]
        p = ncache[t] * K.gauss(th.z, sz[s], sigw)
        p /= p.sum() * th.dz
        den, I = (p * p * wb).sum() * th.dz, (p * p).sum() * th.dz
        A[i] = I / den * p * wb * th.dz
        if t == q:
            a1 = (np.cumsum(p[::-1])[::-1] - 0.5 * p) * th.dz
            a2 = (np.cumsum((p / th.chi)[::-1])[::-1] - 0.5 * p / th.chi) * th.dz
            g = th.pref * (1 + th.z) * th.chi / th.hc * (a1 - th.chi * a2)
            B[i] = I / (bq[s] * den) * g * wb * th.dz
    return sz[o], st[o], tr, A, B


def basis(z, z0, mu, s, cut):
    cen = [z0 + d for d in (BROAD[:3] if cut else BROAD) if 0.05 < z0 + d < 3.3]
    return np.array([np.exp(-0.5 * ((z - mu) / s) ** 2)] + [np.exp(-0.5 * ((z - c) / SB) ** 2) for c in cen])


def fit_shape(Op, d, e, z, z0, sig, cut, x0=None):
    """Smooth response through the grid windows: Op [nwin, nz] maps r(z) to the data d (errors e). The centre and
    width of the core are found by least squares, the amplitudes are linear. Returns r(z), chi2, (mu, s), amplitudes."""
    from scipy.optimize import least_squares

    def lin(par):
        Bz = basis(z, z0, par[0], par[1], cut)
        M = (Op @ Bz.T) / e[:, None]
        c = np.linalg.lstsq(M, d / e, rcond=None)[0]
        return M @ c - d / e, c, Bz
    lo, hi = np.array([z0 - 0.25, 0.4 * sig]), np.array([z0 + 0.25, 3.0 * sig])
    x0 = np.clip(np.array([z0, sig]) if x0 is None else x0, lo + 1e-6, hi - 1e-6)
    sol = least_squares(lambda p: lin(p)[0], x0, bounds=(lo, hi), x_scale=[0.05, 0.05], xtol=1e-6, ftol=1e-8)
    res, c, Bz = lin(sol.x)
    return c @ Bz, float((res ** 2).sum()), sol.x, c


class Response:
    """Grid data and operators of all maps of a directory of xkernel_fit files (one split, the `lin` bands)."""

    def __init__(self, d, th, split="train"):
        self.th, self.maps = th, {}
        J = json.load(open(os.path.join(d, f"response_{split}.json")))
        self.alpha, self.alpha_err = J["alpha"], J["alpha_err"]
        for f in sorted(glob.glob(os.path.join(d, "xkernel_fit_z*.npz"))):
            F = np.load(f)
            zg, dd, dj, isq = R.data(F, split, "lin")
            zo, st, tr, A, B = operators(F, th)
            if not np.allclose(zo, zg):
                raise SystemExit("windows of the data and of the operators differ")
            rms = np.sqrt(F[f"{split}_all_mm"][:, int(np.flatnonzero(F["sl_tr"] == tr.index("QSO"))[0])])   # what response.data divides by
            for i, run in enumerate([str(x) for x in F["maps"]]):
                self.maps[run, round(float(F["z0"]), 3)] = dict(z0=float(F["z0"]), sigma_z=float(F["sigma_z"]), zg=zg, d=dd[i], dj=dj[:, i],
                                                                isq=isq, lrg=st == tr.index("LRG"), bgs=st == tr.index("BGS_BRIGHT"), A=A, B=B,
                                                                rms=float(rms[i]))
        self.ncell = next(iter(self.maps.values()))["dj"].shape[0]

    def shape(self, key, cut, alpha=None, f_lrg=F_CENTRAL, f_bgs=F_CENTRAL, xi=None, x0=None):
        """Normalised r(z) of one map for one realisation of the inputs (xi: weights of the jackknife cells)."""
        m, th = self.maps[key], self.th
        alpha = self.alpha if alpha is None else alpha
        scale = np.where(m["lrg"], 1 / f_lrg, np.where(m["bgs"], 1 / f_bgs, 1.0))
        Op = scale[:, None] * m["A"] + alpha * m["B"]
        n = m["dj"].shape[0]
        e = R.jk_err(m["dj"])
        d = m["d"] if xi is None else m["d"] + np.sqrt((n - 1) / n) * xi @ (m["dj"] - m["dj"].mean(0))
        r, chi2, par, c = fit_shape(Op, d, e, th.z, m["z0"], m["sigma_z"], cut, x0)
        norm = r.sum() * th.dz
        return dict(r=r / norm, chi2=chi2, ndata=len(d), npar=2 + len(c), par=par, model=Op @ r, d=d, e=e, norm=norm,
                    p2_desi=float((norm * m["rms"]) ** 2))


class Spectra:
    """Band powers and the operators that turn r(z) into theory band powers."""

    def __init__(self, path, th, kmax, nprior=1):
        S = np.load(path)
        self.S, self.th, self.nprior = S, th, nprior
        self.z0, self.runs, self.leff = [round(float(z), 3) for z in S["z0"]], [str(x) for x in S["runs"]], S["leff"]
        lmax = int(S["lmax"])
        nodes = np.unique(np.round(np.geomspace(2, lmax, 70)).astype(int))
        w = th.w(nodes)
        ell = np.arange(lmax + 1)
        IL = np.zeros((lmax + 1, len(nodes)))
        x, xn = np.log(np.maximum(ell, 2)), np.log(nodes)
        j = np.clip(np.searchsorted(xn, x) - 1, 0, len(nodes) - 2)
        t = (x - xn[j]) / (xn[j + 1] - xn[j])
        IL[ell, j], IL[ell, j + 1] = 1 - t, t
        IL[:2] = 0
        self.op_mm = S["bpw_mm_all"].astype(float) @ IL @ (w * th.dz)
        self.one_mm = S["bpw_mm_all"].astype(float).sum(1)
        self.op_km = {c: S[f"bpw_km_{c}"].astype(float) @ IL @ (w * th.wcmb[None] * th.dz) for c in ("act", "planck", "planck_noact")}
        self.lfit = {z: kmax * th.chi_of(z) for z in self.z0}

    def sel(self, z):
        return self.S["edges"][1:] - 1 <= max(self.lfit[z], self.S["edges"][1] - 1)       # at least the first band

    def data(self, ir, iz, cs):
        s = self.sel(self.z0[iz])
        return np.concatenate([self.S[f"cl_km_{c}"][ir, iz][s] for c in cs] + [self.S["cl_mm"][ir, iz, iz][s]])

    def joint(self, ir, cs):
        """Covariance of the data vectors of all windows of a run together (order of `data`), from the blocks between
        windows of spectra.py: a square root M (draw = M @ unit normals) and the slice of every window. Lensing
        configurations on different areas are independent."""
        S, nk, sl, n = self.S, len(cs), {}, 0
        for z in self.z0:
            m = (nk + 1) * int(self.sel(z).sum())
            sl[z], n = slice(n, n + m), n + m
        C = np.zeros((n, n))
        for i, zi in enumerate(self.z0):
            si = self.sel(zi)
            ni = int(si.sum())
            for j, zj in enumerate(self.z0):
                sj = self.sel(zj)
                nj = int(sj.sum())
                B = np.zeros(((nk + 1) * ni, (nk + 1) * nj))
                for k, c in enumerate(cs):
                    B[k * ni:(k + 1) * ni, k * nj:(k + 1) * nj] = S[f"covj_kk_{c}"][ir, i, j][np.ix_(si, sj)]
                    B[k * ni:(k + 1) * ni, nk * nj:] = S[f"covj_km_{c}"][ir, i, j][np.ix_(si, sj)]
                    B[nk * ni:, k * nj:(k + 1) * nj] = S[f"covj_km_{c}"][ir, j, i][np.ix_(sj, si)].T
                B[nk * ni:, nk * nj:] = S["covj_mm"][ir, i, j][np.ix_(si, sj)]
                C[sl[zi], sl[zj]] = B
        C = 0.5 * (C + C.T)
        d = np.sqrt(np.diag(C))
        w, V = np.linalg.eigh(C / np.outer(d, d))
        return d[:, None] * V * np.sqrt(np.maximum(w, 1e-8 * w.max())), sl, float(w.min() / w.max())

    def fit(self, ir, iz, r, cs, y=None):
        """GLS of (p1, p2, N) for one map on the lensing configurations cs. Returns a dict, or None without bands."""
        S, z = self.S, self.z0[iz]
        s = self.sel(z)
        nb = int(s.sum())
        nk = len(cs)
        y = self.data(ir, iz, cs) if y is None else y
        X = np.zeros((len(y), 3))
        cov = np.zeros((len(y), len(y)))
        for k, c in enumerate(cs):
            a = slice(k * nb, (k + 1) * nb)
            X[a, 0] = (self.op_km[c] @ r)[s]
            cov[a, a] = S[f"cov_km_{c}"][ir, iz][np.ix_(s, s)]
            cov[a, nk * nb:] = S[f"cov_km_mm_{c}"][ir, iz][np.ix_(s, s)]
            cov[nk * nb:, a] = cov[a, nk * nb:].T
        X[nk * nb:, 1], X[nk * nb:, 2] = (self.op_mm @ r ** 2)[s], self.one_mm[s]
        cov[nk * nb:, nk * nb:] = S["cov_auto"][ir, iz][np.ix_(s, s)]
        ic = np.linalg.inv(cov)
        H, g = X.T @ ic @ X, X.T @ ic @ y
        npl = float(S["cl_mm"][ir, iz, iz][self.leff > 900].min())            # the auto-spectrum where it is flat: N lies below it
        if self.nprior:                                                       # N uniform in [0, plateau], as a Gaussian of the same mean and rms
            H[2, 2] += 12 / npl ** 2
            g[2] += 0.5 * npl * 12 / npl ** 2
        sc = np.sqrt(np.diag(H))
        if np.linalg.cond(H / np.outer(sc, sc)) > 1e10:                       # N free with one band: nothing to fit
            cp, p = np.full((3, 3), np.nan), np.full(3, np.nan)
        else:
            cp = np.linalg.inv(H)
            p = cp @ g
        res = y - X @ p
        out = dict(p=p, cov=cp, chi2=float(res @ ic @ res), ndata=len(y), nbands=nb, lmax=float(S["edges"][1:][s].max() - 1), model=X @ p, y=y,
                   err=np.sqrt(np.diag(cov)), plateau=npl)
        if p[0] > 0 and p[1] > 0:
            g = np.array([1 / p[0], -0.5 / p[1], 0.0])
            out.update(sigma8=float(self.th.sigma8 * p[0] / np.sqrt(p[1])), sigma8_err=float(self.th.sigma8 * p[0] / np.sqrt(p[1]) * np.sqrt(g @ cp @ g)),
                       b=float(p[1] / p[0]))
        else:
            out.update(sigma8=float("nan"), sigma8_err=float("nan"), b=float("nan"))
        # the lensing cross-spectra alone: p1 and its error
        xk, ick = X[:nk * nb, 0], np.linalg.inv(cov[:nk * nb, :nk * nb])
        out["p1_km"], out["p1_km_err"] = float(xk @ ick @ y[:nk * nb] / (xk @ ick @ xk)), float(1 / np.sqrt(xk @ ick @ xk))
        out["snr_km"] = out["p1_km"] / out["p1_km_err"]
        # effective number density at b = 1: p2 / (A N), per deg2
        A = (out["sigma8"] / self.th.sigma8) ** 2
        out["neff_b1_deg2"] = float(p[1] / (A * p[2]) * (np.pi / 180) ** 2) if p[2] > 0 and A > 0 else float("nan")
        return out


def run(a):
    th = Theory()
    SP = Spectra(a.spectra, th, a.kmax, a.nprior)
    if a.gaussian:
        from .gaussian_kernels import GaussianResponse
        RS = GaussianResponse(a.response, th)
    else:
        RS = Response(a.response, th, a.split)
    S = SP.S
    rng = np.random.default_rng(a.seed)
    keys = [(r, z) for r in SP.runs for z in SP.z0 if (r, z) in RS.maps]
    print(f"fiducial sigma_8 {th.sigma8:.4f}; {len(keys)} maps; alpha {RS.alpha:+.2f} +- {RS.alpha_err:.2f}; kmax {a.kmax} h/Mpc; "
          f"{'response zero beyond about z0 + 1' if a.cut else 'broad component free'}; "
          f"{'N between 0 and the auto-spectrum at l > 900' if a.nprior else 'N free'}")
    # ---- central fit
    cen, shapes = {}, {}
    for key in keys:
        ir, iz = SP.runs.index(key[0]), SP.z0.index(key[1])
        sh = RS.shape(key, a.cut)
        shapes[key] = sh
        cen[key] = {ds: SP.fit(ir, iz, sh["r"], cs) for ds, cs in DATASETS.items()}
    # ---- realisations of the response
    # kinds: which ingredients move (noise of the response, alpha, scale of the LRG and BGS windows, the measured spectra).
    # `data` and `total` draw the spectra of all windows of a run jointly from their covariance, so the realisations
    # carry the correlation of the measurements between windows.
    kinds = {"all": (1, 1, 1, 0), "noise": (1, 0, 0, 0), "alpha": (0, 1, 0, 0), "scale": (0, 0, 1, 0)}
    have_joint = "covj_mm" in S.files
    if have_joint:
        kinds.update(data=(0, 0, 0, 1), total=(1, 1, 1, 1))
        JN = {(run, ds): SP.joint(SP.runs.index(run), cs) for run in SP.runs for ds, cs in DATASETS.items()}
        print("joint covariance of the spectra of all windows: smallest / largest eigenvalue of the correlation matrix "
              + ", ".join(f"{k[0]} {k[1]} {v[2]:.1e}" for k, v in JN.items()))
    nk = dict(all=a.nreal, total=2 * a.nreal, data=a.nreal)
    draws = {k: {key: {ds: [] for ds in DATASETS} for key in keys} for k in kinds}
    rdraw = {key: [] for key in keys}
    ddraw = {key: {ds: [] for ds in DATASETS} for key in keys}
    for kind, (jn, ja, js, jd) in kinds.items():
        for _ in range(nk.get(kind, max(a.nreal // 2, 2))):
            xi = rng.standard_normal(RS.ncell) if jn else None
            al = RS.alpha + (rng.standard_normal() * RS.alpha_err if ja else 0.0)
            fl, fb = (rng.uniform(*F_RANGE), rng.uniform(*F_RANGE)) if js else (F_CENTRAL, F_CENTRAL)
            eps = {k: v[0] @ rng.standard_normal(v[0].shape[1]) for k, v in JN.items()} if jd else None
            for key in keys:
                ir, iz = SP.runs.index(key[0]), SP.z0.index(key[1])
                sh = RS.shape(key, a.cut, al, fl, fb, xi, x0=shapes[key]["par"]) if (jn or ja or js) else shapes[key]
                if kind == "all":
                    rdraw[key].append(sh["r"])
                for ds, cs in DATASETS.items():
                    y = SP.data(ir, iz, cs) + eps[key[0], ds][JN[key[0], ds][1][key[1]]] if jd else None
                    ft = SP.fit(ir, iz, sh["r"], cs, y=y)
                    draws[kind][key][ds].append(ft["sigma8"])
                    if kind == "all":
                        ddraw[key][ds].append(th.sigma8 * ft["p1_km"] / np.sqrt(sh["p2_desi"]))
    # ---- maps against each other
    cross = {}
    for run in SP.runs:
        ir = SP.runs.index(run)
        zs = [z for z in SP.z0 if (run, z) in cen]
        amp, err, ampn, over = (np.full((len(SP.z0), len(SP.z0)), np.nan) for _ in range(4))
        pred_all, predn_all = {}, {}
        for z1 in zs:
            for z2 in zs:
                i, j = SP.z0.index(z1), SP.z0.index(z2)
                if j <= i:
                    continue
                p2i, p2j = cen[run, z1]["act+planck_noact"]["p"][1], cen[run, z2]["act+planck_noact"]["p"][1]
                if not (p2i > 0 and p2j > 0):
                    continue
                ri, rj = shapes[run, z1]["r"], shapes[run, z2]["r"]
                pred = np.sqrt(p2i * p2j) * (SP.op_mm @ (ri * rj))
                # the white parts of the two auto-spectra, if they are the shot noise of the same galaxies: the same overlap
                ni, nj = (max(cen[run, zz]["act+planck_noact"]["p"][2], 0.0) for zz in (z1, z2))
                ov = float((ri * rj).sum() / np.sqrt((ri * ri).sum() * (rj * rj).sum()))
                pred_n = pred + ov * np.sqrt(ni * nj) * SP.one_mm
                pred_all[f"{i}_{j}"], predn_all[f"{i}_{j}"] = pred, pred_n
                s = SP.sel(z1)
                ic = np.linalg.inv(S["cov_cross"][ir, i, j][np.ix_(s, s)])
                den, denn = pred[s] @ ic @ pred[s], pred_n[s] @ ic @ pred_n[s]
                amp[i, j], err[i, j] = (pred[s] @ ic @ S["cl_mm"][ir, i, j][s]) / den, 1 / np.sqrt(den)
                ampn[i, j], over[i, j] = (pred_n[s] @ ic @ S["cl_mm"][ir, i, j][s]) / denn, ov
        cross[run] = dict(amp=amp, err=err, pred=pred_all, ampn=ampn, predn=predn_all, over=over)
    # ---- output
    sdraw = {}
    res = dict(sigma8_fid=th.sigma8, response_area=a.split, kmax=a.kmax, cut=a.cut, nprior=a.nprior, nreal=a.nreal, alpha=RS.alpha, alpha_err=RS.alpha_err, f_central=F_CENTRAL,
               f_range=F_RANGE, spectra=a.spectra, maps={})
    arr = dict(z=th.z, leff=SP.leff, z0=np.array(SP.z0), runs=np.array(SP.runs), wcmb=th.wcmb)
    for key in keys:
        run, z = key
        sh = shapes[key]
        e = dict(z0=z, run=run, lfit=SP.lfit[z], shape=dict(chi2=sh["chi2"], ndata=sh["ndata"], npar=sh["npar"], centre=float(sh["par"][0]),
                 width=float(sh["par"][1]), mean_z=float((sh["r"] * th.z).sum() * th.dz)), data={})
        for ds in DATASETS:
            c = cen[key][ds]
            sd = {k: float(np.nanstd(draws[k][key][ds])) for k in kinds}
            sdraw[f"{ds} {run} {z}"] = np.array(draws["all"][key][ds])
            bad = float(np.mean(~np.isfinite(draws["all"][key][ds])))
            e["data"][ds] = dict(sigma8=c["sigma8"], err_fit=c["sigma8_err"], err_nz=sd["all"], err_total=float(np.hypot(c["sigma8_err"], sd["all"])),
                                 budget=dict(noise=sd["noise"], alpha=sd["alpha"], scale=sd["scale"]), draws_failed=bad,
                                 mean_draws=float(np.nanmean(draws["all"][key][ds])), b=c["b"], p=c["p"].tolist(),
                                 p_err=np.sqrt(np.diag(c["cov"])).tolist(), chi2=c["chi2"], ndata=c["ndata"], nbands=c["nbands"], lmax=c["lmax"],
                                 snr_km=c["snr_km"], neff_b1_deg2=c["neff_b1_deg2"], plateau=c["plateau"],
                                 # second route: the normalisation of the response from DESI in place of the auto-spectrum
                                 sigma8_desi=float(th.sigma8 * c["p1_km"] / np.sqrt(sh["p2_desi"])),
                                 sigma8_desi_err_fit=float(th.sigma8 * c["p1_km_err"] / np.sqrt(sh["p2_desi"])),
                                 sigma8_desi_err_nz=float(np.nanstd(ddraw[key][ds])), p2_over_desi=float(c["p"][1] / sh["p2_desi"]))
        res["maps"][f"{run} {z}"] = e
        tag = f"{run}_{z}"
        arr[f"r_{tag}"], arr[f"rdraw_{tag}"] = sh["r"], np.percentile(np.array(rdraw[key]), [16, 84], axis=0)
        arr[f"grid_{tag}"] = np.array([RS.maps[key]["zg"], sh["d"] / sh["norm"], sh["e"] / sh["norm"], sh["model"] / sh["norm"]])
        ir, iz = SP.runs.index(run), SP.z0.index(z)
        p = cen[key]["act+planck_noact"]["p"]
        arr[f"th_mm_{tag}"] = np.array([p[1] * (SP.op_mm @ sh["r"] ** 2), p[2] * SP.one_mm])
        for c in ("act", "planck", "planck_noact"):
            pc = cen[key]["planck" if c == "planck" else "act+planck_noact"]["p"] if c != "act" else cen[key]["act"]["p"]
            arr[f"th_km_{c}_{tag}"] = np.array([pc[0] * (SP.op_km[c] @ sh["r"]), cen[key]["act+planck_noact"]["p"][0] * (SP.op_km[c] @ sh["r"])])
    for run in SP.runs:
        arr[f"cross_amp_{run}"], arr[f"cross_err_{run}"] = cross[run]["amp"], cross[run]["err"]
        arr[f"cross_ampn_{run}"], arr[f"cross_overlap_{run}"] = cross[run]["ampn"], cross[run]["over"]
        for k, v in cross[run]["pred"].items():
            arr[f"cross_pred_{run}_{k}"], arr[f"cross_predn_{run}_{k}"] = v, cross[run]["predn"][k]
    # ---- the windows together: weighted mean per run and data set; the response error from the joint realisations
    res["combined"] = {}
    for run in SP.runs:
        for ds in DATASETS:
            zs = [z for z in SP.z0 if (run, z) in cen and np.isfinite(cen[run, z][ds]["sigma8"]) and z >= a.zmin_comb]
            v, ef = (np.array([cen[run, z][ds][q] for z in zs]) for q in ("sigma8", "sigma8_err"))
            D = np.array([sdraw[f"{ds} {run} {z}"] for z in zs])
            if not zs:
                continue
            w = 1 / (ef ** 2 + np.nanvar(D, axis=1))
            w /= w.sum()
            res["combined"][f"{run} {ds}"] = dict(windows=zs, sigma8=float(w @ v), err_fit=float(np.sqrt((w ** 2 * ef ** 2).sum())),
                                                 err_nz=float(np.nanstd(w @ D)), chi2=float((((v - w @ v) ** 2) / (ef ** 2 + np.nanvar(D, axis=1))).sum()))
            if not have_joint:
                continue
            # with the covariance between windows: every realisation moves the response of all maps and the spectra of
            # all windows together; the mean is the generalised least squares one
            T, Dd = (np.array([draws[k][run, z][ds] for z in zs]) for k in ("total", "data"))
            ok = np.isfinite(T).all(0)
            C, Cd, Cr = np.cov(T[:, ok]), np.cov(Dd[:, np.isfinite(Dd).all(0)]), np.cov(D[:, np.isfinite(D).all(0)])
            iC = np.linalg.inv(C) * (ok.sum() - len(zs) - 2) / (ok.sum() - 1)                      # Hartlap factor
            wg = iC.sum(1) / iC.sum()
            m = float(wg @ v)
            sig = np.sqrt(np.diag(C))
            res["combined"][f"{run} {ds}"].update(joint=dict(
                sigma8=m, err=float(1 / np.sqrt(iC.sum())), err_data=float(np.sqrt(wg @ Cd @ wg)), err_response=float(np.sqrt(wg @ Cr @ wg)),
                chi2=float((v - m) @ iC @ (v - m)), weights=wg.tolist(), draws_used=int(ok.sum()), err_window=sig.tolist(),
                err_window_data=np.sqrt(np.diag(Cd)).tolist(), corr=(C / np.outer(sig, sig)).tolist(),
                corr_data=(Cd / np.sqrt(np.outer(np.diag(Cd), np.diag(Cd)))).tolist(),
                # for comparison: the same weights as if the windows were independent
                err_diag_weights=float(np.sqrt(w @ C @ w)), sigma8_diag_weights=float(w @ v)))
            arr[f"corr_{run}_{ds}"], arr[f"corr_data_{run}_{ds}"] = C / np.outer(sig, sig), Cd / np.sqrt(np.outer(np.diag(Cd), np.diag(Cd)))
            arr[f"cov_{run}_{ds}"], arr[f"corr_z_{run}_{ds}"] = C, np.array(zs)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"sigma8{a.tag}.json"), "w"), indent=1)
    np.savez(os.path.join(a.out, f"sigma8{a.tag}.npz"), **arr)
    for run in SP.runs:
        print(f"\n{run}: sigma_8 per window, data set act+planck_noact (fit error, response error, total) | act | planck | bias | chi2 / data | "
              f"bands to l | C^km S/N | n_eff(b=1) per deg2 | response: centre, width, mean z, chi2 / (data - parameters) | second route: sigma_8 from C^km and the "
              f"DESI normalisation of the response | signal of the auto-spectrum / DESI normalisation")
        for z in SP.z0:
            if (run, z) not in cen:
                continue
            e = res["maps"][f"{run} {z}"]
            d = e["data"]
            x = d["act+planck_noact"]
            print(f"  {z:.1f}  {x['sigma8']:6.3f} ± {x['err_fit']:.3f} ± {x['err_nz']:.3f} = {x['err_total']:.3f} | {d['act']['sigma8']:6.3f} ± {d['act']['err_total']:.3f} | "
                  f"{d['planck']['sigma8']:6.3f} ± {d['planck']['err_total']:.3f} | {x['b']:8.3g} | {x['chi2']:5.1f} / {x['ndata']:2d} | {x['lmax']:5.0f} | {x['snr_km']:5.1f} | "
                  f"{x['neff_b1_deg2']:8.3g} | {e['shape']['centre']:.3f} {e['shape']['width']:.3f} {e['shape']['mean_z']:.3f} {e['shape']['chi2']:5.1f} / {e['shape']['ndata'] - e['shape']['npar']}"
                  f" | {x['sigma8_desi']:6.3f} ± {x['sigma8_desi_err_fit']:.3f} ± {x['sigma8_desi_err_nz']:.3f} | {x['p2_over_desi']:5.2f}")
    print("\nweighted mean over the windows from z0 =", a.zmin_comb, "(fit errors taken as independent between windows; response error from the joint realisations):")
    for k, c in res["combined"].items():
        print(f"  {k:30s} {c['sigma8']:.3f} ± {c['err_fit']:.3f} (fit) ± {c['err_nz']:.3f} (response); chi2 of one value {c['chi2']:.1f} for {len(c['windows'])} windows")
    if have_joint:
        print("\nwith the covariance between windows (spectra of all windows and responses of all maps drawn together):")
        for k, c in res["combined"].items():
            j = c["joint"]
            cn = np.array(j["corr"])
            cd = np.array(j["corr_data"])
            print(f"  {k:30s} {j['sigma8']:.3f} ± {j['err']:.3f} (data {j['err_data']:.3f}, response {j['err_response']:.3f}); chi2 {j['chi2']:.1f} for {len(c['windows'])} windows; "
                  f"correlation of neighbouring windows {np.diag(cn, 1).min():.2f} to {np.diag(cn, 1).max():.2f} (data alone {np.diag(cd, 1).min():.2f} to {np.diag(cd, 1).max():.2f}); "
                  f"error of the mean with independent-window weights {j['err_diag_weights']:.3f}")
    print("wrote", os.path.join(a.out, f"sigma8{a.tag}.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spectra")
    ap.add_argument("response")
    ap.add_argument("out")
    ap.add_argument("--kmax", type=float, default=0.15, help="h/Mpc: bands with l <= kmax x chi(z0) are fitted")
    ap.add_argument("--nreal", type=int, default=200)
    ap.add_argument("--cut", type=int, default=0, help="1: no broad component beyond about z0 + 1")
    ap.add_argument("--nprior", type=int, default=1, help="1: the white noise N lies between zero and the measured auto-spectrum at l > 900 "
                    "(a Gaussian prior with the mean and rms of that uniform range); 0: N free")
    ap.add_argument("--zmin-comb", type=float, default=0.3, help="windows from this z0 enter the weighted mean")
    ap.add_argument("--split", default="train", help="area on which the response was measured (xkernel_fit files and response_<split>.json): "
                    "train, or all = training + validation + held-out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--gaussian", action="store_true", help="`response` is a directory of Gaussian response fits "
                    "(scripts/select_gaussian_response.py); kernels and their realisations come from gaussian_kernels.py")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
