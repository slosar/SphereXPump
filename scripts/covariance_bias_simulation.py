"""Monte Carlo of the response fit with a Gaussian covariance made from the measured spectra against one made
from the true spectra (why slice_covariance.py uses model spectra).

    python scripts/covariance_bias_simulation.py [number of simulations, default 40] [fsky, default 0.23]

Band structure, templates and signal-to-noise are those of the z0 = 0.5 penalised map: the truth is the
one-Gaussian fit made with the within-slice covariance, and the noise level comes from the diagonal of the old
covariance reports/nn_sigma8/data/namaster_cov_z0500.npz (made from the measured spectra). Modes are Gaussian
and bands independent. In every band the fields (map and slices) are drawn, the cross-spectra and the two
covariances are formed, and the Gaussian response model is fitted. Result of 2026-12-08 (40 simulations): with
the covariance from the simulated spectra the response amplitude is 0.225 for a truth of 0.354, the white
amplitude 1.63e-7 for 0.50e-7, chi2 898 for 971 bands, as in the real fit of that time (0.224, 1.59e-7, 906);
with the true spectra the fit is unbiased and chi2 is 970.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
import sys, json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from gaussian_response_z0500 import Theory, sr, optimize
from shared_gaussian_z0500 import gaussians, joint_profile, NOISE_UNIT
from spherexpump.nn import response as R
from spherexpump.nn.target_multi import bias_ext

DATA = ROOT / "reports/nn_sigma8/data"
_th = None
def theory():
    global _th
    if _th is None:
        _th = Theory(nonlinear=False)
    return _th

def all_templates(full, th):
    """As sr.templates on the quadrature grid, but the magnification kernel is returned for every tracer."""
    ell = np.arange(int(full["edges"][-1]))
    k = (ell[:, None] + 0.5) / th.chi
    zz = np.broadcast_to(th.z, k.shape)
    valid = (k < 19.) & (zz > 0.01)
    w = np.zeros_like(k)
    w[valid] = th.pk.P(zz[valid], k[valid], grid=False)
    w *= th.hc * th.dz / th.chi**2
    out = []
    for tr in sr.TRACERS:
        for z, p in sr.slice_windows(full, th, tr):
            density = w * (float(bias_ext(tr, np.array([z]))[0]) * p)
            behind = np.cumsum(p[::-1])[::-1] - th.chi * np.cumsum((p / th.chi)[::-1])[::-1]
            g = th.pref * (1 + th.z) * th.chi / th.hc * behind * th.dz
            lcut = .15 * np.interp(z, th.z, th.chi) * R.COSMO["H0"] / 100
            sel = (full["edges"][:-1] >= 30) & (full["edges"][1:] - 1 <= lcut)
            out.append((tr, sel, density, w * g, p * th.dz))
    return out

class Map:
    def __init__(self, tag, delete=-1):
        th = theory()
        self.tag = tag
        self.bands = DATA / "response_fit/bands_prod"
        cov = np.load(DATA / f"namaster_cov_{tag}.npz")
        self.C = cov["cov"]; self.fs = cov["fit_slice"]; self.fb = cov["fit_band"]; self.nodes = cov["z"]
        self.label = str(cov["map"]); self.edges = cov["edges"]; self.tracers = cov["tracers"]
        with np.load(self.bands / "bands_-1.npz") as full:
            self.im = list(full["maps"]).index(self.label)
            self.tpl = all_templates(full, th)
            self.n = int(full["regions"])
        self.z = th.z
        self.obs, win = self.vec(-1)
        self.den = np.vstack([w @ t[2] for w, t in zip(win, self.tpl)])
        self.mag = np.vstack([w @ t[3] for w, t in zip(win, self.tpl)])
        self.white = np.vstack([w.sum(1)[:, None] * t[4] for w, t in zip(win, self.tpl)])
        self.tr = np.array([self.tpl[j][0] for j in self.fs])
        self.fit = json.loads((DATA / f"gaussian_selection_frac50/{tag}.json").read_text())
        self.pars = np.array(self.fit["trials"][self.fit["retained"]-1]["full"])
        self.z0 = int(tag[1:]) / 1000

    def vec(self, j):
        with np.load(self.bands / f"bands_{j}.npz") as f:
            obs = np.concatenate([cl[self.im, t[1]] for tr in sr.TRACERS for cl, t in
                                  zip(f[f"{tr}_cl"], [t for t in self.tpl if t[0] == tr], strict=True)])
            win = [f[f"{t[0]}_bpw"][t[1]] for t in self.tpl]
        return obs, win

    def alpha_vec(self, alpha):
        """alpha: dict tracer -> coefficient (missing = 0)."""
        return np.array([alpha.get(t, 0.) for t in self.tr])

    def response_op(self, alpha):
        return self.den + self.alpha_vec(alpha)[:, None] * self.mag

    def model(self, pars, alpha):
        pars = np.atleast_2d(pars)
        shapes = gaussians(self.z, pars[:, 0], pars[:, 1])
        mR = self.response_op(alpha) @ (shapes @ pars[:, 2])
        mN = self.white @ (shapes @ pars[:, 3])
        return mR, mN

    def whiten(self, keep=None, cov=None):
        keep = np.arange(len(self.obs)) if keep is None else keep
        C = self.C if cov is None else cov
        return keep, np.linalg.cholesky(C[np.ix_(keep, keep)])

    def fit_gauss(self, alpha, keep=None, cov=None, start=None, extra=None):
        """Fit Gaussians (centre, width shared; response and white amplitudes) on the rows `keep`.
        extra: additional linear nuisance columns [N, k] (raw units), profiled with the amplitudes.
        Returns pars [k,4], chi2, extra amplitudes."""
        keep, L = self.whiten(keep, cov)
        y = solve_triangular(L, self.obs[keep], lower=True)
        hr = solve_triangular(L, self.response_op(alpha)[keep], lower=True)
        hn = solve_triangular(L, self.white[keep] * NOISE_UNIT, lower=True)
        ex = None if extra is None else solve_triangular(L, extra[keep], lower=True)
        if ex is not None:   # project the nuisance columns out of data and operators
            q, _ = np.linalg.qr(ex)
            P = lambda a: a - q @ (q.T @ a)
            y, hr, hn = P(y), P(hr), P(hn)
        start = self.pars[:, :2] if start is None else np.atleast_2d(start)
        val, c, w, amps = optimize(self.z, (hr, hn), y, start[:, 0].copy(), start[:, 1].copy(), True,
                                   (self.nodes[0], self.nodes[-1]), profile_fn=joint_profile)
        a, b = np.split(amps, 2)
        pars = np.column_stack((c, w, a, b * NOISE_UNIT))
        coef = None
        if ex is not None:
            mR, mN = self.model(pars, alpha)
            r = solve_triangular(L, (self.obs - mR - mN)[keep], lower=True)
            coef = np.linalg.lstsq(ex, r, rcond=None)[0]
        return pars, val, coef

    def slice_means(self, vecs):
        """Mode-weighted mean per slice of each vector in vecs, and the NaMaster error of the mean."""
        out, err = [], []
        for j in range(len(self.nodes)):
            idx = np.flatnonzero(self.fs == j)
            modes = np.diff(self.edges.astype(float)**2)[self.fb[idx]]
            w = modes / modes.sum()
            out.append([w @ v[idx] for v in vecs])
            err.append(np.sqrt(w @ self.C[np.ix_(idx, idx)] @ w))
        return np.array(out), np.array(err)


tag = "z0500"; nsim = int(sys.argv[1]) if len(sys.argv) > 1 else 40; FSKY = float(sys.argv[2]) if len(sys.argv) > 2 else 0.23
M = Map(tag); A0 = {"QSO": M.fit["fixed_alpha"]}
start = M.pars[:1, :2]
Cb = M.C * (M.fs[:, None] == M.fs[None])
truth, _, _ = M.fit_gauss(A0, cov=Cb, start=start)          # fit that goes through the points
t = sum(M.model(truth, A0))
modes = (M.edges[1:]**2 - M.edges[:-1]**2).astype(float); nu = np.round(FSKY * modes).astype(int)
diag = np.diag(M.C); s = np.sqrt(np.maximum(nu[M.fb] * diag - t**2, 0.05 * nu[M.fb] * diag)); r = t / s
ns = len(M.nodes)
# slice-slice correlation, averaged over bands, for separations 1 and 2
G = np.eye(ns)
sig = np.sqrt(diag)
for a in range(ns):
    for c in range(a+1, min(a+3, ns)):
        vals = []
        for b in np.unique(M.fb):
            i = np.flatnonzero((M.fs == a) & (M.fb == b)); j = np.flatnonzero((M.fs == c) & (M.fb == b))
            if len(i) and len(j):
                i, j = i[0], j[0]
                vals.append(M.C[i, j] / (sig[i]*sig[j]) * np.sqrt((1+r[i]**2)*(1+r[j]**2)) - r[i]*r[j])
        G[a, c] = G[c, a] = np.mean(vals)
print("slice-slice correlations, separation 1:", np.round(np.diag(G, 1), 2))
blocks = []
for b in np.unique(M.fb):
    idx = np.flatnonzero(M.fb == b); sl = M.fs[idx]
    Sig = np.zeros((len(idx)+1, len(idx)+1)); Sig[0, 0] = 1; Sig[0, 1:] = Sig[1:, 0] = r[idx]; Sig[1:, 1:] = G[np.ix_(sl, sl)]
    ev = np.linalg.eigvalsh(Sig)[0]
    if ev <= 1e-3:
        raise SystemExit(f"band {b}: field covariance not positive definite ({ev})")
    blocks.append((idx, np.linalg.cholesky(Sig), Sig, nu[b]))
def one(seed):
    rng = np.random.default_rng(seed)
    N = len(M.obs); d = np.zeros(N); Cobs = np.zeros((N, N)); Ctrue = np.zeros((N, N))
    for idx, L, Sig, n in blocks:
        X = rng.standard_normal((n, len(L))) @ L.T
        Sh = X.T @ X / n
        sc = s[idx]
        d[idx] = Sh[0, 1:] * sc
        Cobs[np.ix_(idx, idx)] = (Sh[0, 0]*Sh[1:, 1:] + np.outer(Sh[0, 1:], Sh[0, 1:])) / n * np.outer(sc, sc)
        Ctrue[np.ix_(idx, idx)] = (Sig[1:, 1:] + np.outer(Sig[0, 1:], Sig[0, 1:])) / n * np.outer(sc, sc)
    M.obs = d
    out = []
    for cov in (Cobs, Ctrue):
        p, _, _ = M.fit_gauss(A0, cov=cov, start=truth[:, :2])
        m = sum(M.model(p, A0))
        Lc = np.linalg.cholesky(cov); res = solve_triangular(Lc, d - m, lower=True)
        means, err = M.slice_means([d, m]); j = int(np.argmin(np.abs(M.nodes - M.z0)))
        out.append([p[0, 0], p[0, 1], p[0, 2], p[0, 3]*1e7, res @ res, means[j, 0]/means[j, 1]])
    return out
if __name__ == "__main__":
    with Pool(min(nsim, 20)) as pool:
        res = np.array(pool.map(one, range(100, 100+nsim)))
    names = ["centre", "width", "response amp", "white (1e-7)", "chi2", "data/model at matched slice"]
    print(f"{tag}: truth centre {truth[0,0]:.4f} width {truth[0,1]:.4f} response {truth[0,2]:.4f} white {truth[0,3]*1e7:.3f}e-7; bands {len(M.obs)}; {nsim} simulations, fsky {FSKY}")
    for k, lab in enumerate(("covariance from the simulated spectra", "covariance from the true spectra")):
        print(" ", lab)
        for i, nme in enumerate(names):
            print(f"    {nme:28s} {res[:, k, i].mean():9.4f} +- {res[:, k, i].std(ddof=1)/np.sqrt(nsim):.4f}  (scatter {res[:, k, i].std(ddof=1):.4f})")
    print("  real data, observed-spectra covariance: ", M.pars[0, 2], M.pars[0, 3]*1e7, M.fit["trials"][M.fit["retained"]-1]["chi2"])
