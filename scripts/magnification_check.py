"""python scripts/magnification_check.py

With the final covariance: chi2 without magnification, with quasars only, with all tracers (literature), and the
factor by which the data would rescale the literature coefficient of each tracer (shape of the kernel fixed)."""
import sys, os, json
os.environ["OPENBLAS_NUM_THREADS"] = "2"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import numpy as np
from multiprocessing import Pool
from scipy.linalg import solve_triangular
from gaussian_response_z0500 import Theory, sr, optimize
from shared_gaussian_z0500 import gaussians, joint_profile, NOISE_UNIT
RF = ROOT / "reports/nn_sigma8/data/response_fit"
def run(tag):
    th = Theory(nonlinear=True)
    bands = RF / ("bands_prod" if int(tag[1:]) <= 1000 else "bands_prodh_full")
    fit = json.loads((RF / "noprior" / f"{tag}.json").read_text()); pars = np.array(fit["trials"][fit["retained"]-1]["full"])
    cov = np.load(RF / "cov" / f"modelcov_{tag}.npz"); C = cov["cov"]; fs = cov["fit_slice"]
    with np.load(bands / "bands_-1.npz") as f:
        tpl = sr.templates(f, th, literature=True, kmax=sr.GAUSS_KMAX)
        pz = [p*th.dz for tr in sr.TRACERS for _, p in sr.slice_windows(f, th, tr)]
        im = list(f["maps"]).index(fit["map"])
        obs = np.concatenate([cl[im, sel] for tr in sr.TRACERS for cl, sel in zip(f[f"{tr}_cl"], [s for t, s, _, _ in tpl if t == tr], strict=True)])
        win = [f[f"{t[0]}_bpw"][t[1]] for t in tpl]
    den = np.vstack([w @ t[2] for w, t in zip(win, tpl)]); mag = np.vstack([w @ t[3] for w, t in zip(win, tpl)])
    white = np.vstack([w.sum(1)[:, None] * p for w, p in zip(win, pz)])
    tr = np.array([tpl[j][0] for j in fs])
    L = np.linalg.cholesky(C); y = solve_triangular(L, obs, lower=True)
    def fitk(scale):
        op = den + scale[:, None] * mag
        hr = solve_triangular(L, op, lower=True); hn = solve_triangular(L, white * NOISE_UNIT, lower=True)
        val, c, w, amps = optimize(th.z, (hr, hn), y, pars[:, 0].copy(), pars[:, 1].copy(), True, (cov["z"][0], cov["z"][-1]), profile_fn=joint_profile)
        return val, c, w
    out = {}
    for name, sc in (("all", np.ones(len(tr))), ("none", np.zeros(len(tr))), ("qso", (tr == "QSO") * 1.0)):
        out[name] = fitk(sc)
    # linear rescaling per tracer at the fitted shape
    sh = gaussians(th.z, pars[:, 0], pars[:, 1]); Rz = sh @ pars[:, 2]
    cols = [den @ sh, white @ sh * 1e-7]; names = []
    for t in sr.TRACERS:
        c = (mag @ Rz) * (tr == t)
        if np.abs(c).max() > 0:
            cols.append(c[:, None]); names.append(t)
    X = solve_triangular(L, np.column_stack(cols), lower=True)
    Fi = np.linalg.inv(X.T @ X); coef = Fi @ X.T @ y
    k = sh.shape[1]
    res = {t: (coef[2*k+i], np.sqrt(Fi[2*k+i, 2*k+i])) for i, t in enumerate(names)}
    return tag, out, res
if __name__ == "__main__":
    tags = [f"z{int(z*1000):04d}" for z in (0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.5,2.0,2.5)]
    with Pool(13) as pool:
        R = pool.map(run, tags)
    acc = {t: [] for t in sr.TRACERS}
    for tag, out, res in R:
        a, n, q = out["all"], out["none"], out["qso"]
        print(f"{tag}: chi2 all {a[0]:.1f}; none {n[0]-a[0]:+.1f}; quasars only {q[0]-a[0]:+.1f} | width (main) all {a[2][0]:.4f} none {n[2][0]:.4f} qso {q[2][0]:.4f}; centre all {a[1][0]:.4f} none {n[1][0]:.4f} qso {q[1][0]:.4f} | rescaling of the literature coefficient: "
              + "  ".join(f"{t} {v[0]:+.2f}+-{v[1]:.2f}" for t, v in res.items()))
        if int(tag[1:]) <= 1000:
            for t, v in res.items():
                if v[1] < 5: acc[t].append(v)
    for t, v in acc.items():
        v = np.array(v); w = 1/v[:, 1]**2
        print(f"narrow maps, {t}: weighted mean rescaling {np.sum(w*v[:,0])/w.sum():.2f} +- {1/np.sqrt(w.sum()):.2f} (maps share slices: error too small), from {len(v)} maps")
