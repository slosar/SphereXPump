"""Fit Gaussian components to the archived z0=0.5 DESI cross-spectra.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/gaussian_response_z0500.py /tmp/spx-bands-narrow
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/paper"))
import common as fig
from spherexpump.nn import spline_response as sr
from spherexpump.nn.response import Theory, jk_err

LABEL = "z0500_lam3ft_s0"
OUT = ROOT / "reports/nn_sigma8"


def read_band_samples(path, ref):
    th = Theory(nonlinear=False)
    with np.load(path / "bands_-1.npz") as f:
        im = list(f["maps"]).index(LABEL)
        templates = sr.templates(f, th)
        nc = int(f["regions"])
        nodes = np.concatenate([f[f"{tr}_z"] for tr in sr.TRACERS])
        np.testing.assert_allclose(nodes, ref["nodes"])
    chunks = []
    operators, whites = [], []
    for j in range(-1, nc):
        with np.load(path / f"bands_{j}.npz") as f:
            if f["maps"][im] != LABEL or int(f["delete"]) != j:
                raise ValueError("inconsistent band powers")
            data = []
            for tr in sr.TRACERS:
                for cl, (_, sel, den, mag) in zip(f[f"{tr}_cl"], [t for t in templates if t[0] == tr], strict=True):
                    data.append(cl[im, sel])
                    if j == -1:
                        win = f[f"{tr}_bpw"][sel]
                        operators.append(win @ (den + float(ref["alpha"]) * mag))
                        whites.append(win.sum(axis=1))
            chunks.append(np.concatenate(data))
    band_indices = [np.flatnonzero(sel) for _, sel, _, _ in templates]
    return th, nodes, operators, whites, np.asarray(chunks), band_indices


def read_bands(path, ref):
    th, nodes, operators, whites, samples, _ = read_band_samples(path, ref)
    return th, nodes, operators, whites, samples[0], jk_err(samples[1:])


def band_data(path, ref):
    th, nodes, operators, whites, data, err = read_bands(path, ref)
    edges = np.cumsum([0]+[len(w) for w in whites])
    # Eliminate a separate white level from each slice by weighted orthogonal projection.
    op = np.vstack(operators) / err[:, None]
    y = data / err
    for i, white in enumerate(whites):
        s = slice(edges[i], edges[i+1])
        v = white / err[s]
        u = v / np.linalg.norm(v)
        op[s] -= np.outer(u, u @ op[s])
        y[s] -= u * (u @ y[s])
    u, sing, vt = np.linalg.svd(op, full_matrices=False)
    keep = sing > 1e-12 * sing[0]
    h = sing[keep, None] * vt[keep]
    d = u[:, keep].T @ y
    offset = np.linalg.norm(y - u[:, keep] @ d)**2
    return th.z, nodes, h, d, offset, op, y


def profile(z, h, d, mu, widths):
    offset = z[:, None] - mu
    G = np.exp(-.5 * (offset / widths)**2)
    T = h @ G
    amps = np.linalg.lstsq(T, d, rcond=1e-11)[0]
    resid = T @ amps - d
    grad = (2 * (resid @ h)) @ (G * amps * offset / widths**2)
    grad_width = (2 * (resid @ h)) @ (G * amps * offset**2 / widths**3)
    return float(resid @ resid), amps, grad, grad_width


def optimize(z, h, d, mu, widths, floating, limits, profile_fn=profile):
    # Interpolate in log width between the centre-dependent floor and 4.
    def decode(x):
        m, t = np.split(x, 2) if floating else (mu, x)
        floor = .04 * (1 + m)
        fac = np.log(4 / floor)
        return m, floor * np.exp(t * fac), fac, t
    t = np.clip(np.log(widths / (.04 * (1+mu))) / np.log(4 / (.04 * (1+mu))), 0, 1)
    def objective(x):
        m, w, fac, t = decode(x)
        val, _, gm, gw = profile_fn(z, h, d, m, w)
        gt = gw * w * fac
        return val, np.r_[gm + gw * w * (1-t)/(1+m), gt] if floating else gt
    start = np.r_[mu, t] if floating else t
    bounds = ([limits] * len(mu) if floating else []) + [(0, 1)] * len(mu)
    sol = minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                   options=dict(ftol=1e-12, gtol=1e-7, maxiter=500))
    m, w, _, _ = decode(sol.x)
    val, amps, _, _ = profile_fn(z, h, d, m, w)
    return val, m, w, amps


def sequence(z, nodes, h, d, offset, floating):
    history = []
    mu = widths = np.array([])
    previous = None
    while True:
        trials = []
        for m in nodes:
            for w in [.04*(1+m), .12*(1+m), .4, 1., 2., 4.]:
                ms, ws = np.r_[mu,m], np.r_[widths,w]
                trials.append(optimize(z,h,d,ms,ws,floating,(nodes[0],nodes[-1])))
        val, mu, widths, amps = min(trials, key=lambda fit:fit[0])
        if not floating and len(mu)>1:
            # Reconsider the earlier discrete centres after adding a component.
            for _ in range(10):
                initial = val
                for idx in range(len(mu)):
                    alternatives = []
                    for loc in nodes:
                        m = mu.copy()
                        m[idx] = loc
                        alternatives.append(optimize(z,h,d,m,widths,False,(nodes[0],nodes[-1])))
                    val, mu, widths, amps = min([(val, mu, widths, amps), *alternatives], key=lambda fit:fit[0])
                if initial-val < 1e-6:
                    break
        delta = None if previous is None else previous-val
        keep = delta is None or delta >= 6
        history.append(dict(chi2=val+offset, improvement=delta, retained=keep,
                            centre=mu.tolist(), width=widths.tolist(), amplitude=amps.tolist()))
        print("free" if floating else "grid",len(mu),val+offset,delta,keep,flush=True)
        if not keep:
            return history
        previous = val


def curve(z, row):
    return np.exp(-.5*((z[:,None]-row["centre"])/row["width"])**2) @ row["amplitude"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bands", type=Path)
    args = parser.parse_args()
    ref = np.load(OUT / "data/spline/fit_prod.npz")
    z, nodes, h, d, offset, op, y = band_data(args.bands, ref)
    idx = list(ref["maps"]).index(LABEL)
    spline = sr.spline_basis(z, nodes) @ ref["R"][idx]
    np.testing.assert_allclose(np.linalg.norm(op @ spline - y)**2, ref["chi2"][idx], rtol=1e-8)
    out = dict(map=LABEL, alpha=float(ref["alpha"]), bands=len(y), slices=len(nodes), threshold=6)
    for floating, key in [(False, "grid"), (True, "continuous")]:
        out[key] = sequence(z, nodes, h, d, offset, floating)
        for row in out[key]:
            np.testing.assert_allclose(np.linalg.norm(op @ curve(z,row)-y)**2, row["chi2"], rtol=1e-9)
    (OUT / "data/gaussian_response_z0500.json").write_text(json.dumps(out, indent=2)+"\n")
    grid = out["grid"][-2]
    dz = np.diff(z).mean()
    def normalized(row):
        r = curve(z,row)
        return r / (r.sum()*dz)
    old = np.load(OUT / "data/sigma8_sky.npz")
    np.testing.assert_allclose(z, old["z"])
    plot, ax = fig.plt.subplots(figsize=(8.8,4.1), constrained_layout=True)
    ax.plot(z, ref["r"][idx], color="#ad7870", lw=1.2, label="Free spline")
    ax.plot(z, old["r_lam3ft_s0_0.5"], color="#293b51", lw=1.8, label="Old smooth fit")
    ax.plot(z, normalized(grid), color="#068078", lw=2.2, label="Selected Gaussian fit")
    ax.plot(z, normalized(out["grid"][-1]), color="#5366a0", lw=1.2, ls="--", label="Two-Gaussian trial")
    ax.axhline(0,color=".6",lw=.6)
    ax.set(xlabel="Redshift",ylabel="Unit-integral response",title=r"DESI redshift response of the $z_0=0.5$ penalised map", xlim=(0,3.6))
    ax.legend(fontsize=9)
    plot.savefig(OUT / "gaussian_response_z0500.png", dpi=180)


if __name__ == "__main__":
    main()
