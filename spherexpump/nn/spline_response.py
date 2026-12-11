"""Fit signed spline nodes and a white cross-power per DESI slice.

Input is one directory of slice_bands products with a common region partition.
Measure alpha on the narrow, penalised anchor maps, or supply a fixed alpha for
a conditional fit. The jackknife moves every map on an area together.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from . import kernel as K
from . import magnification
from . import response as R
from .target_multi import bias_ext

TRACERS = ("BGS_BRIGHT", "LRG", "QSO")
LINEAR_KMAX = 0.15          # h/Mpc: bands of the spline fits and of the sigma_8 fits
# Bands of the Gaussian response fits, with the non-linear (halofit) matter power in the templates (user,
# 2026-12-10). The band powers stop at l = 800, so slices beyond z = 1.65 end at k = 0.24 to 0.18 h/Mpc.
GAUSS_KMAX = 0.25


def band_selection(edges, th, z, kmax):
    """Complete bands from l = 30 to kmax chi(z)."""
    lcut = kmax * np.interp(z, th.z, th.chi) * R.COSMO["H0"] / 100
    return (edges[:-1] >= 30) & (edges[1:] - 1 <= lcut)


def spline_basis(z, nodes):
    # Taper to zero one grid spacing past each end. No extension into the tails.
    x = np.r_[0., nodes, nodes[-1] + 0.1]
    y = np.pad(np.eye(len(nodes)), ((1, 1), (0, 0)))
    basis = CubicSpline(x, y, bc_type="natural", extrapolate=False)(z)
    return np.nan_to_num(basis)


def slice_windows(full, th, tr):
    ee, nn = full[f"{tr}_fine_edges"], full[f"{tr}_fine_n"]
    n = np.zeros_like(th.z)
    i = int(round(ee[0] / th.dz))
    n[i:i+len(nn)] = np.maximum(0., nn)
    for z in full[f"{tr}_z"]:
        p = n * K.gauss(th.z, z, full["sigw"])
        yield z, p / (p.sum() * th.dz)


def slice_kernels(full, th):
    """Per DESI slice on the redshift grid: tracer, centre, selection p (unit integral), bias x p, the
    magnification kernel with the literature coefficients, and p^2 / n of the tracer (shared shot noise)."""
    out = []
    for tr in TRACERS:
        ee, nn = full[f"{tr}_fine_edges"], full[f"{tr}_fine_n"]
        n = np.zeros_like(th.z)
        i = int(round(ee[0] / th.dz))
        n[i:i+len(nn)] = np.maximum(0., nn)
        n /= n.sum() * th.dz
        for z, p in slice_windows(full, th, tr):
            q = p * magnification.coefficient(tr, th.z)
            behind = np.cumsum(q[::-1])[::-1] - th.chi * np.cumsum((q / th.chi)[::-1])[::-1]
            g = th.pref * (1 + th.z) * th.chi / th.hc * behind * th.dz
            out.append(dict(tracer=tr, z=float(z), p=p, density=float(bias_ext(tr, np.array([z]))[0]) * p, mag=g,
                            shot=np.divide(p, np.sqrt(n), out=np.zeros_like(p), where=n > 0)))
    return out


def templates(full, th, basis=None, literature=False, kmax=LINEAR_KMAX):
    """Projection on basis columns, or on the redshift quadrature grid when basis is omitted.

    The fourth entry is the magnification term per unit coefficient for quasars and zero for the
    other tracers. With literature=True it is the term of every tracer, already multiplied by its
    coefficient from magnification.py, so that the model is density + magnification."""
    ell = np.arange(int(full["edges"][-1]))
    k = (ell[:, None] + 0.5) / th.chi
    zz = np.broadcast_to(th.z, k.shape)
    valid = (k < 19.) & (zz > 0.01)
    w = np.zeros_like(k)
    w[valid] = th.pk.P(zz[valid], k[valid], grid=False)
    w *= th.hc * th.dz / th.chi**2
    templates = []
    for tr in TRACERS:
        for z, p in slice_windows(full, th, tr):
            weight = float(bias_ext(tr, np.array([z]))[0]) * p
            density = w * weight if basis is None else w @ (weight[:, None] * basis)
            mag = np.zeros_like(density)
            if literature or tr == "QSO":
                # Sources at z' carry their own coefficient inside the integral over the slice.
                q = p * magnification.coefficient(tr, th.z) if literature else p
                behind = np.cumsum(q[::-1])[::-1] - th.chi * np.cumsum((q / th.chi)[::-1])[::-1]
                g = th.pref * (1 + th.z) * th.chi / th.hc * behind * th.dz
                mag = w * g if basis is None else w @ (g[:, None] * basis)
            sel = band_selection(full["edges"], th, z, kmax)
            if sel.sum() < 2:
                raise ValueError(f"{tr} z={z}: fewer than two linear bands")
            templates.append((tr, sel, density, mag))
    return templates


def solve(design, data, keep):
    a = design[:, keep]
    scale = np.linalg.norm(a, axis=0)
    if np.any(scale == 0):
        raise ValueError("unmeasured response parameter")
    p, _, rank, _ = np.linalg.lstsq(a / scale, data, rcond=1e-10)
    if rank != a.shape[1]:
        raise ValueError("response and white terms are degenerate")
    return p / scale, a @ (p / scale) - data


def run(a):
    path = Path(a.bands)
    with np.load(path / "bands_-1.npz") as full:
        nodes = np.concatenate([full[f"{tr}_z"] for tr in TRACERS])
        labels, nc, heldout = full["maps"], int(full["regions"]), bool(full["heldout"])
        th = R.Theory(nonlinear=False)
        basis = spline_basis(th.z, nodes)
        tpl = templates(full, th, basis)
    n = len(nodes)
    slices = np.concatenate([np.full(sel.sum(), j) for j, (_, sel, _, _) in enumerate(tpl)])
    D, M, N, y = [], [], [], []
    for j in range(-1, nc):
        with np.load(path / f"bands_{j}.npz") as f:
            if int(f["delete"]) != j or int(f["regions"]) != nc or not np.array_equal(f["maps"], labels):
                raise ValueError("inconsistent jackknife products")
            rows = []
            for tr in TRACERS:
                bpw, cl = f[f"{tr}_bpw"], f[f"{tr}_cl"]
                for c, (_, sel, den, mag) in zip(cl, [t for t in tpl if t[0] == tr], strict=True):
                    b = bpw[sel]
                    rows.append((b @ den, b @ mag, b.sum(1), c[:, sel].T))
            de, ma, wh, yy = [np.concatenate(t) for t in zip(*rows)]
            D.append(de)
            M.append(ma)
            N.append(wh[:, None] * np.eye(n)[slices])
            y.append(yy)
    y = np.asarray(y)
    errors = R.jk_err(y[1:])
    if not np.all(np.isfinite(errors) & (errors > 0)):
        raise ValueError("zero or invalid band-power scatter")
    estimates, alphas, misfit = [], [], []
    external = None
    if a.alpha_from:
        with np.load(a.alpha_from) as ref:
            if a.paired_alpha:
                external = np.r_[ref["alpha"], ref["alpha_jk"]]
                if external.size != nc + 1 or bool(ref["heldout"]) != bool(heldout):
                    raise ValueError("the anchor and response jackknives must share a footprint and partition")
            else:
                external = np.full(nc + 1, ref["alpha"])
    for idx, (d, m, white, yy) in enumerate(zip(D, M, N, y)):
        def fit(alpha, im, keep):
            H = np.column_stack((d + alpha * m, white))
            return solve(H / errors[:, im, None], yy[:, im] / errors[:, im], keep)
        if external is not None:
            alpha = external[idx]
        elif a.alpha is None:
            anchors = [(i, float(label[1:5]) / 1000) for i, label in enumerate(labels)
                       if "lam3ft" in label and int(label[1:5]) <= 900]
            if not anchors:
                raise ValueError("supply --alpha for an area without anchor maps")
            def chi2(alpha):
                value = 0.
                for i, z0 in anchors:
                    keep = np.r_[nodes < z0 + R.FAR - 1e-8, np.ones(n, bool)]
                    _, resid = fit(alpha, i, keep)
                    value += resid @ resid
                return value
            opt = minimize_scalar(chi2, bounds=(-8, 8), method="bounded")
            if not opt.success or abs(opt.x) > 7.99:
                raise ValueError("magnification coefficient unconstrained within search interval")
            alpha = opt.x
        else:
            alpha = a.alpha
        pars, rss = [], []
        for i in range(len(labels)):
            p, resid = fit(alpha, i, np.ones(2*n, bool))
            pars.append(p)
            rss.append(resid @ resid)
        estimates.append(pars)
        misfit.append(rss)
        alphas.append(alpha)
    p = np.array(estimates)
    cov = np.cov(p[1:, :, :n].reshape(nc, -1), rowvar=False) * (nc - 1)**2 / nc
    curves = p[0, :, :n] @ basis.T
    r = curves / (curves.sum(1, keepdims=True) * th.dz)
    np.savez_compressed(a.out, maps=labels, nodes=nodes, R=p[0, :, :n], N=p[0, :, n:],
                        R_jk=p[1:, :, :n], N_jk=p[1:, :, n:], cov_R=cov, alpha=alphas[0],
                        alpha_jk=alphas[1:], heldout=heldout, alpha_fixed=a.alpha is not None or (external is not None and not a.paired_alpha), z=th.z, r=r,
                        chi2=misfit[0], nband=np.bincount(slices))
    print("alpha", alphas[0], "jackknife error", R.jk_err(np.asarray(alphas[1:])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bands")
    p.add_argument("out")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--alpha", type=float)
    group.add_argument("--alpha-from", help="use the magnification coefficient measured on the anchors")
    p.add_argument("--paired-alpha", action="store_true", help="propagate the anchor jackknife on the identical area")
    run(p.parse_args())
