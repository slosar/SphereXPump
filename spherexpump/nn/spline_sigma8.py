"""Refit sigma8 with fixed kernels across sky deletions and on fixed data across kernel draws."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import sigma8
from .spline_response import spline_basis


def run(a):
    kernels = np.load(a.response)
    th = sigma8.Theory()
    full = sigma8.Spectra(a.spectra, th, a.kmax)
    with full.S as archive:
        full.S = {k: archive[k] for k in archive.files if not k.startswith(("covj_", "cl_km_sims"))}
    run = a.run
    ir = full.runs.index(run)
    zs = full.z0
    idx = [list(kernels["maps"]).index(f"z{round(z*1000):04d}_{run}") for z in zs]
    basis = spline_basis(th.z, kernels["nodes"]).T
    nodes = kernels["R"][idx]
    def normalize(values):
        r = values @ basis
        return r / (r.sum(1, keepdims=True) * th.dz)
    central = normalize(nodes)
    configs = sigma8.DATASETS["act+planck_noact"]
    def fit(sp, irun, r):
        values = []
        for i, ri in enumerate(r):
            p1, p2, _ = sp.fit(irun, i, ri, configs)["p"]
            # The bias multiplying a unit-integral signed kernel may be negative.
            # Eliminating it gives sigma8^2 = sigma8_fid^2 * p1^2 / p2.
            values.append(th.sigma8 * abs(p1) / np.sqrt(p2) if p2 > 0 else np.nan)
        return np.array(values)
    best = fit(full, ir, central)
    # Draw all nodes of all windows together using the low-rank square root
    # of their measured delete-one covariance, including common magnification.
    samples = kernels["R_jk"][:, idx]
    m = len(samples)
    residual = (samples - samples.mean(0)) * np.sqrt((m-1.) / m)
    rng = np.random.default_rng(a.seed)
    draws = np.array([fit(full, ir, normalize(nodes + np.tensordot(rng.normal(size=m), residual, axes=1)))
                      for _ in range(a.draws)])
    if a.response_only:
        np.savez_compressed(a.out, z0=zs, run=run, sigma8=best, sigma8_draw=draws,
                            cov_response=np.cov(draws.T), seed=a.seed)
        return
    jk, seen = [], set()
    for path in sorted(Path(a.jackknife).glob("spectra_*_jk*of*.npz")):
        sample = sigma8.Spectra(path, th, a.kmax)
        with sample.S as f:
            meta = json.loads(str(f["meta"]))
            ids = [full.runs.index(r) for r in sample.runs]
            if sample.z0 != zs or not np.array_equal(sample.leff, full.leff):
                raise ValueError(f"incompatible spectra in {path}")
            ref = json.loads(str(full.S["meta"]))
            if any(meta[k] != ref[k] for k in ("name", "area", "nhits_max", "skip", "nsim", "dbias")):
                raise ValueError(f"jackknife and central estimator settings differ in {path}")
            nc, j = meta["jk_count"], meta["jk_delete"]
            if j in seen or (seen and nc != nreg):
                raise ValueError("inconsistent sky deletions")
            seen.add(j)
            nreg = nc
            # Keep full-area likelihood weights. Use the deleted-area data, white
            # plateau and its own mask-dependent bandpower windows for this fit.
            sample.S = {k: f[k] for k in ["cl_mm", "edges"] + [f"cl_km_{c}" for c in configs]}
            for k in ["cov_auto"] + [k for c in configs for k in (f"cov_km_{c}", f"cov_km_mm_{c}")]:
                sample.S[k] = full.S[k][ids]
        jk.append(fit(sample, sample.runs.index(run), central))
    if not seen or seen != set(range(nreg)):
        raise ValueError("missing sky deletions")
    jk = np.array(jk)
    # A nonphysical fit has undefined sigma8. Report how many and retain NaN
    # uncertainties for affected windows instead of conditioning on success.
    stat = np.cov(jk.T) * (nreg - 1)**2 / nreg
    response = np.cov(draws.T)
    total = stat + response
    out = dict(z0=zs, run=run, sigma8=best, stat=np.sqrt(np.diag(stat)),
               response=np.sqrt(np.diag(response)), total=np.sqrt(np.diag(total)),
               cov_stat=stat, cov_response=response, cov_total=total, sigma8_jk=jk,
               sigma8_draw=draws, invalid_jk=(~np.isfinite(jk)).sum(0),
               invalid_draws=(~np.isfinite(draws)).sum(0), draw_quantiles=np.quantile(draws, [.16, .5, .84], axis=0), seed=a.seed)
    sel = np.array(zs) >= .3
    if np.isfinite(total[np.ix_(sel, sel)]).all() and np.isfinite(best[sel]).all():
        w = np.linalg.solve(total[np.ix_(sel, sel)], np.ones(sel.sum()))
        w /= w.sum()
        out.update(combined=w @ best[sel], weights=w, combined_z=np.asarray(zs)[sel])
        for name, cov in [("stat", stat), ("response", response), ("total", total)]:
            out["combined_" + name] = np.sqrt(w @ cov[np.ix_(sel, sel)] @ w)
    np.savez_compressed(a.out, **out)
    print("z0, sigma8, statistical, response, total, failed sky deletions and response draws")
    print(np.column_stack([out[k] for k in ("z0", "sigma8", "stat", "response", "total", "invalid_jk", "invalid_draws")]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("spectra", "response", "jackknife", "out"):
        p.add_argument(name)
    p.add_argument("--response-only", action="store_true", help="evaluate the fixed-area term independently of pending sky deletions")
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--kmax", type=float, default=.15)
    p.add_argument("--run", default="lam3ft_s0")
    run(p.parse_args())
