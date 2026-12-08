"""Refit the z0=0.5 shared Gaussians with a local jackknife covariance.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/neighbor_covariance_z0500.py /tmp/spx-bands-narrow
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from gaussian_response_z0500 import OUT, jk_err, read_band_samples, sr
from shared_gaussian_z0500 import NOISE_UNIT, fit_model


def main(bands):
    with np.load(OUT / "data/spline/fit_prod.npz") as ref:
        th, nodes, ops, whites, samples, indices = read_band_samples(bands, ref)
        alpha = float(ref["alpha"])
    with np.load(bands / "bands_-1.npz") as full:
        windows = [p * th.dz for tr in sr.TRACERS for _, p in sr.slice_windows(full, th, tr)]
    noise_op = np.vstack([v[:, None] * win for v, win in zip(whites, windows, strict=True)])
    matrix = np.column_stack((np.vstack(ops), noise_op * NOISE_UNIT))
    errors = jk_err(samples[1:])
    deletes = samples[1:] - samples[1:].mean(axis=0)
    n = len(deletes)
    standardized = deletes / errors
    corr = ((n - 1) / n) * (standardized.T @ standardized)
    np.testing.assert_allclose(np.diag(corr), 1)
    ell = np.concatenate(indices)
    redshift = np.repeat(np.arange(len(nodes)), [len(x) for x in indices])
    de = np.abs(ell[:, None] - ell)
    dz = np.abs(redshift[:, None] - redshift)
    eye = np.eye(len(ell))
    axes = corr * ((de + dz) == 1)
    corners = corr * ((de == 1) & (dz == 1))
    output = {"regions": n, "bands": len(ell), "pair_counts": {}, "models": {}}
    for name, mask in (("ell", (de == 1) & (dz == 0)), ("z", (de == 0) & (dz == 1)),
                       ("mixed", (de == 1) & (dz == 1))):
        output["pair_counts"][name] = int(np.triu(mask, 1).sum())
    for name, wa, wc in (("axes", 1., 0.), ("axes_and_mixed", 1., 1.),
                         ("half_axes", .5, 0.), ("separable_taper", .5, .25)):
        r = eye + wa * axes + wc * corners
        eig = np.linalg.eigvalsh(r)
        item = dict(axis_weight=wa, mixed_weight=wc, minimum_eigenvalue=float(eig[0]),
                    maximum_eigenvalue=float(eig[-1]), negative_eigenvalues=int((eig < 0).sum()))
        output["models"][name] = item
        print(name, item, flush=True)
        if eig[0] <= 0:
            continue
        L = np.linalg.cholesky(r)
        y = solve_triangular(L, samples[0] / errors, lower=True)
        design = solve_triangular(L, matrix / errors[:, None], lower=True)
        fit = fit_model(th.z, nodes, design, y, alpha)
        item["fit"] = fit
    (OUT / "data/neighbor_covariance_z0500.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bands", type=Path)
    main(parser.parse_args().bands)
