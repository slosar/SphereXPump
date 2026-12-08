"""Refit the one- and two-Gaussian full-footprint solutions after each sky deletion.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/jackknife_shared_gaussian_z0500.py /tmp/spx-bands-narrow
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from gaussian_response_z0500 import LABEL, OUT, Theory, jk_err, optimize, sr
from shared_gaussian_z0500 import NOISE_UNIT, gaussians, joint_profile


def main(bands):
    source = OUT / "data/shared_gaussian_namaster_z0500.json"
    baseline = json.loads(source.read_text())
    fits = baseline["trials"][:2]
    models = {}
    th = Theory(nonlinear=False)
    with np.load(OUT / "data" / baseline["covariance"]) as cov:
        chol = np.linalg.cholesky(cov["cov"])
        fit_slice, fit_band = cov["fit_slice"], cov["fit_band"]
        reference = cov["observed"]
        nodes = cov["z"]
    with np.load(bands / "bands_-1.npz") as full:
        templates = sr.templates(full, th)
        windows = [p * th.dz for tr in sr.TRACERS for _, p in sr.slice_windows(full, th, tr)]
        regions = int(full["regions"])
        np.testing.assert_allclose(nodes, np.concatenate([full[f"{tr}_z"] for tr in sr.TRACERS]))
    terms = [den + baseline["alpha"] * mag for _, _, den, mag in templates]
    masks = [sel for _, sel, _, _ in templates]
    np.testing.assert_array_equal(fit_band, np.concatenate([np.flatnonzero(s) for s in masks]))
    np.testing.assert_array_equal(fit_slice, np.repeat(np.arange(len(nodes)), [s.sum() for s in masks]))
    fields = ["centre", "width", "response_amplitude", "noise_amplitude"]
    for row in fits:
        models[row["components"]] = dict(full=np.column_stack([row[k] for k in fields]).tolist(),
                                         deletions=[])
    for deletion in range(-1, regions):
        with np.load(bands / f"bands_{deletion}.npz") as f:
            assert int(f["delete"]) == deletion and int(f["regions"]) == regions
            im = list(f["maps"]).index(LABEL)
            spectra = [cl[im] for tr in sr.TRACERS for cl in f[f"{tr}_cl"]]
            obs = np.concatenate([cl[s] for cl, s in zip(spectra, masks, strict=True)])
            win = [f[f"{tr}_bpw"][s] for tr, s, _, _ in templates]
        if deletion == -1:
            np.testing.assert_allclose(obs, reference, rtol=2e-6, atol=1e-15)
        response = np.vstack([v @ t for v, t in zip(win, terms, strict=True)])
        noise = np.vstack([v.sum(axis=1)[:, None] * p for v, p in zip(win, windows, strict=True)])
        design = solve_triangular(chol, np.column_stack((response, NOISE_UNIT * noise)), lower=True)
        y = solve_triangular(chol, obs, lower=True)
        u, s, vt = np.linalg.svd(design, full_matrices=False)
        use = s > s[0] * 1e-13
        ops = np.hsplit(s[use, None] * vt[use], 2)
        d = u[:, use].T @ y
        offset = np.linalg.norm(y - u[:, use] @ d)**2
        for row in fits:
            # Always start at this model's full-footprint optimum; the linear
            # amplitudes are solved exactly at every trial centre and width.
            c0, w0 = np.asarray(row["centre"]), np.asarray(row["width"])
            limits = (nodes[0], nodes[-1])
            val, c, w, amps = optimize(th.z, ops, d, c0, w0, True, limits, profile_fn=joint_profile)
            initial_value = joint_profile(th.z, ops, d, c0, w0)[0]
            assert val <= initial_value + 1e-7
            a, b = np.split(amps, 2)
            g = gaussians(th.z, c, w)
            total = np.linalg.norm(design @ np.r_[g @ a, g @ b] - y)**2
            np.testing.assert_allclose(total, val + offset, rtol=1e-9)
            # Label the main component by its normalized shape overlap with
            # the full-footprint main peak, even if the second centre moves below it.
            main = gaussians(th.z, c0[:1], w0[:1])[:, 0]
            overlap = (main @ g) / (np.linalg.norm(main) * np.linalg.norm(g, axis=0))
            order = np.argsort(-overlap)
            pars = np.column_stack((c, w, a, b * NOISE_UNIT))[order]
            model = models[len(c)]
            if deletion == -1:
                np.testing.assert_allclose(total, row["chi2"], rtol=1e-8)
                np.testing.assert_allclose(pars, model["full"], rtol=1e-4, atol=1e-13)
            else:
                model["deletions"].append(dict(region=deletion, values=pars.tolist(), chi2=total,
                                                main_index=int(order[0]), overlap=overlap[order].tolist()))
        print("completed", deletion, flush=True)

    for model in models.values():
        values = np.array([r["values"] for r in model["deletions"]])
        diff = (values - values.mean(axis=0)).reshape(regions, -1)
        covariance = (regions - 1) / regions * diff.T @ diff
        errors = jk_err(values)
        np.testing.assert_allclose(np.sqrt(np.diag(covariance)).reshape(errors.shape), errors)
        model.update(jk_error=errors.tolist(), jk_covariance=covariance.tolist())
        print("full", model["full"], "JK errors", model["jk_error"])
    output = dict(map=LABEL, regions=regions, covariance=baseline["covariance"],
                  full_fit=source.name, fixed_alpha=baseline["alpha"], fields=fields,
                  parameter_order="component-major, main peak first", models=models)
    (OUT / "data/jackknife_shared_gaussian_namaster_z0500.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bands", type=Path)
    main(parser.parse_args().bands)
