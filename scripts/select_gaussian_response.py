"""Select Gaussian components by jackknife detection of each added response amplitude.

Magnification of the DESI slices uses the literature coefficients of spherexpump/nn/magnification.py for all tracers.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment

from gaussian_response_z0500 import Theory, jk_err, optimize, sr
from shared_gaussian_z0500 import NOISE_UNIT, fit_next, gaussians, joint_profile
from response_fraction import MatchedBand


def prepare(bands, covariance, within_slice=False, stand_in=False, label=None):
    th = Theory(nonlinear=False)
    with np.load(covariance) as cov, np.load(bands / "bands_-1.npz") as full:
        label = label or str(cov["map"])
        nodes = cov["z"]
        im = list(full["maps"]).index(label)
        heldout = bool(full["heldout"])
        if bool(cov.get("heldout", False)) != heldout and not stand_in:
            raise ValueError("Covariance footprint differs from spectra")
        templates = sr.templates(full, th, literature=True)
        windows = [p*th.dz for tr in sr.TRACERS for _, p in sr.slice_windows(full, th, tr)]
        np.testing.assert_array_equal(nodes, np.concatenate([full[f"{tr}_z"] for tr in sr.TRACERS]))
        masks = [sel for _, sel, _, _ in templates]
        np.testing.assert_array_equal(cov["fit_band"], np.concatenate([np.flatnonzero(s) for s in masks]))
        np.testing.assert_array_equal(cov["fit_slice"], np.repeat(np.arange(len(nodes)), [s.sum() for s in masks]))
        target = float(label[1:5]) / 1000
        matched_slice, = np.flatnonzero(np.isclose(nodes, target))
        last = np.flatnonzero(cov["fit_slice"] == matched_slice)[-1]
        ell_bin = int(cov["fit_band"][last])
        matched = dict(tracer=templates[matched_slice][0], z=target, ell_min=int(full["edges"][ell_bin]),
                       ell_max=int(full["edges"][ell_bin+1])-1)
        reference = cov["observed"]
        matrix = cov["cov"]
        if within_slice:
            # Keep the blocks of each DESI slice and drop those between slices.
            matrix = matrix * (cov["fit_slice"][:, None] == cov["fit_slice"][None])
        L = np.linalg.cholesky(matrix)
        n = int(full["regions"])
    terms = [den + mag for _, _, den, mag in templates]
    samples = []
    for j in range(-1, n):
        with np.load(bands / f"bands_{j}.npz") as f:
            if int(f["delete"]) != j or int(f["regions"]) != n or bool(f["heldout"]) != heldout or f["maps"][im] != label:
                raise ValueError("Inconsistent band power product")
            obs = np.concatenate([cl[im, sel] for tr in sr.TRACERS for cl, sel in
                                  zip(f[f"{tr}_cl"], [s for t, s, _, _ in templates if t == tr], strict=True)])
            win = [f[f"{tr}_bpw"][s] for tr, s, _, _ in templates]
        if j == -1 and not stand_in:
            np.testing.assert_allclose(obs, reference, rtol=2e-6, atol=1e-15)
        response = np.vstack([v @ t for v, t in zip(win, terms, strict=True)])
        noise = np.vstack([v.sum(axis=1)[:, None] * p for v, p in zip(win, windows, strict=True)])
        A = solve_triangular(L, np.column_stack((response, NOISE_UNIT*noise)), lower=True)
        y = solve_triangular(L, obs, lower=True)
        u, s, vt = np.linalg.svd(A, full_matrices=False)
        use = s > s[0]*1e-13
        ops = np.hsplit(s[use, None] * vt[use], 2)
        d = u[:, use].T @ y
        samples.append((ops, d, np.linalg.norm(y-u[:,use] @ d)**2, MatchedBand(response[last], noise[last])))
        if j == -1:
            full_design, full_data = A, y
    return th.z, nodes, samples, full_design, full_data, label, heldout, matched


def match(z, ref, pars):
    """Match the main peak first, then the remaining old shapes; put the new one last."""
    if len(ref) == 0:
        return pars
    a = gaussians(z, ref[:, 0], ref[:, 1])
    b = gaussians(z, pars[:, 0], pars[:, 1])
    overlap = (a / np.linalg.norm(a, axis=0)).T @ (b / np.linalg.norm(b, axis=0))
    main = int(np.argmax(overlap[0]))
    rest = np.delete(np.arange(len(pars)), main)
    _, matched = linear_sum_assignment(-overlap[1:, rest])
    indices = np.r_[main, rest[matched], np.delete(rest, matched)]
    return pars[indices]


def parameters(result):
    _, centres, widths, amps = result
    response, noise = np.split(amps, 2)
    return np.column_stack((centres, widths, response, NOISE_UNIT * noise))


def run(args):
    z, nodes, samples, A, y, label, heldout, matched = prepare(args.bands, args.covariance, args.within_slice or args.stand_in, args.stand_in, args.map)
    ops, d, offset, endpoint = samples[0]
    profile = endpoint.profile if args.response_prior else joint_profile
    prior = np.empty((0, 4))
    trials = []
    while True:
        anchor = prior[0, :2] if len(prior) else (float(label[1:5])/1000, .1)
        result = fit_next(z, nodes, ops, d, prior[:, 0], prior[:, 1], anchor=anchor, profile_fn=profile)
        full = match(z, prior, parameters(result))
        shapes = gaussians(z, full[:, 0], full[:, 1])
        chi2 = np.linalg.norm(A @ np.r_[shapes @ full[:, 2], shapes @ (full[:, 3]/NOISE_UNIT)] - y)**2
        np.testing.assert_allclose(chi2, result[0]+offset, rtol=1e-7)
        jk = []
        powers = [endpoint.powers(z, full)]
        for h, data, _, band in samples[1:]:
            local_profile = band.profile if args.response_prior else joint_profile
            sol = optimize(z, h, data, full[:, 0], full[:, 1], True, (nodes[0], nodes[-1]), profile_fn=local_profile)
            initial = local_profile(z, h, data, full[:, 0], full[:, 1])[0]
            if sol[0] > initial + 1e-5:
                raise ValueError("Deletion refit failed to recover its starting solution")
            jk.append(match(z, full, parameters(sol)))
            powers.append(band.powers(z, jk[-1]))
        powers = np.asarray(powers)
        fraction = powers[:, 0] / powers.sum(axis=1)
        if args.response_prior and (np.any(powers.sum(axis=1) <= 0) or not np.all(fraction >= .5-1e-6)):
            raise ValueError(f"Invalid matched-band fractions: {fraction}")
        jk = np.array(jk)
        errors = jk_err(jk)
        diff = (jk - jk.mean(axis=0)).reshape(len(jk), -1)
        covariance = (len(jk)-1)/len(jk) * diff.T @ diff
        if not np.all(np.isfinite(errors)) or errors[-1, 2] <= 0:
            raise ValueError("Invalid response-amplitude jackknife error")
        snr = abs(full[-1, 2])/errors[-1, 2]
        keep = len(full) == 1 or snr >= args.threshold
        trials.append(dict(k=len(full), retained=bool(keep), chi2=float(chi2), nominal_dof=len(y)-4*len(full),
                           added_response_snr=float(snr), matched_powers=powers.tolist(),
                           matched_fraction=float(fraction[0]), full=full.tolist(), jk_error=errors.tolist(),
                           jk_covariance=covariance.tolist(), deletions=jk.tolist()))
        print(label, len(full), chi2, snr, bool(keep), flush=True)
        if not keep:
            break
        prior = full
    out = dict(map=label, heldout_sky=heldout, covariance=args.covariance.name, within_slice=args.within_slice or args.stand_in,
               stand_in_covariance=args.stand_in,
               magnification="literature, all tracers (spherexpump/nn/magnification.py)",
               selection_threshold=args.threshold, matched_band=matched, response_fraction_floor=(0.5 if args.response_prior else None),
               bands=len(y), regions=len(jk), retained=len(prior), parameters=["centre","width","response","noise"],
               trials=trials)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    tmp.replace(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bands", "covariance", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--response-prior", action=argparse.BooleanOptionalAction, default=True, help="require >=50% response in the last fitted band of the matched DESI slice")
    p.add_argument("--threshold", type=float, default=1.8, help="keep an added component when its response amplitude "
                   "reaches this many jackknife standard errors")
    p.add_argument("--stand-in", action="store_true", help="first fit of a new set of band powers: the covariance belongs to "
                   "another map with the same slices and bands; only its within-slice blocks are used as weights")
    p.add_argument("--map", help="map label in the band powers, if it differs from that of the covariance (with --stand-in)")
    p.add_argument("--within-slice", action="store_true", help="drop the covariance between different DESI slices")
    run(p.parse_args())
