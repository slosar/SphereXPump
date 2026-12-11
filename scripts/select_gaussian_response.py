"""Select the Gaussian components of the response of a map to the DESI slices.

Two rules (--rule):

  amplitude  add a Gaussian while its response amplitude is at least --threshold jackknife errors from zero, or
             while chi^2 of the fit without it exceeds its degrees of freedom by more than --bad-chi2 times
             sqrt(2 dof). The second condition is there because a component that is degenerate with an earlier one
             (a nearly cancelling pair) never passes the first, however much it improves the fit.
  gain       add a Gaussian while chi^2 drops by more than --gain for its four parameters (pure noise gains 7.9 on
             average, 13.5 at 95% and 17.5 at 99% in simulations of the fit). The new Gaussian keeps a response
             amplitude only if chi^2 is more than --response-gain better than with the best Gaussian that has white
             cross-power only; otherwise that white-only Gaussian is taken, if it gains more than --gain itself, and
             the search stops if it does not.

Magnification of the DESI slices uses the literature coefficients of spherexpump/nn/magnification.py for all tracers.
Bands: l >= 30 and k < 0.25 h/Mpc (spline_response.GAUSS_KMAX), templates with the non-linear matter power.
"""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment

from gaussian_response_z0500 import Theory, jk_err, optimize, sr
from shared_gaussian_z0500 import NOISE_UNIT, fit_next, gaussians, joint_profile
from response_fraction import MatchedBand


def prepare(bands, covariance, within_slice=False, stand_in=False, label=None):
    th = Theory(nonlinear=True)
    with np.load(covariance) as cov, np.load(bands / "bands_-1.npz") as full:
        label = label or str(cov["map"])
        nodes = cov["z"]
        im = list(full["maps"]).index(label)
        heldout = bool(full["heldout"])
        if bool(cov.get("heldout", False)) != heldout and not stand_in:
            raise ValueError("Covariance footprint differs from spectra")
        templates = sr.templates(full, th, literature=True, kmax=sr.GAUSS_KMAX)
        windows = [p*th.dz for tr in sr.TRACERS for _, p in sr.slice_windows(full, th, tr)]
        np.testing.assert_array_equal(nodes, np.concatenate([full[f"{tr}_z"] for tr in sr.TRACERS]))
        masks = [sel for _, sel, _, _ in templates]
        np.testing.assert_array_equal(cov["fit_band"], np.concatenate([np.flatnonzero(s) for s in masks]))
        np.testing.assert_array_equal(cov["fit_slice"], np.repeat(np.arange(len(nodes)), [s.sum() for s in masks]))
        target = float(label[1:5]) / 1000
        matched_slice, = np.flatnonzero(np.isclose(nodes, target))
        # The band of the response-fraction prior stays the last linear one (k < 0.15 h/Mpc) of the matched slice.
        ell_bin = int(np.flatnonzero(sr.band_selection(full["edges"], th, target, sr.LINEAR_KMAX))[-1])
        last, = np.flatnonzero((cov["fit_slice"] == matched_slice) & (cov["fit_band"] == ell_bin))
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


def arrange(z, ref, ref_kind, pars, kind):
    """Order the components of a fit like those of `ref` (order of addition; a new one stays last). Components
    with a response and components with white power only are matched among themselves."""
    out = pars.copy()
    for c in (True, False):
        i = np.flatnonzero(np.asarray(kind, bool) == c)
        if len(i):
            out[i] = match(z, ref[np.asarray(ref_kind, bool) == c], pars[i])
    return out


def run(args):
    z, nodes, samples, A, y, label, heldout, matched = prepare(args.bands, args.covariance, args.within_slice or args.stand_in, args.stand_in, args.map)
    ops, d, offset, endpoint = samples[0]
    base = endpoint.profile if args.response_prior else joint_profile
    prior, kind = np.empty((0, 4)), []                # kind: True for a component with a response, False for white power only
    trials = []

    def candidate(new_kind):
        """Best fit with one more Gaussian, with a response (True) or with white power only (False)."""
        kd = kind + [new_kind]
        anchor = prior[0, :2] if len(prior) else (float(label[1:5])/1000, .1)
        result = fit_next(z, nodes, ops, d, prior[:, 0], prior[:, 1], anchor=anchor, profile_fn=partial(base, has_response=kd), nrandom=args.starts)
        full = arrange(z, prior, kind, parameters(result), kd)
        shapes = gaussians(z, full[:, 0], full[:, 1])
        chi2 = np.linalg.norm(A @ np.r_[shapes @ full[:, 2], shapes @ (full[:, 3]/NOISE_UNIT)] - y)**2
        np.testing.assert_allclose(chi2, result[0]+offset, rtol=1e-7)
        return float(chi2), full, kd

    def polish(start, ref_kind, kd, best):
        """Optimise with the kinds kd from the shapes of another candidate; keep it if it beats `best`."""
        sol = optimize(z, ops, d, start[:, 0], start[:, 1], True, (nodes[0], nodes[-1]), profile_fn=partial(base, has_response=kd))
        if sol[0] + offset < best[0] - 1e-6:
            return float(sol[0] + offset), arrange(z, prior, kind, parameters(sol), kd), kd
        return best

    def jackknife(full, kd):
        jk, powers = [], [endpoint.powers(z, full)]
        for h, data, _, band in samples[1:]:
            local = partial(band.profile if args.response_prior else joint_profile, has_response=kd)
            sol = optimize(z, h, data, full[:, 0], full[:, 1], True, (nodes[0], nodes[-1]), profile_fn=local)
            if sol[0] > local(z, h, data, full[:, 0], full[:, 1])[0] + 1e-5:
                raise ValueError("Deletion refit failed to recover its starting solution")
            jk.append(arrange(z, full, kd, parameters(sol), kd))
            powers.append(band.powers(z, jk[-1]))
        powers = np.asarray(powers)
        fraction = powers[:, 0] / powers.sum(axis=1)
        if args.response_prior and (np.any(powers.sum(axis=1) <= 0) or not np.all(fraction >= .5-1e-6)):
            raise ValueError(f"Invalid matched-band fractions: {fraction}")
        jk = np.array(jk)
        errors = jk_err(jk)
        diff = (jk - jk.mean(axis=0)).reshape(len(jk), -1)
        if not np.all(np.isfinite(errors)):
            raise ValueError("Invalid jackknife error")
        snr = abs(full[-1, 2])/errors[-1, 2] if errors[-1, 2] > 0 else None
        return dict(added_response_snr=snr, matched_powers=powers.tolist(), matched_fraction=float(fraction[0]),
                    jk_error=errors.tolist(), jk_covariance=((len(jk)-1)/len(jk) * diff.T @ diff).tolist(), deletions=jk.tolist())

    while True:
        chi2, full, kd = candidate(True)
        extra = {}
        if args.rule == "amplitude":
            # The added response amplitude against its jackknife error.
            jk = jackknife(full, kd)
            keep = len(full) == 1 or jk["added_response_snr"] >= args.threshold
            if trials:
                # A fit that is bad in absolute terms is not a place to stop (user, 2026-12-10): two nearly
                # cancelling Gaussians can remove a large misfit while neither amplitude is measured on its own.
                last = trials[-1]
                extra = dict(previous_chi2_excess=(last["chi2"] - last["nominal_dof"]) / np.sqrt(2 * last["nominal_dof"]))
                extra["previous_fit_bad"] = bool(extra["previous_chi2_excess"] > args.bad_chi2)
                keep = keep or (extra["previous_fit_bad"] and len(full) <= args.max_gaussians)
        else:
            # The chi^2 gain of the new Gaussian (four parameters), then that of its response amplitude alone
            # against the best Gaussian with white power only. Without a clear response the white one is tried.
            gain = trials[-1]["chi2"] - chi2 if trials else None
            keep = gain is None or gain > args.gain
            if gain is not None:
                extra = dict(gain=gain)
            if keep and gain is not None:
                chi2w, fullw, kdw = candidate(False)
                # The two searches are separate: let each try the shapes of the other, so that the nested model is never the better one.
                chi2, full, kd = polish(fullw, kdw, kd, (chi2, full, kd))
                chi2w, fullw, kdw = polish(full, kd, kdw, (chi2w, fullw, kdw))
                gain = trials[-1]["chi2"] - chi2
                extra["gain"] = gain
                extra.update(response_gain=chi2w - chi2, white_only_gain=trials[-1]["chi2"] - chi2w)
                if extra["response_gain"] <= args.response_gain:
                    if extra["white_only_gain"] > args.gain:
                        chi2, full, kd = chi2w, fullw, kdw
                    else:
                        keep = False
            jk = jackknife(full, kd)
        trials.append(dict(k=len(full), retained=bool(keep), chi2=chi2, nominal_dof=len(y)-3*len(full)-sum(kd), has_response=kd, **extra,
                           full=full.tolist(), **jk))
        print(label, len(full), kd, chi2, extra or jk["added_response_snr"], bool(keep), flush=True)
        if not keep:
            break
        prior, kind = full, kd
    out = dict(map=label, heldout_sky=heldout, covariance=args.covariance.name, within_slice=args.within_slice or args.stand_in,
               stand_in_covariance=args.stand_in,
               magnification="literature, all tracers (spherexpump/nn/magnification.py)",
               selection_rule=args.rule, selection_threshold=(args.threshold if args.rule == "amplitude" else None),
               bad_chi2_threshold=(args.bad_chi2 if args.rule == "amplitude" else None),
               gain_threshold=(args.gain if args.rule == "gain" else None),
               response_gain_threshold=(args.response_gain if args.rule == "gain" else None),
               matched_band=matched, response_fraction_floor=(0.5 if args.response_prior else None),
               bands=len(y), regions=len(samples)-1, retained=len(prior), has_response=kind, parameters=["centre","width","response","noise"],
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
    p.add_argument("--rule", choices=("amplitude", "gain"), default="amplitude")
    p.add_argument("--bad-chi2", type=float, default=3., help="rule amplitude: a fit whose chi^2 exceeds its degrees of freedom by more "
                   "than this many sqrt(2 dof) is bad, and the next Gaussian is added whatever its amplitude")
    p.add_argument("--max-gaussians", type=int, default=8, help="rule amplitude: no Gaussian is added for a bad fit beyond this number")
    p.add_argument("--gain", type=float, default=15., help="rule gain: least chi^2 gain of an added Gaussian")
    p.add_argument("--response-gain", type=float, default=6.25, help="rule gain: least chi^2 gain of the response amplitude of an "
                   "added Gaussian over white power only")
    p.add_argument("--starts", type=int, default=1000, help="random starts of the search for each added Gaussian (was 120 until "
                   "2026-12-10, which missed the best third Gaussian of the z0 = 0.9 map one time in five)")
    p.add_argument("--stand-in", action="store_true", help="first fit of a new set of band powers: the covariance belongs to "
                   "another map with the same slices and bands; only its within-slice blocks are used as weights")
    p.add_argument("--map", help="map label in the band powers, if it differs from that of the covariance (with --stand-in)")
    p.add_argument("--within-slice", action="store_true", help="drop the covariance between different DESI slices")
    run(p.parse_args())
