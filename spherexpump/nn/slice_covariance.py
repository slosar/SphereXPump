"""Full-footprint Gaussian covariance of one map crossed with all DESI slices.

The spectra that enter the Gaussian formula are smooth models, not the measured spectra: a covariance made
from the measured spectra contains the data vector itself and biases the fit low (reports/nn_sigma8).

    map x slice    the response model of a first fit (--model, a file of scripts/select_gaussian_response.py),
                   with the non-linear matter power as in the fit
    slice x slice  A_a A_b x clustering of the two selections (Limber, non-linear matter power, literature
                   magnification) + white part. A_a and the white level s_a are fitted to the measured
                   auto-spectrum of slice a; slices of one tracer share sqrt(s_a s_b) x the overlap of their
                   weights. Both parts are Gram matrices, so the model is positive semi-definite.
    map x map      non-negative combination of the clustering of the fitted response (also tilted by l^0.5
                   and l), a constant and three falling power laws in l, fitted to the measured spectrum (the
                   map holds large-scale power that is not clustering and still is variance of the
                   cross-spectra).

The fits use mode-count weights evaluated on the model. --observed restores the measured spectra.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import slice_bands, spline_response as sr
from .response import Theory


def limber_weights(th, lmax):
    ell = np.arange(lmax + 1)
    k = (ell[:, None] + 0.5) / th.chi
    zz = np.broadcast_to(th.z, k.shape)
    valid = (k < 19.) & (zz > 0.01)
    w = np.zeros_like(k)
    w[valid] = th.pk.P(zz[valid], k[valid], grid=False)
    return w * th.hc * th.dz / th.chi**2


def nnls_modes(basis, data, ell, lmin, iterations=3):
    """Non-negative least squares with errors proportional to model / sqrt(2l + 1), iterated."""
    from scipy.optimize import nnls
    use = ell >= lmin
    model = np.full(len(ell), np.abs(data[use]).mean())
    for _ in range(iterations):
        weight = np.sqrt(2 * ell[use] + 1.) / np.maximum(model[use], 1e-300)
        coef, _ = nnls(basis[use] * weight[:, None], data[use] * weight)
        model = basis @ coef
        if not np.all(model[use] > 0):
            raise ValueError("model spectrum is not positive")
    chi2 = float(((data[use] - model[use])**2 * (2 * ell[use] + 1) / model[use]**2).sum())
    return coef, model, chi2 / use.sum()


def model_spectra(ref, first_fit, observed_auto, observed_mm, beam, lmax, th_lin):
    """Smooth spectra for the covariance. observed_auto[j], observed_mm[(ta, tb)]: measured spectra per multipole.
    th_lin only supplies the redshift grid and the background; all clustering uses the non-linear power."""
    th_nl = Theory(nonlinear=True)
    ell = np.arange(lmax + 1)
    wn = limber_weights(th_nl, lmax)
    wl = wn
    kern = sr.slice_kernels(ref, th_lin)
    b2 = beam**2
    # map x slice: the model of the response fit
    pars = np.array(first_fit["trials"][first_fit["retained"]-1]["full"])
    shapes = np.exp(-0.5 * ((th_lin.z[:, None] - pars[:, 0]) / pars[:, 1])**2)
    response, white = shapes @ pars[:, 2], shapes @ pars[:, 3]
    cross = [b2 * (wl @ ((k["density"] + k["mag"]) * response)) + (k["p"] * th_lin.dz) @ white for k in kern]
    # slice x slice
    amp, shot, quality = [], [], []
    for j, k in enumerate(kern):
        basis = np.column_stack((b2 * (wn @ k["density"]**2), np.ones(lmax + 1)))
        coef, _, q = nnls_modes(basis, observed_auto[j], ell, 30)
        amp.append(np.sqrt(coef[0]))
        shot.append(coef[1])
        quality.append(q)
    amp, shot = np.array(amp), np.array(shot)
    F = np.array([a * k["density"] + k["mag"] for a, k in zip(amp, kern)])
    Sh = np.array([k["shot"] for k in kern])
    gram = (Sh @ Sh.T) * th_lin.dz
    norm = np.sqrt(np.diag(gram))
    same = np.array([[a["tracer"] == b["tracer"] for b in kern] for a in kern])
    white_matrix = np.sqrt(np.outer(shot, shot)) * gram / np.outer(norm, norm) * same
    def slice_slice(a, b):
        return b2 * (wn @ (F[a] * F[b])) + white_matrix[a, b]
    # map x map
    mm, mm_coef, mm_quality = {}, {}, {}
    x = np.maximum(ell, 10) / 100.
    clustering = b2 * (wn @ response**2)
    basis = np.column_stack((clustering, clustering * np.sqrt(x), clustering * x, np.ones(lmax + 1), b2 / x, b2 / x**2, b2 / x**3))
    for key, obs in observed_mm.items():
        coef, model, q = nnls_modes(basis, obs, ell, 10)
        mm[key], mm_coef[key], mm_quality[key] = model, coef, q
    info = dict(slice_amplitude=amp, slice_white=shot, slice_fit_chi2_per_multipole=np.array(quality),
                white_matrix=white_matrix)
    return cross, slice_slice, mm, mm_coef, mm_quality, info


def run(args):
    import pymaster as nmt

    groups = {}
    def collect(tr, maps, workspace, slices):
        map_field, = maps
        groups[tr] = (map_field, workspace, slices)

    measured = slice_bands.measure(args, collect_fields=collect)
    fields = {}
    slice_keys = []
    with np.load(args.reference) as ref:
        if bool(ref["heldout"]) != args.heldout or int(ref["delete"]) != -1:
            raise ValueError("Reference must cover the complete selected footprint")
        im = list(ref["maps"]).index(args.maps)
        np.testing.assert_array_equal(measured["edges"], ref["edges"])
        for tr, (map_field, _, slices) in groups.items():
            np.testing.assert_array_equal(measured[f"{tr}_z"], ref[f"{tr}_z"])
            np.testing.assert_allclose(measured[f"{tr}_cl"][:, 0], ref[f"{tr}_cl"][:, im],
                                       rtol=2e-6, atol=1e-15)
            np.testing.assert_allclose(measured[f"{tr}_bpw"], ref[f"{tr}_bpw"], rtol=1e-9, atol=1e-13)
            fields[tr, -1] = map_field
            for j, field in enumerate(slices):
                fields[tr, j] = field
                slice_keys.append((tr, j))
        th = Theory(nonlinear=True)
        selections = [sel for _, sel, _, _ in sr.templates(ref, th, np.ones((len(th.z), 1)), kmax=sr.GAUSS_KMAX)]
        reference = {k: ref[k] for k in ref.files}
    print("Reproduced archived full-footprint spectra and band windows", flush=True)

    @lru_cache(maxsize=None)
    def observed(a, b):
        # NaMaster divides the pseudo-spectrum by the mean mask product (improved narrow-kernel approximation).
        return nmt.get_iNKA_cell(fields[a], fields[b])

    edges = measured["edges"]
    nb = len(edges) - 1
    nz = len(slice_keys)
    lmax = int(edges[-1] - 1)
    tracers = list(groups)
    extra = {}
    if args.observed:
        spectrum = observed
        method = "Gaussian, observed total pseudo-Cl iNKA"
    else:
        import healpy as hp
        first = json.loads(Path(args.model).read_text())
        if first["map"] != args.maps or bool(first["heldout_sky"]) != args.heldout:
            raise ValueError("The first fit belongs to another map or footprint")
        shape = observed(slice_keys[0], slice_keys[0]).shape
        auto = [observed(k, k)[0] for k in slice_keys]
        pairs = [(ta, tb) for i, ta in enumerate(tracers) for tb in tracers[i:]]
        obs_mm = {(ta, tb): observed((ta, -1), (tb, -1))[0] for ta, tb in pairs}
        cross, slice_slice, mm, mm_coef, mm_quality, info = model_spectra(
            reference, first, auto, obs_mm, hp.pixwin(512)[:lmax + 1], lmax, th)
        index = {k: i for i, k in enumerate(slice_keys)}
        def spectrum(a, b):
            if a[1] == -1 and b[1] == -1:
                model = mm[(a[0], b[0])] if (a[0], b[0]) in mm else mm[(b[0], a[0])]
            elif a[1] == -1:
                model = cross[index[b]]
            elif b[1] == -1:
                model = cross[index[a]]
            else:
                model = slice_slice(index[a], index[b])
            return np.broadcast_to(model, shape).copy()
        method = "Gaussian, fitted model spectra"
        # Diagnostics: measured over model in four multipole ranges.
        ranges = [(30, 80), (80, 200), (200, 400), (400, lmax + 1)]
        wt = 2 * np.arange(lmax + 1) + 1.
        def ratio(obs, model):
            return [float((wt[lo:hi] * obs[lo:hi]).sum() / (wt[lo:hi] * model[lo:hi]).sum()) for lo, hi in ranges]
        extra = dict(
            diag_ranges=np.array(ranges),
            diag_auto=np.array([ratio(auto[i], slice_slice(i, i)) for i in range(nz)]),
            diag_mm=np.array([ratio(obs_mm[k], mm[k]) for k in pairs]),
            diag_mm_pairs=np.array(["x".join(k) for k in pairs]),
            diag_mm_coef=np.array([mm_coef[k] for k in pairs]),
            diag_mm_chi2=np.array([mm_quality[k] for k in pairs]),
            # neighbours: measured and model correlation coefficient of the slices, same ranges
            diag_neighbour_observed=np.array([[float((wt[lo:hi] * observed(slice_keys[i], slice_keys[i+1])[0][lo:hi]).sum()
                / np.sqrt((wt[lo:hi] * auto[i][lo:hi]).sum() * (wt[lo:hi] * auto[i+1][lo:hi]).sum())) for lo, hi in ranges] for i in range(nz-1)]),
            diag_neighbour_model=np.array([[float((wt[lo:hi] * slice_slice(i, i+1)[lo:hi]).sum()
                / np.sqrt((wt[lo:hi] * slice_slice(i, i)[lo:hi]).sum() * (wt[lo:hi] * slice_slice(i+1, i+1)[lo:hi]).sum())) for lo, hi in ranges] for i in range(nz-1)]),
            observed_auto=np.array(auto), model_auto=np.array([slice_slice(i, i) for i in range(nz)]),
            observed_mm=np.array([obs_mm[k] for k in pairs]), model_mm=np.array([mm[k] for k in pairs]),
            observed_cross=np.array([observed((k[0], -1), k)[0] for k in slice_keys]), model_cross=np.array(cross),
            first_fit=Path(args.model).name, **info)
        print("Fitted model spectra", flush=True)

    @lru_cache(maxsize=None)
    def workspace(ta, tb):
        ma, mb = groups[ta][0], groups[tb][0]
        return nmt.NmtCovarianceWorkspace.from_fields(ma, ma, mb, mb)

    full_cov = np.empty((nz, nb, nz, nb))
    for i, a in enumerate(slice_keys):
        ta = a[0]
        ma = (ta, -1)
        for j in range(i, nz):
            b = slice_keys[j]
            tb = b[0]
            mb = (tb, -1)
            block = nmt.gaussian_covariance(workspace(ta, tb), 0, 0, 0, 0,
                                            spectrum(ma, mb), spectrum(ma, b),
                                            spectrum(a, mb), spectrum(a, b),
                                            groups[ta][1], wb=groups[tb][1])
            if i == j:
                np.testing.assert_allclose(block, block.T, rtol=1e-7, atol=1e-27)
                block = (block + block.T) * 0.5
            full_cov[i, :, j, :] = block
            full_cov[j, :, i, :] = block.T
        print(f"Finished slice {i+1}/{nz}", flush=True)

    tracer_names = np.array([tr for tr, _ in slice_keys])
    nodes = np.array([measured[f"{tr}_z"][j] for tr, j in slice_keys])
    selected = np.flatnonzero(np.concatenate(selections))
    cov = full_cov.reshape(nz*nb, nz*nb)[np.ix_(selected, selected)]
    error = np.sqrt(np.diag(cov))
    if not (np.isfinite(full_cov).all() and np.isfinite(error).all() and (error > 0).all()):
        raise ValueError("Invalid covariance entries or diagonal errors")
    eig = np.linalg.eigvalsh(cov / np.outer(error, error))
    print("Smallest and largest eigenvalue of the correlation matrix", eig[0], eig[-1], flush=True)
    if eig[0] <= 0:
        raise ValueError("Covariance is not positive definite")
    obs = np.concatenate([measured[f"{tr}_cl"][j, 0] for tr, j in slice_keys])
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, map=args.maps, heldout=args.heldout, namaster_version=nmt.__version__, tracers=tracer_names,
                        z=nodes, edges=edges, fit_index=selected,
                        fit_slice=selected // nb, fit_band=selected % nb, cov=cov, error=error,
                        observed=obs[selected], method=method, **extra)
    tmp.replace(target)
    print("Saved", target, cov.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--map", dest="maps", required=True)
    p.add_argument("--windows", required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--heldout", action="store_true", help="use the validation and held-out sky")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", help="first response fit of this map; its model gives the map x slice spectra")
    group.add_argument("--observed", action="store_true", help="measured spectra in the Gaussian formula (biased; kept for reference)")
    p.set_defaults(delete=-1, regions=32)
    run(p.parse_args())
