"""Fit shared Gaussian shapes to response and white cross-power at z0=0.5.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/shared_gaussian_z0500.py /tmp/spx-bands-narrow
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from gaussian_response_z0500 import LABEL, OUT, fig, optimize, read_bands, sr


# Fit the noise amplitudes in these units to keep the design columns comparable.
NOISE_UNIT = 1e-7


def gaussians(z, centres, widths):
    return np.exp(-0.5 * ((z[:, None] - centres) / widths)**2)


def joint_profile(z, operators, data, centres, widths, has_response=None):
    """Least squares in the amplitudes at fixed shapes. Components with has_response False carry white
    cross-power only (response amplitude zero). Returns chi^2, the amplitudes (response, then white, zeros
    included) and the gradients with centre and width."""
    response, noise = operators
    delta = z[:, None] - centres
    shapes = gaussians(z, centres, widths)
    use = np.ones(len(centres), bool) if has_response is None else np.asarray(has_response, bool)
    design = np.column_stack((response @ shapes[:, use], noise @ shapes))
    amps = np.linalg.lstsq(design, data, rcond=1e-12)[0]
    residual = design @ amps - data
    a = np.zeros(len(centres))
    a[use], b = amps[:use.sum()], amps[use.sum():]
    gradient = 2 * ((residual @ response)[:, None] * a + (residual @ noise)[:, None] * b)
    weighted = gradient * shapes * delta / widths**2
    return residual @ residual, np.r_[a, b], weighted.sum(axis=0), (weighted * delta / widths).sum(axis=0)


def fit_next(z, nodes, operators, data, centres, widths, anchor=(.5, .09), profile_fn=joint_profile, nrandom=120):
    # Cover all measured slice centres and the range from a minimum-width
    # peak to a survey-wide term. Jointly optimize all old and new shapes.
    starts = []
    for m in nodes:
        for w in (.04 * (1 + m), .12 * (1 + m), .4, 1., 2., 4.):
            ms, ws = np.r_[centres, m], np.r_[widths, w]
            score = profile_fn(z, operators, data, ms, ws)[0]
            starts.append((score, ms, ws))
    # Refine the best seed at each location and each scale, plus the best overall.
    scores = np.array([s[0] for s in starts]).reshape(len(nodes), -1)
    nscale = scores.shape[1]
    seeds = set(np.argmin(scores, axis=1) + nscale * np.arange(len(nodes)))
    seeds.update(np.argmin(scores, axis=0) * nscale + np.arange(nscale))
    seeds.update(np.argsort(scores, axis=None)[:16])
    initial = [(starts[i][1], starts[i][2]) for i in sorted(seeds)]
    if len(centres):
        # Also search independently of the last optimum. Opposite-sign
        # components can nearly coincide and trap a warm-start search.
        rng = np.random.default_rng(5351 + len(centres))
        # About 1% of such starts reach the best third Gaussian of the z0 = 0.9 map: 120 starts miss it one time in five.
        for _ in range(nrandom):
            ms = np.r_[anchor[0], rng.uniform(nodes[0], nodes[-1], size=len(centres))]
            widths_random = np.exp(rng.uniform(np.log(.04 * (1 + ms)), np.log(4)))
            widths_random[0] = anchor[1]
            initial.append((ms, widths_random))
    fits = [optimize(z, operators, data, ms, ws, True, (nodes[0], nodes[-1]),
                     profile_fn=profile_fn) for ms, ws in initial]
    return min(fits, key=lambda x: x[0])


def make_plot(z, nodes, windows, trials):
    selected = trials[-2]
    shapes = gaussians(z, selected["centre"], selected["width"])
    response = shapes @ selected["response_amplitude"]
    noise = shapes @ selected["noise_amplitude"]
    old = json.loads((OUT / "data/gaussian_response_z0500.json").read_text())["continuous"][0]
    old_shape = gaussians(z, old["centre"], old["width"]) @ old["amplitude"]
    previous = json.loads((OUT / "data/gaussian_white_z0500.json").read_text())
    np.testing.assert_allclose(nodes, [row["z"] for row in previous])
    plot, (ax, nx) = fig.plt.subplots(2, 1, figsize=(8.5, 6), sharex=True, constrained_layout=True)
    ax.plot(z, old_shape, ls="--", color=".45", label="One Gaussian with 29 free white levels")
    ax.plot(z, response, color=fig.BLUE, lw=2, label="Shared Gaussian fit")
    ax.axhline(0, color=".6", lw=.65)
    ax.set(title=r"Response and white cross-power of the $z_0=0.5$ map", ylabel="Response (fitted amplitude)")
    ax.legend(fontsize=9)
    nx.errorbar(nodes, [r["N"] * 1e7 for r in previous],
                yerr=[r["jk_error"] * 1e7 for r in previous], fmt=".", color=".55",
                label="Previous free levels (jackknife errors)")
    nx.plot(z, noise * 1e7, color=fig.ORANGE, lw=1.6, label="Shared Gaussian fit")
    nx.plot(nodes, (windows @ noise) * 1e7, "o", ms=3, color=fig.ORANGE, label="Averaged over each DESI slice")
    nx.axhline(0, color=".6", lw=.65)
    nx.set(xlim=(0, 3.1), xlabel="Redshift", ylabel=r"White cross-power $10^7 N$")
    nx.legend(fontsize=8, loc="lower right")
    plot.savefig(OUT / "shared_gaussian_z0500.png", dpi=180)
    fig.plt.close(plot)


def main(bands):
    with np.load(OUT / "data/spline/fit_prod.npz") as ref:
        th, nodes, ops, whites, observed, err = read_bands(bands, ref)
        alpha = float(ref["alpha"])
    with np.load(bands / "bands_-1.npz") as full:
        windows = np.array([p * th.dz for tr in sr.TRACERS for _, p in sr.slice_windows(full, th, tr)])
    noise_op = np.vstack([v[:, None] * window for v, window in zip(whites, windows, strict=True)])
    matrix = np.column_stack((np.vstack(ops), noise_op * NOISE_UNIT)) / err[:, None]
    y = observed / err
    out = fit_model(th.z, nodes, matrix, y, alpha)
    (OUT / "data/shared_gaussian_z0500.json").write_text(json.dumps(out, indent=2) + "\n")
    make_plot(th.z, nodes, windows, out["trials"])


def fit_model(z, nodes, matrix, y, alpha):
    # Orthogonal compression preserves the objective up to a parameter-independent offset.
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    keep = s > s[0] * 1e-13
    operators = np.hsplit(s[keep, None] * vt[keep], 2)
    data = u[:, keep].T @ y
    offset = np.linalg.norm(y - u[:, keep] @ data)**2
    centres = widths = np.array([])
    previous = float(y @ y)
    out = dict(map=LABEL, bands=len(y), slices=len(nodes), alpha=alpha, threshold=8,
               null_chi2=previous, trials=[])
    while True:
        value, centres, widths, amps = fit_next(z, nodes, operators, data, centres, widths)
        ra, na = np.split(amps, 2)
        shapes = gaussians(z, centres, widths)
        residual = matrix @ np.r_[shapes @ ra, shapes @ na] - y
        total = float(residual @ residual)
        np.testing.assert_allclose(total, value + offset, rtol=1e-7)
        improvement = previous - total
        dof = len(y) - 4 * len(centres)
        order = np.argsort(centres)
        row = dict(components=len(centres), chi2=total, dof=dof, p_upper=chi2.sf(total, dof),
                   p_lower=chi2.cdf(total, dof), improvement=improvement, retained=improvement > 8,
                   centre=centres[order].tolist(), width=widths[order].tolist(),
                   response_amplitude=ra[order].tolist(), noise_amplitude=(na[order] * NOISE_UNIT).tolist())
        out["trials"].append(row)
        print(row, flush=True)
        if not row["retained"]:
            break
        previous = total
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bands", type=Path)
    main(parser.parse_args().bands)
