"""Plot targeted windows, retained response curves, and measured/modelled mean DESI cross-power.

R=reports/nn_sigma8/data/response_fit
python scripts/plot_selected_gaussian_slices.py $R/bands_prod $R/bands_prodh_full $R/cov

Fits: $R/noprior (whole DESI overlap, k < 0.25 h/Mpc with halofit, model-spectra covariance, literature
magnification, no response-fraction prior). The paper
version of these figures is scripts/paper/fig_response.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from scipy.linalg import solve_triangular

from gaussian_response_z0500 import OUT, ROOT, Theory, fig, sr
from shared_gaussian_z0500 import gaussians


def measure_group(bands, cov_dir, theory):
    rows = []
    with np.load(bands / "bands_-1.npz") as full:
        templates = sr.templates(full, theory, literature=True, kmax=sr.GAUSS_KMAX)
        pz = [p * theory.dz for tr in sr.TRACERS for _, p in sr.slice_windows(full, theory, tr)]
        nodes = np.concatenate([full[f"{tr}_z"] for tr in sr.TRACERS])
        edges = full["edges"]
        by_tracer = {tr: full[f"{tr}_cl"] for tr in sr.TRACERS}
        weighted_bands = []
        for tr, sel, _, _ in templates:
            win = full[f"{tr}_bpw"][sel]
            modes = np.diff(edges.astype(float)**2)[sel]
            weighted_bands.append((win, modes / modes.sum()))
        for im, label in enumerate(full["maps"]):
            tag = label.split("_")[0]
            fit = json.loads((OUT / "data/response_fit/noprior" / f"{tag}.json").read_text())
            assert fit["map"] == label and fit["response_fraction_floor"] is None
            assert bool(full["heldout"]) == fit["heldout_sky"]
            model = fit["trials"][fit["retained"]-1]
            c, width, a, b = np.array(model["full"]).T
            shapes = gaussians(theory.z, c, width)
            response = shapes @ a
            white = shapes @ b
            target_file = ROOT / "reports/nn_prod/data/xkern_h" / f"xkernel_fit_{tag}.npz"
            with np.load(target_file) as target:
                z0, target_width = float(target["z0"]), float(target["sigma_z"])
            assert np.isclose(z0, fit["matched_band"]["z"])
            target = np.exp(-.5*((theory.z - z0) / target_width)**2)
            observed = [slice_cl[im] for tr in sr.TRACERS for slice_cl in by_tracer[tr]]
            with np.load(cov_dir / fit["covariance"]) as archive:
                cov = archive["cov"]
                slice_ids = archive["fit_slice"]
                band_ids = archive["fit_band"]
                np.testing.assert_array_equal(nodes, archive["z"])
                data_vector = archive["observed"]
            means, errors, totals, residuals = [], [], [], []
            for j, ((_, sel, den, mag), (win, weights)) in enumerate(zip(templates, weighted_bands, strict=True)):
                rr = win @ ((den + mag) @ response)
                nn = win.sum(axis=1) * (pz[j] @ white)
                pred = rr + nn
                obs = observed[j][sel]
                idx = np.flatnonzero(slice_ids == j)
                np.testing.assert_array_equal(band_ids[idx], np.flatnonzero(sel))
                np.testing.assert_allclose(data_vector[idx], obs, rtol=2e-6, atol=1e-15)
                if np.isclose(nodes[j], z0):
                    # the band of the response fraction: the last one below k = 0.15 h/Mpc of the matched slice
                    ib = int(np.flatnonzero(edges[np.flatnonzero(sel)] == fit["matched_band"]["ell_min"])[0])
                    np.testing.assert_allclose([rr[ib], nn[ib]], model["matched_powers"][0],
                                               atol=2e-16, rtol=2e-7)
                totals.append(weights @ pred)
                means.append(weights @ obs)
                errors.append(np.sqrt(weights @ cov[np.ix_(idx, idx)] @ weights))
                residuals.extend(obs - pred)
            resid = solve_triangular(np.linalg.cholesky(cov), residuals, lower=True)
            np.testing.assert_allclose(resid @ resid, model["chi2"], rtol=1e-7)
            rows.append(dict(z0=z0, target=target/(theory.dz*target.sum()),
                             response=response/(theory.dz*response.sum()),
                             k=len(c), nodes=nodes, measured=np.array(means)*1e7,
                             error=np.array(errors)*1e7, model=np.array(totals)*1e7))
    return rows


def plot_page(z, rows, out):
    plt = fig.plt
    teal, orange, dark, muted = "#00766e", "#c65b25", "#263648", "#606c78"
    n = len(rows)
    plot, axes = plt.subplots(n, 2, figsize=(11.6, 1.98*n + 1.4), squeeze=False)
    plot.subplots_adjust(left=.085, right=.985, bottom=.85/plot.get_figheight(),
                         top=1-.97/plot.get_figheight(), hspace=.45, wspace=.23)
    plot.suptitle("Redshift response and DESI cross-power", x=.085, y=.986, ha="left",
                  fontsize=17, fontweight="bold")
    plot.text(.085, 1-.49/plot.get_figheight(),
              "Median-subtracted maps   ·   model-spectra covariance, literature magnification, no prior   ·   " +
              "Full DESI overlap",
              color=muted, fontsize=9.5)
    for i, (row, (left, right)) in enumerate(zip(rows, axes, strict=True)):
        z0 = row["z0"]
        left.axhline(0, color=".7", lw=.65)
        left.plot(z, row["target"], color=dark, ls="--", lw=1.5)
        left.plot(z, row["response"], color=teal, lw=2)
        left.set_xlim(0, 3.6 if z0>1 else 1.65)
        left.set_ylabel("Unit-area kernel")
        left.set_title(rf"$z_0={z0:.1f}$   ·   {row['k']} Gaussian" + ("s" if row["k"]>1 else ""),
                       fontsize=10.5, loc="left")
        right.axhline(0, color=".6", lw=.7)
        right.plot(row["nodes"], row["model"], color=orange, lw=1.8, zorder=3)
        right.errorbar(row["nodes"], row["measured"], yerr=row["error"], fmt="o",
                       mfc="white", mec=dark, mew=.8, ms=3.7, ecolor=dark, elinewidth=.8,
                       capsize=1.6, zorder=4)
        right.set_xlim(0, 3.4 if z0>1 else 3.)
        right.set_ylabel(r"$10^7\,\overline{C}^{\,m\times g}$")
        if z0 > 1:
            # Preserve the noisy low-z bin while resolving the high-z signal near zero.
            right.set_yscale("asinh", linear_width=.045)
            lo, hi = right.get_ylim()
            ticks = [v for v in (-5, -2, -.5, -.1, -.03, 0, .03, .1, .5, 2, 5) if lo < v < hi]
            right.set_yticks(ticks, [f"{v:g}" for v in ticks])
            right.minorticks_off()
        for ax in (left, right):
            ax.grid(False)
            ax.grid(axis="y", color="#e1e5e9", linewidth=.5)
            ax.tick_params(labelsize=8, length=3)
        if i==n-1:
            left.set_xlabel("Redshift")
            right.set_xlabel("DESI slice redshift")
    hleft=[Line2D([],[],color=dark,ls="--",lw=1.6,label="Target window"),
           Line2D([],[],color=teal,lw=2,label="Fitted Gaussian sum")]
    hright=[Line2D([],[],marker="o",mfc="white",mec=dark,ls="none",label="Data ± 1σ (model covariance)"),
            Line2D([],[],color=orange,lw=1.8,label="Response + white noise + magnification")]
    for x, handles in ((.085,hleft),(.545,hright)):
        plot.legend(handles=handles,loc="upper left",bbox_to_anchor=(x,1-.56/plot.get_figheight()),
                    fontsize=9,frameon=False,borderaxespad=0,ncol=2,columnspacing=1.2,handlelength=1.8)
    note = r"Cross-power is mode-weighted over the fitted bands of each DESI slice ($\ell\geq 30$, $k_{\max}=0.25\,h\,\mathrm{Mpc}^{-1}$)."
    if rows[0]["z0"] > 1:
        note += " Cross-power axes use an asinh scale."
    plot.text(.085, .11/plot.get_figheight(), note, color=muted, fontsize=8.5)
    plot.savefig(out, dpi=185, facecolor="white")
    plt.close(plot)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("narrow", "broad", "covariances"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    th = Theory(nonlinear=True)
    narrow = measure_group(args.narrow, args.covariances, th)
    broad = measure_group(args.broad, args.covariances, th)
    for rows in (narrow[:5], narrow[5:], broad):
        tag = "_".join(f"{r['z0']:.1f}".replace(".", "p") for r in (rows[0], rows[-1]))
        plot_page(th.z, rows, OUT / f"response_crosspower_{tag}.png")
