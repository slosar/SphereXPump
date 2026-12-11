"""Paper figures of the redshift response fits (section "Fitting n(z) and magnification bias"):

    python scripts/paper/fig_response.py

From reports/nn_sigma8/data/response_fit: bands_prod and bands_prodh_full (spherexpump/nn/slice_bands.py; all
thirteen maps on the whole DESI overlap), cov (spherexpump/nn/slice_covariance.py, model spectra), cov_heldout (the
same on the validation and test sky) and the fits in noprior and lam0 (scripts/select_gaussian_response.py).

response_kernels.pdf  the fitted kernels r(z) of the thirteen penalised maps (unit integral) with the band of the
                      jackknife samples, the kernels of the maps made without the penalty (fits in lam0), and the
                      target windows. The fits with the 50% response-fraction prior (prior50) are no longer shown
                      (user, 2026-12-10).
response_slices.pdf   the measured cross-power of every map with every DESI slice, averaged over the fitted bands
                      (l >= 30, k < 0.25 h/Mpc) with mode-count weights, and the fitted model; in grey the same
                      means on the validation and test sky, which the networks did not train on.
"""
import json
import os

import numpy as np

import common as C
from common import plt
from fig_kernels import layout
from spherexpump.nn import spline_response as sr
from spherexpump.nn.response import Theory

MARK = {"BGS_BRIGHT": ("o", "BGS"), "LRG": ("s", "LRG"), "QSO": ("^", "QSO")}


def kernel(z, pars):
    r = np.exp(-0.5 * ((z[:, None] - pars[:, 0]) / pars[:, 1])**2) @ pars[:, 2]
    return r / (r.sum() * (z[1] - z[0]))


def load(kind, z0):
    fit = json.load(open(os.path.join(C.RF, kind, f"z{round(1000*z0):04d}.json")))
    return fit, fit["trials"][fit["retained"] - 1]


def target(z0):
    return 0.06 * (1 + z0) if z0 <= 1 else 0.375


def kernels():
    z = np.arange(0.0005, 3.6, 0.001)
    fig, axs = layout(own_y=True)
    for i, z0 in enumerate(C.NARROW + C.BROAD):
        ax = axs[i]
        ax.axhline(0, color=C.INK2, lw=0.5, zorder=1)
        t = np.exp(-0.5 * ((z - z0) / target(z0))**2)
        ax.plot(z, t / (t.sum() * 0.001), color=C.INK, lw=0.8, ls=(0, (1, 1.2)), zorder=4)
        for kind, col, ls in (("lam0", C.GREEN, "-"), ("noprior", C.BLUE, "-")):
            fit, t = load(kind, z0)
            r = kernel(z, np.array(t["full"]))
            if kind == "noprior":
                jk = np.array([kernel(z, np.array(p)) for p in t["deletions"]])
                e = np.sqrt((len(jk) - 1) / len(jk) * ((jk - jk.mean(0))**2).sum(0))
                ax.fill_between(z, r - e, r + e, color=col, alpha=0.25, lw=0, zorder=2)
            ax.plot(z, r, color=col, lw=1.0 if kind == "noprior" else 0.8, ls=ls, zorder={"lam0": 2.5, "noprior": 3}[kind])
        ax.set_xlim((max(0.0, z0 - 0.45), z0 + 0.75) if z0 <= 1 else (0, 3.4))
        ax.text(0.97, 0.95, f"$z_0={z0:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
        ax.tick_params(pad=1.5, labelsize=6)
    h = [plt.Line2D([], [], color=C.BLUE, lw=1.0, label=r"penalty $\lambda=3$"),
         plt.Line2D([], [], color=C.GREEN, lw=0.8, label="no penalty"),
         plt.Line2D([], [], color=C.INK, lw=0.8, ls=(0, (1, 1.2)), label="target window")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.53, 0.0), handlelength=2.2, columnspacing=1.4)
    fig.text(0.53, 0.062, "redshift", ha="center")
    fig.text(0.004, 0.55, r"kernel $r(z)$", rotation=90, va="center")
    C.save(fig, "response_kernels.pdf")


GREY = "#a9a8a3"


def slices():
    th = Theory(nonlinear=True)
    fig, axs = layout(own_y=True)
    rows = []
    for group, name in ((C.NARROW, "bands_prod"), (C.BROAD, "bands_prodh_full")):
        with np.load(os.path.join(C.RF, name, "bands_-1.npz")) as full:
            templates = sr.templates(full, th, literature=True, kmax=sr.GAUSS_KMAX)
            pz = [p * th.dz for tr in sr.TRACERS for _, p in sr.slice_windows(full, th, tr)]
            nodes = np.concatenate([full[f"{tr}_z"] for tr in sr.TRACERS])
            tracer = np.array([t[0] for t in templates])
            edges, labels = full["edges"], list(full["maps"])
            cl = {tr: full[f"{tr}_cl"] for tr in sr.TRACERS}
            win = [full[f"{tr}_bpw"][sel] for tr, sel, _, _ in templates]
        modes = np.diff(edges.astype(float)**2)
        for z0 in group:
            fit, t = load("noprior", z0)
            im = labels.index(fit["map"])
            pars = np.array(t["full"])
            shapes = np.exp(-0.5 * ((th.z[:, None] - pars[:, 0]) / pars[:, 1])**2)
            response, white = shapes @ pars[:, 2], shapes @ pars[:, 3]
            with np.load(os.path.join(C.RF, "cov", fit["covariance"])) as A:
                cov, sid = A["cov"], A["fit_slice"]
            observed = [c[im] for tr in sr.TRACERS for c in cl[tr]]
            mean, err, model, resid = [], [], [], []
            for j, ((_, sel, den, mag), w) in enumerate(zip(templates, win, strict=True)):
                pred = w @ ((den + mag) @ response) + w.sum(1) * (pz[j] @ white)
                wt = modes[sel] / modes[sel].sum()
                idx = np.flatnonzero(sid == j)
                mean.append(wt @ observed[j][sel]); model.append(wt @ pred)
                err.append(np.sqrt(wt @ cov[np.ix_(idx, idx)] @ wt))
                resid.extend(observed[j][sel] - pred)
            chi2 = float(np.array(resid) @ np.linalg.solve(cov, np.array(resid)))
            assert abs(chi2 - t["chi2"]) < 1e-5 * t["chi2"], (chi2, t["chi2"])
            # the same means on the validation and test sky, which the fit does not use on its own
            with np.load(os.path.join(C.RF, "cov_heldout", fit["covariance"])) as B:
                assert np.array_equal(B["z"], nodes) and bool(B["heldout"]) and str(B["map"]) == fit["map"]
                om, oe = [], []
                for j in range(len(nodes)):
                    idx = np.flatnonzero(B["fit_slice"] == j)
                    wt = modes[B["fit_band"][idx]] / modes[B["fit_band"][idx]].sum()
                    om.append(wt @ B["observed"][idx]); oe.append(np.sqrt(wt @ B["cov"][np.ix_(idx, idx)] @ wt))
            other = (1e7 * np.array(om), 1e7 * np.array(oe))
            rows.append((z0, nodes, tracer, 1e7 * np.array(mean), 1e7 * np.array(err), 1e7 * np.array(model), other))
    for ax, (z0, nodes, tracer, mean, err, model, other) in zip(axs, rows):
        ax.axhline(0, color=C.INK2, lw=0.5, zorder=1)
        ax.plot(nodes, model, color=C.ORANGE, lw=1.0, zorder=3)
        for tr, (mk, _) in MARK.items():
            s = tracer == tr
            if other is not None:
                ax.errorbar(nodes[s] + 0.035, other[0][s], other[1][s], ls="none", marker=mk, ms=2.1, mfc=GREY, mec=GREY, mew=0.4,
                            ecolor=GREY, elinewidth=0.5, zorder=2)
            ax.errorbar(nodes[s], mean[s], err[s], ls="none", marker=mk, ms=2.3, mfc="white", mec=C.INK, mew=0.5, ecolor=C.INK,
                        elinewidth=0.5, zorder=4)
        # Resolve the slices far from the window, where the signal is magnification.
        width = 0.03 * np.abs(mean).max()
        ax.set_yscale("asinh", linear_width=width)
        lo, hi = ax.get_ylim()
        ticks = [v for v in (-10, -1, -0.1, -0.01, 0, 0.01, 0.1, 1, 10) if lo < v < hi and (v == 0 or abs(v) >= 2.5 * width)]
        ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
        ax.set_xlim(0, 3.0 if z0 <= 1 else 3.4)
        ax.text(0.97, 0.95, f"$z_0={z0:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
        ax.tick_params(pad=1.5, labelsize=5.5)
        ax.minorticks_off()
        near = np.abs(nodes - z0) < 0.05
        print(f"  z0 = {z0:.1f}: data / model at the matched slice {float(mean[near][0] / model[near][0]):.3f}, pull {float((mean[near][0] - model[near][0]) / err[near][0]):+.2f}; "
              f"mean pull of the slices beyond z0 + 0.55: {np.mean(((mean - model) / err)[nodes > z0 + 0.55]):+.2f}")
    h = [plt.Line2D([], [], color=C.INK, ls="none", marker=mk, ms=3, mfc="white", mew=0.6, label=lab) for mk, lab in MARK.values()]
    h += [plt.Line2D([], [], color=C.ORANGE, lw=1.0, label="model"),
          plt.Line2D([], [], color=GREY, ls="none", marker="o", ms=2.6, label="validation and test sky")]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.53, 0.0), handlelength=2.2, columnspacing=1.4)
    fig.text(0.53, 0.062, "redshift of the DESI slice", ha="center")
    fig.text(0.004, 0.55, r"$10^7\,\overline{C}^{\,mj}$ (mean over the fitted bands)", rotation=90, va="center")
    C.save(fig, "response_slices.pdf")


if __name__ == "__main__":
    kernels()
    slices()
