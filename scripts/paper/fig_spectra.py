"""Paper figures of the auto- and cross-spectra of the maps (penalised maps, whole sky):

    python scripts/paper/fig_spectra.py

From reports/nn_sigma8/data/spectra_prod_sky.npz (spherexpump/nn/spectra.py) and sigma8_sky.json / .npz
(spherexpump/nn/sigma8.py, which also gives the predictions for the cross-spectra).

spectra_triangle.pdf   version A: l C_l of every map (diagonal) and of every pair (below), with the fit of the
                       auto-spectrum (signal + white part) and the two predictions of the cross-spectrum: from the
                       signals and the overlap of the kernels alone (white parts independent), and with the white
                       parts added at the same overlap (white parts shared). The vertical range of a cross panel is
                       the geometric mean of the ranges of its two auto panels.
spectra_matrix.pdf     version B: correlation coefficients of the pairs on the bands with k < 0.15 h/Mpc of the lower
                       window, measured (below the diagonal) and predicted from the signals (above), and the spectra
                       of the neighbouring pairs and of three distant pairs."""
import json
import os

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import common as C
from common import plt

RUN = C.RUNS[1][0]
LSHOW = 1150


def load():
    S = np.load(os.path.join(C.S8D, "spectra_prod_sky.npz"))
    J = json.load(open(os.path.join(C.S8G, "sigma8_sky.json")))
    A = np.load(os.path.join(C.S8G, "sigma8_sky.npz"))
    return S, J, A


def cross_panel(ax, S, A, ir, i, j, leff, sel, lf, ms=1.3):
    cl, e = S["cl_mm"][ir, i, j], np.sqrt(np.diag(S["cov_cross"][ir, i, j]))
    ax.axvspan(leff[0] * 0.8, lf[i], color="#efeee9", lw=0)
    ax.axhline(0, color=C.INK2, lw=0.4)
    k = f"cross_pred_{RUN}_{i}_{j}"
    if k in A:
        ax.plot(leff[sel], (leff * A[k.replace("pred", "predn")])[sel], color=C.ORANGE, lw=0.8, zorder=2)
        ax.plot(leff[sel], (leff * A[k])[sel], color=C.BLUE, lw=0.8, zorder=3)
    ax.errorbar(leff[sel], (leff * cl)[sel], (leff * e)[sel], fmt="o", ms=ms, color=C.INK, elinewidth=0.4, lw=0, zorder=4)
    ax.set(xscale="log", xlim=(leff[0] * 0.8, LSHOW * 1.05))


def main():
    S, J, A = load()
    z0s, runs, leff = [round(float(x), 3) for x in S["z0"]], [str(x) for x in S["runs"]], S["leff"]
    ir, nz = runs.index(RUN), len(z0s)
    sel = leff < LSHOW
    lf = [J["maps"][f"{RUN} {z}"]["data"]["act+planck_noact"]["lmax"] for z in z0s]
    top = [1.15 * (leff * S["cl_mm"][ir, i, i])[sel].max() for i in range(nz)]

    # ---- version A
    fig, axs = plt.subplots(nz, nz, figsize=(C.WIDTH, 6.45), gridspec_kw=dict(left=0.035, right=0.995, top=0.995, bottom=0.05, wspace=0.07, hspace=0.07))
    for i in range(nz):
        for j in range(nz):
            ax = axs[j, i]
            if j < i:
                ax.set_visible(False)
                continue
            if i == j:
                cl, e, th = S["cl_mm"][ir, i, i], np.sqrt(np.diag(S["cov_auto"][ir, i])), A[f"th_mm_{RUN}_{z0s[i]}"]
                ax.axvspan(leff[0] * 0.8, lf[i], color="#efeee9", lw=0)
                ax.plot(leff[sel], (leff * (th[0] + th[1]))[sel], color=C.GREEN, lw=0.8, zorder=2)
                ax.plot(leff[sel], (leff * th[0])[sel], color=C.GREEN, lw=0.6, ls=(0, (3, 1.5)), zorder=2)
                ax.errorbar(leff[sel], (leff * cl)[sel], (leff * e)[sel], fmt="o", ms=1.3, color=C.INK, elinewidth=0.4, lw=0, zorder=4)
                ax.set(xscale="log", xlim=(leff[0] * 0.8, LSHOW * 1.05), ylim=(-0.08 * top[i], top[i]))
                ax.set_title(f"$z_0={z0s[i]:.1f}$", fontsize=6.5, pad=1.5)
            else:
                cross_panel(ax, S, A, ir, i, j, leff, sel, lf)
                t = np.sqrt(top[i] * top[j])
                ax.set_ylim(-0.08 * t, t)
            ax.set_yticklabels([])
            ax.tick_params(length=1.5, pad=1, labelsize=5.5)
            ax.minorticks_off()
            ax.set_xticks([100, 1000])
            if j < nz - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xticklabels(["$10^2$", "$10^3$"])
            ax.grid(False)
    for i in range(nz):
        axs[i, 0].set_ylabel(f"${z0s[i]:.1f}$", fontsize=6.5, labelpad=2)
    fig.text(0.52, 0.005, r"multipole $\ell$", ha="center", fontsize=7.5)
    h = [plt.Line2D([], [], color=C.INK, marker="o", ms=2, lw=0, label=r"measured $\ell C_\ell$"),
         plt.Line2D([], [], color=C.GREEN, lw=0.9, label="auto: fit, signal + white"),
         plt.Line2D([], [], color=C.GREEN, lw=0.7, ls=(0, (3, 1.5)), label="auto: signal"),
         plt.Line2D([], [], color=C.BLUE, lw=0.9, label="cross: predicted, white parts independent"),
         plt.Line2D([], [], color=C.ORANGE, lw=0.9, label="cross: predicted, white parts shared"),
         plt.Rectangle((0, 0), 1, 1, fc="#efeee9", ec="none", label=r"bands of the fits ($k<0.15\,h$/Mpc)")]
    fig.legend(handles=h, loc="upper right", bbox_to_anchor=(0.995, 0.99), ncol=1, fontsize=7, handlelength=2.0)
    C.save(fig, "spectra_triangle.pdf")

    # ---- version B
    bsel = lambda i: S["edges"][1:] - 1 <= max(J["maps"][f"{RUN} {z0s[i]}"]["lfit"], S["edges"][1] - 1)
    meas, pred = np.full((nz, nz), np.nan), np.full((nz, nz), np.nan)
    for i in range(nz):
        for j in range(i + 1, nz):
            b = bsel(i)
            den = np.sqrt(S["cl_mm"][ir, i, i][b].sum() * S["cl_mm"][ir, j, j][b].sum())
            meas[i, j] = S["cl_mm"][ir, i, j][b].sum() / den
            k = f"cross_pred_{RUN}_{i}_{j}"
            if k in A:
                pred[i, j] = A[k][b].sum() / den
    fig = plt.figure(figsize=(C.WIDTH, 3.5))
    ax = fig.add_axes([0.06, 0.135, 0.43, 0.43 * C.WIDTH / 3.5])
    M = np.full((nz, nz), np.nan)
    for i in range(nz):
        for j in range(i + 1, nz):
            M[j, i], M[i, j] = meas[i, j], pred[i, j]                       # row j, column i: below the diagonal = measured
    div = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#f4f4f1", "#f6a57b", "#c9501a"])
    im = ax.imshow(np.ma.masked_invalid(M), cmap=div, vmin=-0.8, vmax=0.8, origin="upper")
    for i in range(nz):
        for j in range(nz):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}".replace("0.", "."), ha="center", va="center", fontsize=5.3, color=C.INK)
    ax.set(xticks=range(nz), yticks=range(nz), xticklabels=[f"{z:.1f}" for z in z0s], yticklabels=[f"{z:.1f}" for z in z0s], xlabel=r"$z_0$", ylabel=r"$z_0$")
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = fig.add_axes([0.06, 0.965, 0.43, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=6, length=1.5, pad=1)
    fig.text(0.275, 0.012, "below the diagonal: measured; above: predicted", ha="center", fontsize=6.5)
    cb.outline.set_linewidth(0.4)
    pairs = [(i, i + 1) for i in range(nz - 1)] + [(2, 4), (4, 7), (6, 9)]
    gs = fig.add_gridspec(4, 3, left=0.565, right=0.995, top=0.985, bottom=0.12, wspace=0.08, hspace=0.12)
    for n, (i, j) in enumerate(pairs):
        ax = fig.add_subplot(gs[n // 3, n % 3])
        cross_panel(ax, S, A, ir, i, j, leff, sel, lf, ms=1.6)
        t = np.sqrt(top[i] * top[j])
        ax.set_ylim(-0.12 * t, t)
        ax.set_yticklabels([])
        ax.tick_params(length=1.5, pad=1, labelsize=6)
        ax.minorticks_off()
        ax.set_xticks([100, 1000])
        ax.set_xticklabels(["$10^2$", "$10^3$"] if n // 3 == 3 else [])
        ax.grid(False)
        ax.text(0.95, 0.92, f"${z0s[i]:.1f}\\times{z0s[j]:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
    fig.text(0.78, 0.02, r"multipole $\ell$", ha="center", fontsize=7.5)
    fig.text(0.545, 0.55, r"$\ell C_\ell$ of the pair (scaled)", rotation=90, va="center", fontsize=7.5)
    C.save(fig, "spectra_matrix.pdf")
    print("correlation coefficients, measured / predicted, neighbouring pairs:",
          [(z0s[i], z0s[i + 1], round(float(meas[i, i + 1]), 3), round(float(pred[i, i + 1]), 3)) for i in range(nz - 1)])
    print("second neighbours:", [(z0s[i], z0s[i + 2], round(float(meas[i, i + 2]), 3), round(float(pred[i, i + 2]), 3)) for i in range(nz - 2)])
    far = np.array([[meas[i, j], pred[i, j]] for i in range(nz) for j in range(i + 3, nz)])
    print(f"pairs further apart: measured {far[:, 0].min():+.3f} to {far[:, 0].max():+.3f}, predicted {np.nanmin(far[:, 1]):+.3f} to {np.nanmax(far[:, 1]):+.3f}")


if __name__ == "__main__":
    main()
