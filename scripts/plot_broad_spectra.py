"""Auto- and cross-spectra of the three broad maps (z0 = 1.5, 2.0, 2.5) on the whole sky with the fits of sigma8.py,
in the layout of the paper figure spectra_triangle.pdf (which holds the ten windows z0 <= 1).

    R=reports/nn_sigma8/data/response_fit; D=reports/nn_sigma8/data
    python -m spherexpump.nn.sigma8 $D/spectra_prodh_sky.npz $R/noprior $D/gauss_prodh --gaussian --tag _sky --nreal 50
    python scripts/plot_broad_spectra.py

Diagonal: l C_l of a map, the fit of equation (model) of the paper on the bands with k < 0.15 h/Mpc (clustering with
the fitted kernel + white part, both free, jointly with the lensing cross-spectra), and its clustering part.
Below: l C_l of the pairs with the two predictions (white parts independent, or shared as the kernels overlap).
Writes reports/nn_sigma8/spectra_broad.png and Paper/figures/spectra_broad.pdf and prints the fitted numbers.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper"))
import common as C
from common import plt
import fig_spectra as F


def main():
    S = np.load(os.path.join(C.S8D, "spectra_prodh_sky.npz"))
    J = json.load(open(os.path.join(C.S8D, "gauss_prodh", "sigma8_sky.json")))
    A = np.load(os.path.join(C.S8D, "gauss_prodh", "sigma8_sky.npz"))
    RUN = F.RUN
    z0s, runs, leff = [round(float(x), 3) for x in S["z0"]], [str(x) for x in S["runs"]], S["leff"]
    ir, nz = runs.index(RUN), len(z0s)
    sel = leff < F.LSHOW
    D = [J["maps"][f"{RUN} {z}"]["data"]["act+planck_noact"] for z in z0s]
    lf = [d["lmax"] for d in D]
    top = [1.15 * (leff * S["cl_mm"][ir, i, i])[sel].max() for i in range(nz)]
    fig, axs = plt.subplots(nz, nz, figsize=(C.WIDTH, 4.6), gridspec_kw=dict(left=0.06, right=0.995, top=0.95, bottom=0.09, wspace=0.08, hspace=0.1))
    for i in range(nz):
        for j in range(nz):
            ax = axs[j, i]
            if j < i:
                ax.set_visible(False)
                continue
            if i == j:
                cl, e, th = S["cl_mm"][ir, i, i], np.sqrt(np.diag(S["cov_auto"][ir, i])), A[f"th_mm_{RUN}_{z0s[i]}"]
                ax.axvspan(leff[0] * 0.8, lf[i], color="#efeee9", lw=0)
                ax.plot(leff[sel], (leff * (th[0] + th[1]))[sel], color=C.GREEN, lw=0.9, zorder=2)
                ax.plot(leff[sel], (leff * th[0])[sel], color=C.GREEN, lw=0.7, ls=(0, (3, 1.5)), zorder=2)
                ax.errorbar(leff[sel], (leff * cl)[sel], (leff * e)[sel], fmt="o", ms=1.8, color=C.INK, elinewidth=0.5, lw=0, zorder=4)
                ax.set(xscale="log", xlim=(leff[0] * 0.8, F.LSHOW * 1.05), ylim=(-0.08 * top[i], top[i]))
                ax.set_title(f"$z_0={z0s[i]:.1f}$", fontsize=8, pad=2)
            else:
                F.cross_panel(ax, S, A, ir, i, j, leff, sel, lf, ms=1.8)
                t = np.sqrt(top[i] * top[j])
                ax.set_ylim(-0.08 * t, t)
            ax.set_yticklabels([])
            ax.tick_params(length=2, pad=1.5, labelsize=6.5)
            ax.minorticks_off()
            ax.set_xticks([100, 1000])
            ax.set_xticklabels(["$10^2$", "$10^3$"] if j == nz - 1 else [])
            ax.grid(False)
    for i in range(nz):
        axs[i, 0].set_ylabel(f"${z0s[i]:.1f}$", fontsize=8, labelpad=2)
    fig.text(0.53, 0.01, r"multipole $\ell$", ha="center", fontsize=8)
    h = [plt.Line2D([], [], color=C.INK, marker="o", ms=2.5, lw=0, label=r"measured $\ell C_\ell$"),
         plt.Line2D([], [], color=C.GREEN, lw=0.9, label="auto: fit, signal + white"),
         plt.Line2D([], [], color=C.GREEN, lw=0.7, ls=(0, (3, 1.5)), label="auto: signal"),
         plt.Line2D([], [], color=C.BLUE, lw=0.9, label="cross: predicted, white parts independent"),
         plt.Line2D([], [], color=C.ORANGE, lw=0.9, label="cross: predicted, white parts shared"),
         plt.Rectangle((0, 0), 1, 1, fc="#efeee9", ec="none", label=r"bands of the fits ($k<0.15\,h$/Mpc)")]
    fig.legend(handles=h, loc="upper right", bbox_to_anchor=(0.995, 0.95), ncol=1, fontsize=7.5, handlelength=2.0)
    out = os.path.join(C.S8D, "..", "spectra_broad.png")
    fig.savefig(out, dpi=200)
    print("wrote", os.path.normpath(out))
    C.save(fig, "spectra_broad.pdf")                  # the paper figure
    print("z0 | bands to l | chi2 / data (lensing ACT + Planck outside ACT and auto) | bias from lensing, from the auto-spectrum | sigma_8 = fid x ratio | white part / level at l > 900")
    for z, d in zip(z0s, D):
        p = d["p"]
        print(f" {z:.1f}  {d['nbands']:2d} {d['lmax']:5.0f}   {d['chi2']:6.1f} / {d['ndata']}   {p[0]:.4f}  {np.sqrt(p[1]):.4f}   {d['sigma8']:.3f} +- {d['err_fit']:.3f}   {p[2] / d['plateau']:.2f}")
    hi = leff > 900
    c = S["cl_mm"][ir][:, :, hi].sum(-1)
    print("correlation of the maps at l > 900:", np.round(c / np.sqrt(np.outer(np.diag(c), np.diag(c))), 2).tolist())
    b = [S["edges"][1:] - 1 <= lf[i] for i in range(nz)]
    for i in range(nz):
        for j in range(i + 1, nz):
            m = S["cl_mm"][ir, i, j][b[i]].sum() / np.sqrt(S["cl_mm"][ir, i, i][b[i]].sum() * S["cl_mm"][ir, j, j][b[i]].sum())
            k = f"cross_pred_{RUN}_{i}_{j}"
            pr = A[k][b[i]].sum() / np.sqrt(S["cl_mm"][ir, i, i][b[i]].sum() * S["cl_mm"][ir, j, j][b[i]].sum()) if k in A else float("nan")
            print(f" correlation {z0s[i]} x {z0s[j]} on the bands with k < 0.15: measured {m:.2f}, predicted from the kernels {pr:.2f}")


if __name__ == "__main__":
    main()
