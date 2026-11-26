"""Plots of the DESI tracer bias (spherexpump/nn/bias.py), locally:

    python scripts/make_bias_plots.py <desi_bias.json> <output directory> [kernel_fit_<zt>.npz]

nn_12_bias.png             b(z) of every tracer for the two fit ranges, with the smooth fits
nn_12_bias_cl_<tracer>.png one panel per redshift window: measured spectrum, the two fitted models, residuals
nn_13_kernel_bias.png      (with a kernel file) slice kernels of the network map times b(z)
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spherexpump.nn.bias import KMAX_FIT, bias_of  # noqa: E402

SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "legend.frameon": False, "figure.facecolor": "white",
})
ORDER = ["BGS_BRIGHT", "LRG", "ELG_LOPnotqso", "QSO"]
NAME = {"BGS_BRIGHT": "BGS Bright", "LRG": "LRG", "ELG_LOPnotqso": "ELG", "QSO": "QSO"}
COL = dict(zip(ORDER, SER))                     # colour follows the tracer
FITC = {"b": SER[0], "b_lin": SER[1]}           # in the spectrum panels colour follows the fit
KEYS = (("b", KMAX_FIT[0]), ("b_lin", KMAX_FIT[1]))


def chi_of(z):
    from astropy.cosmology import Planck18
    return Planck18.comoving_distance(np.asarray(z)).value * Planck18.h


def summary(R, out):
    """b(z) for the two ranges of the fit (filled: with the fitted white term; open: Poisson shot
    noise) with the quadratic in z, and the fitted white term."""
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 0.8], wspace=0.16))
    axs[1].sharey(axs[0])
    tracers = [x for x in ORDER if x in R["tracers"]]
    for ax, (key, kmax) in zip(axs, KEYS):
        for t in tracers:
            T = R["tracers"][t]
            z, b, e = np.array(T["z"]), np.array(T[key], float), np.array(T[key + "_err"], float)
            g = np.isfinite(b)
            k0 = "b0" + key[1:]
            if k0 in T:
                b0 = np.array(T[k0], float)
                ax.plot(z[g], b0[g], color=COL[t], marker="o", ms=4.5, lw=0, mfc="none", mew=0.9, alpha=0.75, zorder=2)
            lab = NAME[t]
            if key + "_fit" in T:
                f = T[key + "_fit"]
                zz = np.linspace(z[g].min(), z[g].max(), 100)
                ax.plot(zz, np.polyval(f["coef"], zz - f["zp"]), color=COL[t], lw=1.4)
                lab += f"  (quadratic: χ² = {f['chi2']:.0f} / {f['dof']})"
            ax.errorbar(z[g], b[g], e[g], color=COL[t], marker="o", ms=4.5, lw=0, elinewidth=1.2, capsize=2, zorder=3, label=lab)
        if key == "b":
            ax.plot([], [], color=INK2, marker="o", ms=4.5, lw=0, mfc="none", mew=0.9, label="Poisson shot noise, no white term")
        ax.legend(fontsize=8, loc="upper left", ncol=1)
        ax.set_xlabel("redshift (mean of the window)")
        ax.set_title(f"k ≤ {kmax} h/Mpc, white term fitted" if key == "b" else f"k ≤ {kmax} h/Mpc, white term from the left panel", fontsize=10)
        ax.set_xlim(0, 2.1)
        ax.set_ylim(0.85, 3.0)
    axs[0].set_ylabel("bias b(z)")
    axs[1].tick_params(labelleft=False)
    ax = axs[2]
    ax.axhline(0, color=INK2, lw=0.7)
    for t in tracers:
        T = R["tracers"][t]
        if "shot" not in T:
            continue
        z, sh, se = np.array(T["z"]), np.array(T["shot"], float), np.array(T["shot_err"], float)
        g = np.isfinite(sh) & np.isfinite(se)
        ax.errorbar(z[g], sh[g], se[g], color=COL[t], marker="o", ms=4.5, lw=0.8, elinewidth=1.2, capsize=2, label=NAME[t])
    ax.set_ylim(-0.25, 0.25)
    ax.set_xlim(0, 2.1)
    ax.set_xlabel("redshift (mean of the window)")
    ax.set_ylabel("white term / Poisson shot noise")
    ax.set_title("fitted white term (k ≤ %s h/Mpc)" % KMAX_FIT[0], fontsize=10)
    sg = ", ".join(f"{NAME[t]} {R['tracers'][t]['sigma']}" for t in tracers)
    fig.suptitle("DESI DR1 tracer bias from auto-spectra in Gaussian redshift windows (σ: " + sg + "); jackknife errors; lines = quadratic in z",
                 fontsize=9.5, color=INK2)
    fig.savefig(os.path.join(out, "nn_12_bias.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote nn_12_bias.png")


def spectra(R, out):
    """One panel per redshift window: l C_l with jackknife errors, the two fitted models over all bands
    (solid inside the range of the fit, dotted beyond), and the residuals in units of the error."""
    for t in [x for x in ORDER if x in R["tracers"]]:
        T = R["tracers"][t]
        z0, z, ell = np.array(T["z0"]), np.array(T["z"]), np.array(T["ell"])
        cl, err = np.array(T["cl"]), np.array(T["err"])
        A, B, C0 = np.array(T["A"]), np.array(T["B"]), np.array(T["C0"])
        S = np.array(T["shot_cl"]) if "shot_cl" in T else np.zeros_like(A)
        shot = np.nan_to_num(np.array(T.get("shot", np.zeros(len(z))), float))
        shot_err = np.array(T.get("shot_err", np.full(len(z), np.nan)), float)
        use = [j for j in range(len(z)) if np.isfinite(np.array(T["b"], float)[j]) or np.isfinite(np.array(T["b_lin"], float)[j])]
        if not use:
            continue
        chi = chi_of(z)
        ncol = min(4, len(use))
        nrow = int(np.ceil(len(use) / ncol))
        fig = plt.figure(figsize=(4.3 * ncol, 3.5 * nrow + 0.5))
        gs = fig.add_gridspec(nrow, ncol, hspace=0.32, wspace=0.26)
        for n, j in enumerate(use):
            r, c = divmod(n, ncol)
            sub = gs[r, c].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.0)
            ax, axr = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
            lmax_show = min(ell[-1], 1.05 * KMAX_FIT[0] * chi[j] + 10)
            m = ell <= lmax_show
            sc = 1e4
            ax.errorbar(ell[m], sc * ell[m] * cl[j, m], sc * ell[m] * err[j, m], color=INK, marker="o", ms=2.6, lw=0, elinewidth=0.8, zorder=3)
            ax.axhline(0, color=INK2, lw=0.6)
            txt = []
            for key, kmax in KEYS:
                b, be = np.array(T[key], float)[j], np.array(T[key + "_err"], float)[j]
                if not np.isfinite(b):
                    continue
                mod = b * b * A[j] + b * B[j] + C0[j] + shot[j] * S[j]
                inr = ell <= kmax * chi[j]
                ax.plot(ell[m & inr], sc * (ell * mod)[m & inr], color=FITC[key], lw=1.5, zorder=4)
                ax.plot(ell[m & ~inr], sc * (ell * mod)[m & ~inr], color=FITC[key], lw=1.0, ls=":", zorder=4)
                ax.axvline(kmax * chi[j], color=FITC[key], lw=0.7, ls="--")
                res = (cl[j] - mod) / err[j]
                axr.plot(ell[m], res[m], color=FITC[key], marker="o", ms=2.2, lw=0)
                txt.append(f"k ≤ {kmax}: b = {b:.2f} ± {be:.2f}, χ² = {np.array(T[key + '_chi2'], float)[j]:.0f} / {int(np.array(T[key + '_dof' if key + '_dof' in T else key + '_nband'], float)[j])}")
            if np.isfinite(shot_err[j]):
                txt.append(f"white term s = {shot[j]:+.3f} ± {shot_err[j]:.3f}")
            ax.text(0.97, 0.97, "\n".join(txt), transform=ax.transAxes, ha="right", va="top", fontsize=7.2)
            top = np.nanmax(sc * (ell * (cl[j] + err[j]))[m])
            ax.set_ylim(min(0.0, np.nanmin(sc * (ell * (cl[j] - err[j]))[m])) - 0.03 * top, 1.52 * top)   # room for the text
            ax.set_title(f"window at z = {z0[j]:.3f}   (effective number {np.array(T['neff'])[j] / 1e3:.0f}k)", fontsize=8.5)
            axr.axhline(0, color=INK2, lw=0.6)
            axr.set_ylim(-4.5, 4.5)
            axr.set_yticks([-3, 0, 3])
            for a in (ax, axr):
                a.set_xscale("log")
                a.set_xlim(18, lmax_show * 1.05)
                tk = [x for x in (20, 30, 50, 100, 200, 300, 500, 1000) if x <= lmax_show * 1.05]
                a.set_xticks(tk)
                a.set_xticklabels([str(x) for x in tk])
                a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.tick_params(labelbottom=False)
            axr.tick_params(labelsize=7)
            ax.tick_params(labelsize=7)
            if c == 0:
                ax.set_ylabel("10⁴ ℓ C$_ℓ$")
                axr.set_ylabel("(data − fit) / σ", fontsize=7.5)
            if r == nrow - 1 or n + ncol >= len(use):
                axr.set_xlabel("multipole ℓ")
        h = [plt.Line2D([], [], color=INK, marker="o", ms=3, lw=0, label="measured, Poisson shot noise N subtracted (jackknife errors)")]
        h += [plt.Line2D([], [], color=FITC[k], lw=1.5, label=f"b²A + bB + C0 + s·N, b fitted for k ≤ {km} h/Mpc (dotted beyond; dashed line: the limit)") for k, km in KEYS]
        ytop, fh = max(a.get_position().y1 for a in fig.axes), fig.get_figheight()
        fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, ytop + 0.32 / fh))
        fig.suptitle(f"DESI DR1 {NAME[t]}: auto-spectra in Gaussian redshift windows (σ = {T['sigma']}) on {T['area_deg2']:.0f} deg², "
                     f"bands of 20 in ℓ, {T['n_cells']} jackknife cells",
                     y=ytop + 0.85 / fh, fontsize=9.5, color=INK2)
        fig.savefig(os.path.join(out, f"nn_12_bias_cl_{t}.png"), bbox_inches="tight")
        plt.close(fig)
        print(f"wrote nn_12_bias_cl_{t}.png")


def kernel(path, bias_json, out, names=None, split="train"):
    """Kernel of the network maps (mean over the maps in `names`, by default the seeds of the
    no-flag network) per bin of redshift, per unit galaxy overdensity (shot noise of the windows
    subtracted), before and after the multiplication by b(z) of the tracer. Errors: jackknife of
    the mean over the maps."""
    F = np.load(path)
    trs = [t for t in ("LRG", "BGS_BRIGHT") if f"{t}_maps" in F]
    maps = [str(x) for x in F["LRG_maps"]]
    if names is None:
        names = [n for n in maps if n.startswith("wc_nobit")] or [next(n for n in ("cnn_flag", "cnn") if n in maps)]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4), sharex=True)
    num = {}
    for ax, corr in zip(axs, (False, True)):
        for t in trs:
            ze = F[f"{t}_z_edges"]
            zc, ok = 0.5 * (ze[1:] + ze[:-1]), F[f"{t}_ok"]
            ii = [[str(x) for x in F[f"{t}_maps"]].index(n) for n in names]
            # every map in units of its own kernel integral over the LRG windows, then the mean
            sc = np.array([F[f"LRG_{split}_K1"][maps.index(n)][F["LRG_ok"]].sum() for n in names])
            k = (F[f"{t}_{split}_K1"][ii] / sc[:, None]).mean(0)                                # [nbin]
            J = (F[f"{t}_{split}_J1"][:, ii] / sc[None, :, None]).mean(1)                        # [ncell, nbin]
            if corr:
                b = F[f"{t}_bias"] if f"{t}_bias" in F else bias_of(t, zc, bias_json, clip=True)
            else:
                b = np.ones(len(zc))
            g = ok & np.isfinite(b)
            e = np.sqrt((len(J) - 1) / len(J) * ((J - J.mean(0)) ** 2).sum(0))
            ax.errorbar(zc[g], (k * b)[g], (e * b)[g], color=COL[t], marker="o" if t == "LRG" else "s", ms=4, lw=0.6, elinewidth=1.1,
                        capsize=1.5, label=f"{NAME[t]} windows")
            num[(t, corr)] = (zc, k * b, J * b, g)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xlabel("redshift")
        ax.set_title("times b(z) of the tracer: response to matter" if corr else "as measured: per unit galaxy overdensity", fontsize=10)
    axs[0].set_ylabel(f"kernel per bin of {ze[1] - ze[0]:.2f} in z (sum over the LRG bins = 1)")
    axs[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Kernel of {', '.join(names)} (mean) on the {split} area, shot noise of the windows subtracted; b(z) for k ≤ {KMAX_FIT[0]} h/Mpc",
                 fontsize=9.5, color=INK2)
    fig.savefig(os.path.join(out, "nn_13_kernel_bias.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote nn_13_kernel_bias.png")
    res = {}
    if len(trs) == 2:                                        # the bins usable for both tracers
        lo = max(num[(t, False)][0][num[(t, False)][3]].min() for t in trs) - 1e-6
        hi = min(num[(t, False)][0][num[(t, False)][3]].max() for t in trs) + 1e-6
        for corr in (False, True):
            v = {}
            for t in trs:
                zc, k, J, g = num[(t, corr)]
                m = g & (zc > lo) & (zc < hi)
                js = J[:, m].sum(1)
                v[t] = (float(k[m].sum()), float(np.sqrt((len(js) - 1) / len(js) * ((js - js.mean()) ** 2).sum())), zc[m].tolist())
            r = v["BGS_BRIGHT"][0] / v["LRG"][0]
            re = r * np.hypot(v["BGS_BRIGHT"][1] / v["BGS_BRIGHT"][0], v["LRG"][1] / v["LRG"][0])
            res["x b" if corr else "raw"] = dict(v, ratio=(r, re))
            print(f"{split}, bins at z = {np.round(v['LRG'][2], 2).tolist()}, sum of the kernel{' x b' if corr else ''}: "
                  + ", ".join(f"{NAME[t]} {x[0]:.4f} ± {x[1]:.4f}" for t, x in v.items()) + f"; ratio BGS / LRG {r:.3f} ± {re:.3f}")
    return res


def main():
    R = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    summary(R, out)
    spectra(R, out)
    if len(sys.argv) > 3:
        kernel(sys.argv[3], sys.argv[1], out)


if __name__ == "__main__":
    main()
