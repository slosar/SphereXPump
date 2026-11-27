"""Production maps: redshift kernel times b(z) of every window, without and with the off-window penalty, from
the Gaussian slices of three DESI tracers (spherexpump.nn.kernel), locally:

    python scripts/make_prod_kernel_plot.py <directory with kernel_fit_<ztag>.npz> <output directory> \
        [lam0ft_s0=no penalty,lam3ft_s0=penalty λ = 3] [train|val]

Every tracer is drawn over its own range (BGS Bright z < 0.5, LRG 0.4 to 1.1, ELG 0.8 to 1.6), not spliced. The
kernel is the one WITHOUT subtraction of the shot noise of the slices (K0 of kernel.py: the regression of the map
on the slice maps as observed). With the subtraction (K1, used in reports/nn_z0500) the fit is unusable for the ELG
slices, whose power is mostly shot noise up to these multipoles: for z0 = 1.0 it gives a constant of -130 ± 280 in
units where K0 peaks at 1. K0 is damped where a tracer is sparse, so the two maps of a window can be compared with
it but its shape is not exactly the response to matter. A kernel is divided by the rms of its map (per unit area of
the tracer's domain); the common scale of a panel is the largest unpenalised value. Writes
prod_03_kernels_<split>.png and kernel_summary_<split>.json (next to the kernel files): per window, run and tracer
the kernel summed inside |z - z0| < 2 sigma_z and outside, with jackknife errors (cells).
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SER = ["#2a78d6", "#eb6834"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.2, "legend.frameon": False, "figure.facecolor": "white",
})
TRACERS = (("BGS_BRIGHT", "BGS Bright", "o"), ("LRG", "LRG", "s"), ("ELG_LOPnotqso", "ELG", "^"))
SIGMA_REL = 0.06


def jk(x):
    return np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))


def kernel_of(F, t, name, split):
    """z, kernel times b per unit rms of the map, its leave-one-cell-out versions [ncell, nbin]."""
    maps = [str(x) for x in F[f"{t}_maps"]]
    i = maps.index(name)
    ze = F[f"{t}_z_edges"]
    zc, b = 0.5 * (ze[1:] + ze[:-1]), F[f"{t}_bias"]
    g = F[f"{t}_ok"] & np.isfinite(b)
    norm = F[f"{t}_{split}_rms"][i] / np.sqrt(len(F[f"{t}_{split}_cells"]))
    return zc[g], (F[f"{t}_{split}_K0"][i] * b / norm)[g], (F[f"{t}_{split}_J0"][:, i] * b / norm)[:, g]


def main():
    d, outdir = sys.argv[1], sys.argv[2]
    pairs = [x.split("=", 1) for x in (sys.argv[3] if len(sys.argv) > 3 else "lam0ft_s0=no penalty,lam3ft_s0=penalty λ = 3").split(",")]
    split = sys.argv[4] if len(sys.argv) > 4 else "train"
    files = sorted(glob.glob(os.path.join(d, "kernel_fit_z*.npz")))
    ncol = 5
    nrow = int(np.ceil(len(files) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(13.5, 2.7 * nrow + 0.6), sharex=True, constrained_layout=True, squeeze=False)
    for ax in axs.ravel()[len(files):]:
        ax.set_visible(False)
    res = {}
    for n, f in enumerate(files):
        F, ax = np.load(f), axs.ravel()[n]
        z0 = int(os.path.basename(f)[12:16]) / 1000.0
        sig = SIGMA_REL * (1 + z0)
        K = {(t, r): kernel_of(F, t, r, split) for t, _, _ in TRACERS for r, _ in pairs}
        A = max(K[(t, pairs[0][0])][1].max() for t, _, _ in TRACERS)       # common scale of the panel
        res[f"{z0:.1f}"] = {}
        for c, (r, lab) in enumerate(pairs):
            res[f"{z0:.1f}"][r] = {}
            for t, tl, mk in TRACERS:
                z, k, J = K[(t, r)]
                ax.errorbar(z, k / A, jk(J) / A, color=SER[c], marker=mk, ms=2.6, mfc="white" if t == "ELG_LOPnotqso" else SER[c], mew=0.7,
                            lw=1.0, elinewidth=0.5, zorder=3 + c)
                inw = np.abs(z - z0) < 2 * sig
                res[f"{z0:.1f}"][r][t] = {"inside": [float(k[inw].sum() / A), float(jk(J[:, inw].sum(1)) / A)],
                                          "outside": [float(k[~inw].sum() / A), float(jk(J[:, ~inw].sum(1)) / A)], "bins inside": int(inw.sum())}
        zf = np.linspace(0, 1.62, 300)
        ax.plot(zf, np.exp(-0.5 * ((zf - z0) / sig) ** 2), color=INK2, lw=1.0, ls=(0, (4, 2)), zorder=2)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"z0 = {z0:.1f}", loc="left")
        ax.set_ylim(-0.45, 1.45)
    h = [plt.Line2D([], [], color=SER[c], lw=1.6, label=lab) for c, (_, lab) in enumerate(pairs)]
    h += [plt.Line2D([], [], color=INK2, marker=mk, mfc="white" if t == "ELG_LOPnotqso" else INK2, lw=0, ms=4, label=f"slices of {tl}") for t, tl, mk in TRACERS]
    h += [plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (4, 2)), label="window of the target")]
    fig.legend(handles=h, loc="outside lower center", ncol=6, fontsize=8.5)
    for ax in axs[-1]:
        ax.set_xlabel("redshift")
    for ax in axs[:, 0]:
        ax.set_ylabel("kernel × b (largest unpenalised = 1)")
    fig.suptitle(f"Kernel times b(z) of the production maps, {'validation' if split == 'val' else 'training'} area, against Gaussian DESI slices (σ = 0.01); "
                 "no shot-noise subtraction; errors: jackknife over cells", fontsize=9.5, x=0.01, ha="left")
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"prod_03_kernels_{split}.png"))
    json.dump(res, open(os.path.join(d, f"kernel_summary_{split}.json"), "w"), indent=1)
    print(f"{split} area: kernel summed inside | outside 2 sigma_z of the window, per tracer (BGS, LRG, ELG); runs: " + ", ".join(l for _, l in pairs))
    for z0, v in res.items():
        print(f"{z0:>5s}  " + "   ||   ".join("  ".join(f"{v[r][t]['inside'][0]:+6.2f}±{v[r][t]['inside'][1]:4.2f} |{v[r][t]['outside'][0]:+6.2f}±{v[r][t]['outside'][1]:4.2f}"
                                                         for t, _, _ in TRACERS) for r, _ in pairs))


if __name__ == "__main__":
    main()
