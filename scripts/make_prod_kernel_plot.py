"""Production maps: redshift kernel times b(z) of every window, without and with the off-window penalty, from
the Gaussian slices of three DESI tracers (spherexpump.nn.kernel), locally:

    python scripts/make_prod_kernel_plot.py <directory with kernel_fit_<ztag>.npz> <output directory> \
        [lam0ft_s0=no penalty,lam3ft_s0=penalty λ = 3] [val|train]

Each tracer is used where it is dense: BGS Bright below z = 0.42, LRG from there to 0.96, ELG above. Writes
prod_03_kernels_<split>.png and kernel_summary_<split>.json (next to the kernel files): per window and run the mean
redshift, the rms width and the fraction of the kernel inside |z - z0| < 2 sigma_z, with jackknife errors (cells).
The kernel of a map is normalised to sum 1 over the bins; the dashed line is the window W(z) of the target.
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
    "axes.spines.right": False, "lines.linewidth": 1.4, "legend.frameon": False, "figure.facecolor": "white",
})
RANGES = (("BGS_BRIGHT", 0.0, 0.42), ("LRG", 0.42, 0.96), ("ELG_LOPnotqso", 0.96, 9.0))
SIGMA_REL = 0.06


def jk(x):
    return np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))


def kernel_of(F, name, split):
    """z, kernel times b, its leave-one-cell-out versions [ncell, nbin], over the three tracers."""
    have = [t for t, _, _ in RANGES if f"{t}_{split}_cells" in F.files]
    cells = np.unique(np.concatenate([F[f"{t}_{split}_cells"] for t in have]))
    zs, ks, Js = [], [], []
    for t, lo, hi in RANGES:
        if t not in have or name not in [str(x) for x in F[f"{t}_maps"]] or f"{t}_bias" not in F.files:
            continue
        ze = F[f"{t}_z_edges"]
        zc, b, i = 0.5 * (ze[1:] + ze[:-1]), F[f"{t}_bias"], [str(x) for x in F[f"{t}_maps"]].index(name)
        g = F[f"{t}_ok"] & np.isfinite(b) & (zc > lo) & (zc < hi)
        K = F[f"{t}_{split}_K1"][i] * b
        J = np.repeat(K[None], len(cells), 0)          # a cell this tracer does not have: leaving it out changes nothing
        J[np.searchsorted(cells, F[f"{t}_{split}_cells"])] = F[f"{t}_{split}_J1"][:, i] * b
        zs.append(zc[g]), ks.append(K[g]), Js.append(J[:, g])
    return np.concatenate(zs), np.concatenate(ks), np.concatenate(Js, 1)


def stats(k, z, z0, sig):
    tot = k.sum()
    mz = (k * z).sum() / tot
    return np.array([mz, np.sqrt(max((k * (z - mz) ** 2).sum() / tot, 0)), k[np.abs(z - z0) < 2 * sig].sum() / tot])


def main():
    d, outdir = sys.argv[1], sys.argv[2]
    pairs = [x.split("=", 1) for x in (sys.argv[3] if len(sys.argv) > 3 else "lam0ft_s0=no penalty,lam3ft_s0=penalty λ = 3").split(",")]
    split = sys.argv[4] if len(sys.argv) > 4 else "val"
    files = sorted(glob.glob(os.path.join(d, "kernel_fit_z*.npz")))
    ncol = 5
    nrow = int(np.ceil(len(files) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(13.0, 2.5 * nrow + 0.5), sharex=True, constrained_layout=True, squeeze=False)
    for ax in axs.ravel()[len(files):]:
        ax.set_visible(False)
    res = {}
    for n, f in enumerate(files):
        F, ax = np.load(f), axs.ravel()[n]
        z0 = int(os.path.basename(f)[12:16]) / 1000.0
        sig = SIGMA_REL * (1 + z0)
        res[f"{z0:.1f}"] = {}
        zmax = 0
        for c, (r, lab) in enumerate(pairs):
            z, k, J = kernel_of(F, r, split)
            s, sj = stats(k, z, z0, sig), np.array([stats(j, z, z0, sig) for j in J])
            res[f"{z0:.1f}"][r] = {q: [float(a), float(b)] for q, a, b in zip(("mean z", "rms width", "fraction within 2 sigma"), s, jk(sj))}
            ax.errorbar(z, k / k.sum(), jk(J / k.sum()), color=SER[c], marker="o", ms=2.2, lw=1.1, elinewidth=0.6, label=lab, zorder=3 + c)
            zmax = max(zmax, (k / k.sum()).max())
        w = np.exp(-0.5 * ((z - z0) / sig) ** 2)
        ax.plot(z, w / w.sum(), color=INK2, lw=1.0, ls=(0, (4, 2)), label="window of the target", zorder=2)
        ax.axhline(0, color=INK2, lw=0.6)
        for zb in (0.42, 0.96):
            ax.axvline(zb, color=GRID, lw=0.8, zorder=1)
        ax.set_title(f"z0 = {z0:.1f}", loc="left")
        if n == 0:
            ax.legend(fontsize=7.5, loc="upper right")
    for ax in axs[-1]:
        ax.set_xlabel("redshift")
    for ax in axs[:, 0]:
        ax.set_ylabel("kernel × b per bin of 0.02")
    fig.suptitle(f"Kernel times b(z) of the production maps, {'validation' if split == 'val' else 'training'} area: Gaussian DESI slices (σ = 0.01), "
                 "BGS Bright below z = 0.42, LRG to 0.96, ELG above; errors: jackknife over cells", fontsize=9.5, x=0.01, ha="left")
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"prod_03_kernels_{split}.png"))
    json.dump(res, open(os.path.join(d, f"kernel_summary_{split}.json"), "w"), indent=1)
    print(f"{split}: window  " + "   ".join(f"{lab:>34s}" for _, lab in pairs) + "    (mean z, rms width, fraction within 2 sigma_z; Gaussian: 0.954)")
    for z0, v in res.items():
        print(f"{z0:>6s}  " + "   ".join(" ".join(f"{v[r][q][0]:6.3f}±{v[r][q][1]:.3f}" for q in v[r]) for r, _ in pairs))


if __name__ == "__main__":
    main()
