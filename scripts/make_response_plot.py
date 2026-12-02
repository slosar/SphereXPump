"""Response of the production maps to matter against redshift after the magnification of the quasars is taken
out (spherexpump.nn.response), locally:

    python -m spherexpump.nn.response <directory with xkernel_fit_<ztag>.npz> --split train
    python scripts/make_response_plot.py <the same directory> <output directory> \
        [lam0ft_s0=no penalty,lam3ft_s0=penalty λ = 3] [train|val] [lin|all]

Points with errors and the full line: the corrected response (BGS at z <= 0.4, LRG 0.5 to 0.8, quasars from 0.9).
The error bars hold the jackknife error and the change of the response for alpha one error higher. Thin dashed
line: before the correction. A panel is scaled so that the Gaussian fitted to the corrected response
of the first run (the window of the target convolved with the grid window) has height 1. Writes
prod_06_response_corrected_<split>.png and response_summary_<split>.json next to the input.
"""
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
SIGW = 0.05


def jk(x):
    return np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))


AREA = {"train": "training area", "val": "validation area", "test": "held-out area", "all": "all three areas"}


def main():
    d, outdir = sys.argv[1], sys.argv[2]
    pairs = [x.split("=", 1) for x in (sys.argv[3] if len(sys.argv) > 3 else "lam0ft_s0=no penalty,lam3ft_s0=penalty λ = 3").split(",")]
    split = sys.argv[4] if len(sys.argv) > 4 else "train"
    bands = sys.argv[5] if len(sys.argv) > 5 else "lin"
    tag = f"{split}{'' if bands == 'lin' else '_' + bands}"
    S = json.load(open(os.path.join(d, f"response_{tag}.json")))
    JK = np.load(os.path.join(d, f"response_{tag}_jk.npz"))
    keys = sorted(S["maps"], key=float)
    ncol = 5
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(13.5, 2.7 * nrow + 0.7), constrained_layout=True, squeeze=False)
    for ax in axs.ravel()[len(keys):]:
        ax.set_visible(False)
    res = {"alpha": S["alpha"], "alpha_err": S["alpha_err"], "maps": {}}
    for n, key in enumerate(keys):
        m, ax = S["maps"][key], axs.ravel()[n]
        z0, sig, zs, isq = m["z0"], m["sigma_z"], np.array(m["z"]), np.array(m["quasar"])
        R, d0, Rj, Rhi = np.array(m["R"]), np.array(m["d"]), JK[f"R_{key}"].astype(np.float64), np.array(m["R_hi"])
        idx = [m["runs"].index(r) for r, _ in pairs]
        sg = np.hypot(sig, SIGW)
        g = np.exp(-0.5 * ((zs - z0) / sg) ** 2)
        w = 1.0 / jk(Rj[:, idx[0]]) ** 2
        fitA = lambda r: (w * g * r).sum(-1) / (w * g * g).sum()
        A = fitA(R[idx[0]])
        far_from = max(0.5, 4 * sg)
        inw, far = np.abs(zs - z0) < 2 * sg, zs > z0 + far_from - 1e-6
        near = ~inw & (np.abs(zs - z0) < far_from - 1e-6)
        res["maps"][key] = {"z0": z0, "sigma_z": sig, "z": zs.tolist()}
        for c, (i, (r, lab)) in enumerate(zip(idx, pairs)):
            ax.plot(zs, d0[i] / A, color=SER[c], lw=0.8, ls=(0, (3, 2)), alpha=0.8, zorder=2)
            etot = np.hypot(jk(Rj[:, i]), Rhi[i] - R[i])                              # jackknife and the error of alpha
            ax.errorbar(zs, R[i] / A, etot / A, color=SER[c], marker="o", ms=2.6, mfc="white", mew=0.8, lw=1.3, elinewidth=0.6, zorder=3 + c)
            sm = lambda msk, f=np.sum: ([float(f(R[i][msk]) / A), float(jk(f(Rj[:, i][:, msk], axis=1)) / A), float((f(Rhi[i][msk]) - f(R[i][msk])) / A)]
                                        if msk.any() else [float("nan")] * 3)
            mz = lambda x: (x[..., inw | near] * zs[inw | near]).sum(-1) / x[..., inw | near].sum(-1)
            res["maps"][key][r] = {"R": (R[i] / A).tolist(), "err": (jk(Rj[:, i]) / A).tolist(), "inside": sm(inw), "near": sm(near),
                                   "far_mean": sm(far, np.mean), "far_mean_before": float(d0[i][far].mean() / A) if far.any() else float("nan"),
                                   "height": [float(fitA(R[i]) / A), float(jk(fitA(Rj[:, i])) / A)],
                                   "mean_z": [float(mz(R[i])), float(jk(mz(Rj[:, i]))), float(mz(Rhi[i]) - mz(R[i]))]}
        zf = np.linspace(0, 3.6, 480)
        ax.plot(zf, np.exp(-0.5 * ((zf - z0) / sg) ** 2), color=INK2, lw=1.0, ls=(0, (1, 1.5)), zorder=1)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"z0 = {z0:.1f}, σ_z = {sig:.2f}", loc="left")
        ax.set_xlim(0, min(zs.max() + 0.1, max(1.6, z0 + 1.2, z0 + 3.2 * sig)))
        ax.set_ylim(-0.45, 1.45)
    h = [plt.Line2D([], [], color=SER[c], lw=1.4, marker="o", ms=3, mfc="white", label=lab) for c, (_, lab) in enumerate(pairs)]
    h += [plt.Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)), label="before the magnification correction"),
          plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (1, 1.5)), label="window of the target")]
    fig.legend(handles=h, loc="outside lower center", ncol=5, fontsize=8.5)
    for ax in axs[-1]:
        ax.set_xlabel("redshift")
    for ax in axs[:, 0]:
        ax.set_ylabel("response to matter per unit z (scaled)")
    what = "k < 0.15 h/Mpc at each redshift" if bands == "lin" else "all bands of the loss"
    fig.suptitle(f"Response of the production maps to matter, {AREA.get(split, split)}, {what}; BGS, LRG (z ≤ 0.8) and quasars (z ≥ 0.9); "
                 f"quasar magnification taken out with 5s − 2 = {S['alpha']:+.2f} ± {S['alpha_err']:.2f} (in the errors)", fontsize=9.5, x=0.01, ha="left")
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"prod_06_response_corrected_{tag}.png"))
    json.dump(res, open(os.path.join(d, f"response_summary_{tag}.json"), "w"), indent=1)
    print(f"{split} area, bands {bands}, alpha {S['alpha']:+.3f} ± {S['alpha_err']:.3f}: sum inside 2 sigma | outside up to max(0.5, 4 sigma) | mean beyond, above "
          "(before the correction) | height | mean z; errors: jackknife, then the change for alpha + its error;  runs: " + ", ".join(l for _, l in pairs))
    f3 = lambda v, n=2: f"{v[0]:+.{n}f}±{v[1]:.{n}f}({v[2]:+.{n}f})"
    for key in keys:
        v = res["maps"][key]
        print(f"{key:>5s}  " + "   ||   ".join(
            f"{f3(v[r]['inside'])} | {f3(v[r]['near'])} | {f3(v[r]['far_mean'], 3)} [{v[r]['far_mean_before']:+6.3f}] | {v[r]['height'][0]:4.2f}±{v[r]['height'][1]:4.2f} | "
            f"{f3(v[r]['mean_z'], 3)}" for r, _ in pairs))


if __name__ == "__main__":
    main()
