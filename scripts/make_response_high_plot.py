"""Response to matter of the windows above z = 1 (set `prodh`), one large panel per window:

    python scripts/make_response_high_plot.py reports/nn_prod/data/xkern_h reports/nn_prod/figures [1.5,2.0,2.5]

Needs response_<area>.json and response_<area>_jk.npz for all, train, val, test (spherexpump.nn.response).
Top row: all three areas together, map without and with the penalty, the response before the magnification
correction (dashed) and the window of the target (dotted). Scaled so that the Gaussian of the target fitted to the
map without penalty has height 1.
Bottom row: the penalised map on the training, validation and held-out areas, all three divided by the height
fitted on the training area, so that a smaller response on the other areas shows as a lower curve.
Error bars: jackknife and the change for alpha one error higher. Writes prod_12_response_high_windows.png.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SER = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.4, "legend.frameon": False, "figure.facecolor": "white",
})
SIGW = 0.05
RUNS = [("lam0ft_s0", "no penalty"), ("lam3ft_s0", "penalty λ = 3")]
AREAS = [("train", "training area"), ("val", "validation area"), ("test", "held-out area")]


def jk(x):
    return np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))


def get(d, area, key):
    S = json.load(open(os.path.join(d, f"response_{area}.json")))
    J = np.load(os.path.join(d, f"response_{area}_jk.npz"))
    m = S["maps"][key]
    out = {"z": np.array(m["z"]), "z0": m["z0"], "sig": m["sigma_z"], "alpha": (S["alpha"], S["alpha_err"])}
    for r, _ in RUNS:
        i = m["runs"].index(r)
        R, Rhi, Rj = np.array(m["R"])[i], np.array(m["R_hi"])[i], J[f"R_{key}"][:, i].astype(np.float64)
        out[r] = {"R": R, "d": np.array(m["d"])[i], "ejk": jk(Rj), "err": np.hypot(jk(Rj), Rhi - R)}
    return out


def height(x, r):
    g = np.exp(-0.5 * ((x["z"] - x["z0"]) / np.hypot(x["sig"], SIGW)) ** 2)
    w = 1.0 / x[r]["ejk"] ** 2
    return (w * g * x[r]["R"]).sum() / (w * g * g).sum()


def main():
    d, outdir = sys.argv[1], sys.argv[2]
    keys = (sys.argv[3] if len(sys.argv) > 3 else "1.5,2.0,2.5").split(",")
    fig, axs = plt.subplots(2, len(keys), figsize=(4.9 * len(keys), 7.6), constrained_layout=True, squeeze=False, sharex=True)
    zf = np.linspace(0, 3.6, 500)
    for c, key in enumerate(keys):
        A = get(d, "all", key)
        sg = np.hypot(A["sig"], SIGW)
        tgt = np.exp(-0.5 * ((zf - A["z0"]) / sg) ** 2)
        ax = axs[0, c]
        a0 = height(A, RUNS[0][0])
        for k, (r, lab) in enumerate(RUNS):
            ax.plot(A["z"], A[r]["d"] / a0, color=SER[k], lw=0.9, ls=(0, (3, 2)), alpha=0.85, zorder=2)
            ax.errorbar(A["z"], A[r]["R"] / a0, A[r]["err"] / a0, color=SER[k], marker="o", ms=3.4, mfc="white", mew=0.9,
                        lw=1.5, elinewidth=0.7, zorder=3 + k, label=lab)
        ax.plot(zf, tgt, color=INK2, lw=1.1, ls=(0, (1, 1.5)), zorder=1)
        ax.set_title(f"z0 = {A['z0']:.1f}, σ_z = {A['sig']:.3f}: all three areas (fitted peak = 1)", loc="left")
        ax = axs[1, c]
        T = get(d, "train", key)
        a1 = height(T, RUNS[1][0])
        for k, (area, lab) in enumerate(AREAS):
            X = T if area == "train" else get(d, area, key)
            off = (k - 1) * 0.012                                                    # so that the error bars do not hide each other
            ax.errorbar(X["z"] + off, X[RUNS[1][0]]["R"] / a1, X[RUNS[1][0]]["err"] / a1, color=SER[k], marker="o", ms=3.0, mfc="white",
                        mew=0.9, lw=1.4, elinewidth=0.7, zorder=5 - k, label=lab)
        ax.plot(zf, tgt, color=INK2, lw=1.1, ls=(0, (1, 1.5)), zorder=1)
        ax.set_title(f"z0 = {A['z0']:.1f}: penalised map per area (training peak = 1)", loc="left")
        ax.set_xlabel("redshift")
        for ax in axs[:, c]:
            ax.axhline(0, color=INK2, lw=0.7)
            ax.axvline(A["z0"], color=GRID, lw=1.0, zorder=0)
            ax.set_xlim(0, 3.45)
    for row in axs:
        lo = min(a.get_ylim()[0] for a in row)
        hi = max(a.get_ylim()[1] for a in row)
        for a in row:
            a.set_ylim(min(lo, -0.3), hi)
    axs[0, 0].set_ylabel("response to matter per unit z")
    axs[1, 0].set_ylabel("response to matter per unit z")
    h = axs[0, 0].get_legend_handles_labels()
    extra = [plt.Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 2)), label="before the magnification correction"),
             plt.Line2D([], [], color=INK2, lw=1.1, ls=(0, (1, 1.5)), label="window of the target")]
    axs[0, 0].legend(h[0] + extra, h[1] + [e.get_label() for e in extra], loc="upper left", fontsize=8.5)
    axs[1, 0].legend(*axs[1, 0].get_legend_handles_labels(), loc="upper left", fontsize=8.5)
    al = get(d, "all", keys[0])["alpha"]
    fig.suptitle("Response of the three windows above z = 1 to matter, k < 0.15 h/Mpc, measured with quasar windows of width 0.05\n"
                 f"Magnification of the quasars taken out with 5s − 2 = {al[0]:+.2f} ± {al[1]:.2f} (top) and {get(d, 'train', keys[0])['alpha'][0]:+.2f} ± "
                 f"{get(d, 'train', keys[0])['alpha'][1]:.2f} (bottom)", fontsize=10, x=0.01, ha="left")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "prod_12_response_high_windows.png")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
