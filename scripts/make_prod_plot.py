"""Production runs, without and with the off-window penalty: validation score per window and the leak of
every map into the other windows, locally:

    python scripts/make_prod_plot.py <directory with bandeval_<ztag>_prod.json> <output directory> \
        [lam0_s0=no penalty,lam3ft_s0=penalty λ = 3]

Writes prod_01_scores.png, prod_02_leak.png and summary.json (next to the bandeval files). The first run of the
list is the reference. Nothing here uses the test area.
"""
import glob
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
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.8, "legend.frameon": False, "figure.facecolor": "white",
})
DZMIN = 0.2          # windows closer than this are not in the penalty


def zof(name):
    return int(name[1:5]) / 1000.0


def load(d, runs):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "bandeval_z*_prod.json"))):
        J = json.load(open(f))
        res = next(iter(J["lmax"].values()))
        z0 = J["info"]["z0"]
        zo = np.array([zof(o) for o in res["off"]])
        w = {"z0": z0, "lmax": J["info"]["lmax"], "sigma_z": J["info"]["sigma_z"], "z_off": zo.tolist(), "runs": {}}
        for r in runs:
            if r not in res["maps"]:
                continue
            m = res["maps"][r]
            far = np.abs(zo - z0) > DZMIN - 1e-9
            w["runs"][r] = {s: {"score": m[s]["score"], "leak": m[s]["leak"],
                                "leak_rms_far": float(np.sqrt(np.mean(np.array(m[s]["leak"])[far] ** 2))),
                                "leak_max_far": float(np.abs(np.array(m[s]["leak"])[far]).max())} for s in ("train", "val")}
        out[f"{z0:.1f}"] = w
    return out


def main():
    d, outdir = sys.argv[1], sys.argv[2]
    pairs = [x.split("=", 1) for x in (sys.argv[3] if len(sys.argv) > 3 else "lam0_s0=no penalty,lam3ft_s0=penalty λ = 3").split(",")]
    runs, label = [p[0] for p in pairs], dict(pairs)
    S = load(d, runs)
    json.dump(S, open(os.path.join(d, "summary.json"), "w"), indent=1)
    os.makedirs(outdir, exist_ok=True)
    zs = sorted(S, key=float)

    # ---- scores and the leak into the far windows
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4), constrained_layout=True)
    for k, r in enumerate(runs):
        zz = [float(z) for z in zs if r in S[z]["runs"]]
        ax[0].plot(zz, [S[z]["runs"][r]["val"]["score"] for z in zs if r in S[z]["runs"]], "o-", color=SER[k], ms=4, label=label[r])
        ax[2].plot(zz, [S[z]["runs"][r]["val"]["leak_rms_far"] for z in zs if r in S[z]["runs"]], "o-", color=SER[k], ms=4, label=label[r])
    both = [z for z in zs if all(r in S[z]["runs"] for r in runs[:2])]
    if len(runs) > 1 and both:
        rel = [S[z]["runs"][runs[1]]["val"]["score"] / S[z]["runs"][runs[0]]["val"]["score"] - 1 for z in both]
        ax[1].plot([float(z) for z in both], 100 * np.array(rel), "o-", color=SER[1], ms=4)
        ax[1].axhline(0, color=INK2, lw=0.8)
    ax[0].set(xlabel="window centre z0", ylabel="correlation with the target", title="Validation score", ylim=(0, 1))
    ax[1].set(xlabel="window centre z0", ylabel="per cent", title=f"Change of the score, {label[runs[-1]] if len(runs) > 1 else ''}")
    ax[2].set(xlabel="window centre z0", ylabel="rms over the windows with |Δz| ≥ 0.2", title="Leak into the other windows (validation)")
    ax[2].set_ylim(0, None)
    ax[0].legend(loc="upper right")
    fig.savefig(os.path.join(outdir, "prod_01_scores.png"))
    plt.close(fig)

    # ---- leak profile of every window
    ncol = 5
    nrow = int(np.ceil(len(zs) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(12.5, 2.3 * nrow + 0.4), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for ax in axs.ravel()[len(zs):]:
        ax.set_visible(False)
    for i, z in enumerate(zs):
        ax, w = axs.ravel()[i], S[z]
        ax.axvspan(w["z0"] - DZMIN + 0.05, w["z0"] + DZMIN - 0.05, color="#efeee9", lw=0)     # the windows at exactly DZMIN are in the penalty
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(w["z0"], color=INK2, lw=0.8, ls=":")
        for k, r in enumerate(runs):
            if r in w["runs"]:
                ax.plot(w["z_off"], w["runs"][r]["val"]["leak"], "o-", color=SER[k], ms=3, lw=1.4, label=label[r])
        ax.set_title(f"z0 = {z}", loc="left")
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel("centre of the other window")
    for ax in axs[:, 0]:
        ax.set_ylabel("leak")
    fig.suptitle("Correlation of each map with the part of the other windows' targets that is orthogonal to its own target "
                 "(validation; grey: not in the penalty)", fontsize=9.5, x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "prod_02_leak.png"))
    plt.close(fig)

    print("window  " + "  ".join(f"{label[r]:>22s}" for r in runs) + "   (validation score, rms leak into windows with |dz| >= 0.2)")
    for z in zs:
        print(f"{z:>6s}  " + "  ".join(f"{S[z]['runs'][r]['val']['score']:14.4f} {S[z]['runs'][r]['val']['leak_rms_far']:7.4f}" if r in S[z]["runs"] else " " * 22
                                       for r in runs))


if __name__ == "__main__":
    main()
