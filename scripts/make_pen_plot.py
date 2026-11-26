"""Off-window penalty: redshift kernels of the penalised runs and the exchange between correlation and
window, locally:

    python scripts/make_pen_plot.py <kernel_fit_<zt>.npz> <bandeval_<zt>_pen.json> <output directory> \
        "wc_nobit_s0=no penalty,wc_pen3_s0=λ = 3,..." [suffix]

The first run of the list is the reference. Writes nn_16_penalty<suffix>.png and, next to the kernel
file, penalty_summary<suffix>.json: per run and area the validation score, the leak values and, from the kernel
times b(z) (BGS Bright bins below z = 0.42, LRG bins above), mean z, rms width and the fractions per
redshift range, with jackknife errors and the paired differences from the reference.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
BLUES = ["#9ec5f0", "#5a9be0", "#2a78d6", "#1a55a3", "#0e3470"]          # one hue, light to dark: weight of the penalty
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "legend.frameon": False, "figure.facecolor": "white",
})
ZSPLIT = 0.42
STATS = ["mean z", "rms width", "fraction z<0.4", "fraction 0.4-0.6", "fraction z>0.6", "fraction z>0.7"]


def jk(x):
    return np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))


def stats(k, z):
    tot = k.sum()
    mz = (k * z).sum() / tot
    return np.array([mz, np.sqrt(max((k * (z - mz) ** 2).sum() / tot, 0)), k[z < 0.4].sum() / tot,
                     k[(z > 0.4) & (z < 0.6)].sum() / tot, k[z > 0.6].sum() / tot, k[z > 0.7].sum() / tot])


def kernel_of(F, name, split):
    """z, kernel times b, its leave-one-cell-out versions [ncell, nbin]; None for a map BGS does not have."""
    cells = np.union1d(F[f"BGS_BRIGHT_{split}_cells"], F[f"LRG_{split}_cells"])
    zs, ks, Js = [], [], []
    for t, sel in (("BGS_BRIGHT", lambda z: z < ZSPLIT), ("LRG", lambda z: z > ZSPLIT)):
        maps = [str(x) for x in F[f"{t}_maps"]]
        if name not in maps:
            continue
        ze = F[f"{t}_z_edges"]
        zc, b, i = 0.5 * (ze[1:] + ze[:-1]), F[f"{t}_bias"], maps.index(name)
        g = F[f"{t}_ok"] & np.isfinite(b) & sel(zc)
        K = F[f"{t}_{split}_K1"][i] * b
        J = np.repeat(K[None], len(cells), 0)          # a cell this tracer does not have: leaving it out changes nothing
        J[np.searchsorted(cells, F[f"{t}_{split}_cells"])] = F[f"{t}_{split}_J1"][:, i] * b
        zs.append(zc[g]), ks.append(K[g]), Js.append(J[:, g])
    return np.concatenate(zs), np.concatenate(ks), np.concatenate(Js, 1)


def main():
    F, E, out = np.load(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
    runs = [x.split("=", 1) for x in sys.argv[4].split(",")]
    suf = sys.argv[5] if len(sys.argv) > 5 else ""
    E = next(iter(E["lmax"].values()))
    col = {runs[0][0]: INK}
    pen = [r for r, _ in runs[1:]]
    col.update({r: BLUES[min(len(BLUES) - 1, i + max(0, len(BLUES) - len(pen)) // 2)] for i, r in enumerate(pen)})
    res = {"off": E.get("off", []), "runs": dict(runs)}
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.0))
    for split, ax in (("val", axs[0, 0]), ("train", axs[0, 1])):
        res[split] = {}
        ref = None
        for r, lab in runs:
            z, k, J = kernel_of(F, r, split)
            s, sj = stats(k, z), np.array([stats(j, z) for j in J])
            d = {"score": E["maps"][r][split]["score"], "leak": E["maps"][r][split].get("leak"), "penalty": E["maps"][r][split].get("pen")}
            d.update({n: [float(a), float(b)] for n, a, b in zip(STATS, s, jk(sj))})
            if ref is None:
                ref = (s, sj)
            else:
                d["minus reference"] = {n: [float(a), float(b)] for n, a, b in zip(STATS, s - ref[0], jk(sj - ref[1]))}
            res[split][r] = d
            kn, e = k / k.sum(), jk(J / k.sum())
            for a in ([ax, axs[1, 0]] if split == "val" else [ax]):
                a.errorbar(z, kn, e if r in (runs[0][0], runs[1][0]) else None, color=col[r], marker="o", ms=3, lw=1.3, elinewidth=0.8,
                           capsize=1.2, label=lab, zorder=3 if r == runs[0][0] else 4)
        z, k, _ = kernel_of(F, "target", split)                      # the target against the LRG windows only
        for a in ([ax, axs[1, 0]] if split == "val" else [ax]):
            a.plot(z, k / k.sum(), color=INK2, lw=1.0, ls=(0, (4, 2)), label="target (LRG bins)", zorder=2)
            a.axhline(0, color=INK2, lw=0.6)
            a.set_xlabel("redshift")
        ax.set_title(f"{'validation' if split == 'val' else 'training'} area: kernel times b(z)")
        ax.set_ylabel("kernel per bin of 0.02 in z (sum = 1)")
        ax.legend(fontsize=8, loc="upper right")
    axs[1, 0].set_xlim(0.56, 1.1)
    axs[1, 0].set_ylim(-0.012, 0.045)
    axs[1, 0].set_title("validation area, the high-redshift side enlarged")
    axs[1, 0].set_ylabel("kernel per bin of 0.02 in z")
    ax = axs[1, 1]
    for key, mk, fc in (("fraction 0.4-0.6", "o", None), ("fraction z>0.7", "s", "white")):
        for r, lab in runs:
            d = res["val"][r]
            ax.errorbar(d["score"], d[key][0], d[key][1], color=col[r], marker=mk, ms=6, mfc=fc or col[r], lw=0, elinewidth=1.0, capsize=2, zorder=4)
    order = sorted(runs, key=lambda x: res["val"][x[0]]["score"])        # names in the empty middle, staggered, with a leader line
    for i, (r, lab) in enumerate(order):
        d = res["val"][r]
        ax.annotate(lab, (d["score"], d["fraction 0.4-0.6"][0] - d["fraction 0.4-0.6"][1] - 0.01), xytext=(d["score"], 0.66 - 0.07 * (i % 3)),
                    ha="center", va="top", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8))
    ax.plot([], [], color=INK2, marker="o", lw=0, label="fraction of the kernel at 0.4 < z < 0.6")
    ax.plot([], [], color=INK2, marker="s", mfc="white", lw=0, label="fraction at z > 0.7")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel("validation score (weighted band correlation with the target)")
    ax.set_ylabel("fraction of the kernel times b(z), validation area")
    ax.set_title("what the penalty costs and what it buys")
    ax.legend(fontsize=8, loc=(0.03, 0.2))
    fig.suptitle("Off-window penalty at z = 0.5 (LRG): kernel against Gaussian DESI windows (σ = 0.01), BGS Bright below z = 0.42 and LRG above; "
                 "errors: jackknife over cells", fontsize=9.5, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"nn_16_penalty{suf}.png"), bbox_inches="tight")
    json.dump(res, open(os.path.join(os.path.dirname(sys.argv[1]), f"penalty_summary{suf}.json"), "w"), indent=1)
    for split in ("val", "train"):
        for r, lab in runs:
            d = res[split][r]
            print(f"{split:5s} {lab:14s} score {d['score']:.4f}  " + "  ".join(f"{d[n][0]:.3f}±{d[n][1]:.3f}" for n in STATS))
            if "minus reference" in d:
                print(" " * 20 + "minus reference      " + "  ".join(f"{d['minus reference'][n][0]:+.3f}±{d['minus reference'][n][1]:.3f}" for n in STATS))
    print(f"wrote nn_16_penalty{suf}.png and penalty_summary{suf}.json")


if __name__ == "__main__":
    main()
