"""Paper figure: score of every window and its leak into the other windows.

    python scripts/paper/fig_scores.py

From reports/nn_prod/data/bandeval_h/summary.json (scripts/make_prod_plot.py on the bandeval files of the set
`prodh`). Left: correlation coefficient with the DESI target on the validation area (lines with points) and on the
training area (thin dashed). Right: rms over the far windows of the correlation of the map with the part of their
targets that is orthogonal to its own target (validation area). Writes scores.pdf."""
import json
import os

import numpy as np

import common as C
from common import plt


def main():
    S = json.load(open(os.path.join(C.ROOT, "reports", "nn_prod", "data", "bandeval_h", "summary.json")))
    zs = sorted(S, key=float)
    z = np.array([float(x) for x in zs])
    fig, ax = plt.subplots(1, 2, figsize=(C.WIDTH, 2.45), gridspec_kw=dict(left=0.075, right=0.995, top=0.97, bottom=0.165, wspace=0.24))
    for k, ((r, lab), col) in enumerate(zip(C.RUNS, (C.BLUE, C.ORANGE))):
        val, tr = (np.array([S[x]["runs"][r][s]["score"] for x in zs]) for s in ("val", "train"))
        leak, lmax = (np.array([S[x]["runs"][r]["val"][q] for x in zs]) for q in ("leak_rms_far", "leak_max_far"))
        ax[0].plot(z, tr, color=col, lw=0.7, ls=(0, (3, 2)), zorder=2)
        ax[0].plot(z, val, "o-", color=col, ms=3, mfc="white", mew=0.8, label=lab, zorder=3 + k)
        ax[1].plot(z, leak, "o-", color=col, ms=3, mfc="white", mew=0.8, label=lab, zorder=3 + k)
        print(r, "validation", val.round(3).tolist(), "training", tr.round(3).tolist(), "leak", leak.round(3).tolist(), "largest", lmax.round(3).tolist())
    ax[0].plot([], [], color=C.INK2, lw=0.7, ls=(0, (3, 2)), label="training area")
    ax[0].set(xlabel=r"window centre $z_0$", ylabel="correlation with the target", ylim=(0, 1), xlim=(0, 2.6))
    ax[1].set(xlabel=r"window centre $z_0$", ylabel="rms leak into the far windows", xlim=(0, 2.6))
    ax[1].set_ylim(0, None)
    ax[0].legend(loc="upper right")
    C.save(fig, "scores.pdf")


if __name__ == "__main__":
    main()
