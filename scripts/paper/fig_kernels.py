"""Paper figures of the redshift kernels (response of the maps to matter per unit redshift):

    python scripts/paper/fig_kernels.py

Needs reports/nn_prod/data/xkern_h/response_all.json and response_{train,val,test}_a.json (+ _jk.npz), made by
    python -m spherexpump.nn.response reports/nn_prod/data/xkern_h --splits all
    python -m spherexpump.nn.response reports/nn_prod/data/xkern_h --splits train,val,test --alpha=-1.523,0.123 --suffix _a
(the xkernel_fit files are on NERSC project storage, see docs/NN_STATE.md).

kernels.pdf        all thirteen windows, without and with the penalty. z0 <= 1: all three areas of the DESI overlap;
                   z0 = 1.5, 2.0, 2.5: validation and held-out areas combined. Each panel is scaled so that the target
                   window fitted to the map without penalty has height 1.
kernels_areas.pdf  penalised maps: training and validation areas combined against the held-out area, both divided
                   by the height fitted on training + validation."""
import numpy as np

import common as C
from common import plt


def layout(own_y=False):
    """Ten narrow panels in two rows and three wide ones below; own_y: room for the tick labels of every panel."""
    fig = plt.figure(figsize=(C.WIDTH, 5.0))
    n = 60
    gs = fig.add_gridspec(3, n, left=0.045 if own_y else 0.075, right=0.995, top=0.985, bottom=0.115, hspace=0.42, wspace=0.0)
    a, b = (4, 2) if own_y else (2, 2)                                         # columns left free before a narrow and a wide panel
    axs = [fig.add_subplot(gs[r, 12 * c + a:12 * c + 12]) for r in range(2) for c in range(5)]
    axs += [fig.add_subplot(gs[2, 20 * c + (a if own_y else b):20 * c + 20 - (0 if own_y else 0)]) for c in range(3)]
    return fig, axs


def frame(ax, x, i):
    z0 = x["z0"]
    ax.axhline(0, color=C.INK2, lw=0.5, zorder=1)
    zf = np.linspace(0, 3.6, 600)
    ax.plot(zf, C.target(x, zf), color=C.INK, lw=0.8, ls=(0, (1, 1.2)), zorder=2)
    if z0 <= 1.0:
        ax.set_xlim(max(0.0, z0 - 0.45), z0 + 0.95)
    else:
        ax.set_xlim(0, 3.4)
    ax.text(0.97, 0.95, f"$z_0={z0:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
    ax.tick_params(pad=1.5)
    if i not in (0, 5, 10):
        ax.set_yticklabels([])


def main():
    # ---- both maps
    fig, axs = layout()
    for i, z0 in enumerate(C.NARROW + C.BROAD):
        key, ax = f"{z0:.1f}", axs[i]
        X = [C.response("all", key, r) if z0 <= 1.0 else C.combine(C.response("val", key, r, "_a"), C.response("test", key, r, "_a")) for r, _ in C.RUNS]
        A = C.height(X[0])
        frame(ax, X[0], i)
        for k, (x, col) in enumerate(zip(X, (C.BLUE, C.ORANGE))):
            ax.plot(x["z"], x["d"] / A, color=col, lw=0.6, ls=(0, (3, 2)), alpha=0.8, zorder=3)
            ax.errorbar(x["z"], x["R"] / A, x["err"] / A, color=col, marker="o", ms=1.9, mfc="white", mew=0.6, lw=0.9, elinewidth=0.5, zorder=4 + k)
        ax.set_ylim(-0.3, 1.45)
    h = [plt.Line2D([], [], color=c, lw=1.0, marker="o", ms=2.5, mfc="white", label=lab) for c, (_, lab) in zip((C.BLUE, C.ORANGE), C.RUNS)]
    h += [plt.Line2D([], [], color=C.INK2, lw=0.6, ls=(0, (3, 2)), label="before the magnification correction"),
          plt.Line2D([], [], color=C.INK, lw=0.8, ls=(0, (1, 1.2)), label="target window")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.53, 0.0), handlelength=2.2, columnspacing=1.4)
    fig.text(0.53, 0.062, "redshift", ha="center")
    fig.text(0.012, 0.55, "kernel (response to matter per unit redshift, scaled)", rotation=90, va="center")
    C.save(fig, "kernels.pdf")

    # ---- penalised maps, area by area
    fig, axs = layout()
    run = C.RUNS[1][0]
    rows = []
    for i, z0 in enumerate(C.NARROW + C.BROAD):
        key, ax = f"{z0:.1f}", axs[i]
        tv = C.combine(C.response("train", key, run, "_a"), C.response("val", key, run, "_a"))
        te = C.response("test", key, run, "_a")
        A = C.height(tv)
        frame(ax, tv, i)
        for k, (x, col) in enumerate(((tv, C.BLUE), (te, C.ORANGE))):
            ax.errorbar(x["z"] + (k - 0.5) * 0.008, x["R"] / A, x["err"] / A, color=col, marker="o", ms=1.9, mfc="white", mew=0.6, lw=0.9, elinewidth=0.5, zorder=5 - k)
        ax.set_ylim(-0.35, 1.9 if z0 > 1.0 else 1.6)
        sg = np.hypot(tv["sig"], C.SIGW)
        near = np.abs(tv["z"] - z0) < max(0.5, 4 * sg)
        mz = lambda x: float((x["R"][near] * x["z"][near]).sum() / x["R"][near].sum())
        rows.append((z0, C.height(te) / A, mz(tv), mz(te)))
    h = [plt.Line2D([], [], color=c, lw=1.0, marker="o", ms=2.5, mfc="white", label=lab)
         for c, lab in ((C.BLUE, "training and validation areas"), (C.ORANGE, "held-out area"))]
    h += [plt.Line2D([], [], color=C.INK, lw=0.8, ls=(0, (1, 1.2)), label="target window")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.53, 0.0), handlelength=2.2, columnspacing=1.4)
    fig.text(0.53, 0.062, "redshift", ha="center")
    fig.text(0.012, 0.55, "kernel of the penalised maps (scaled)", rotation=90, va="center")
    C.save(fig, "kernels_areas.pdf")
    print("z0 | fitted height held-out / (training + validation) | mean z training + validation, held-out")
    for r in rows:
        print(f"  {r[0]:.1f}  {r[1]:.3f}  {r[2]:.3f}  {r[3]:.3f}")


if __name__ == "__main__":
    main()
