"""Paper figure: correlation of the penalised maps with the six systematics templates, per window, whole sky.

    python scripts/paper/fig_templates.py

From `template_corr` of reports/nn_sigma8/data/spectra_prod_sky.npz and spectra_prodh_sky.npz (spectra.py --area
sky): per band, C^{mT} / sqrt(C^{mm} C^{TT}) of the map as made (nothing projected out) and one template, pseudo-
spectra on the mask of the whole sky used. Drawn: the mean of that coefficient over the bands with 30 <= l < 310,
one line per template. Grey: one standard deviation of the same mean for two uncorrelated Gaussian fields,
sqrt(sum_b 1 / nu_b) / (number of bands) with nu_b = f_sky sum (2l + 1) modes in band b. Writes templates.pdf and
prints the means, the rms over the same bands, the same two over all bands, and the fraction of the variance of the
map (pixels of NSIDE 1024) that the projection takes out."""
import os

import numpy as np

import common as C
from common import plt

RUN = C.RUNS[1][0]
LMAX = 310
LAB = dict(nhits="number of exposures", rms="noise rms", valid="fraction of valid data", stars="stellar density", ebv="dust reddening", zodi="zodiacal proxy")
COL = [C.BLUE, C.ORANGE, C.GREEN, C.YELLOW, C.PINK, C.VIOLET]
MK = ["o", "s", "^", "D", "v", "P"]


def main():
    F = [np.load(os.path.join(C.S8D, f"spectra_{s}_sky.npz")) for s in ("prod", "prodh")]
    ir = [str(x) for x in F[0]["runs"]].index(RUN)
    tn, ed, leff = [str(x) for x in F[0]["templates"]], F[0]["edges"], F[0]["leff"]
    z0 = np.r_[F[0]["z0"], F[1]["z0"]]
    rt = np.concatenate([f["template_corr"][ir] for f in F], 0)                    # [window, template, band]
    vf = np.r_[F[0]["varfrac_all"][ir], F[1]["varfrac_all"][ir]]
    nu = F[0]["fsky"][0] * np.array([sum(2 * l + 1 for l in range(ed[i], ed[i + 1])) for i in range(len(ed) - 1)])
    sel = ed[1:] <= LMAX
    chance = lambda s: float(np.sqrt((1 / nu[s]).sum()) / s.sum())
    mean = rt[:, :, sel].mean(-1)

    fig, ax = plt.subplots(figsize=(5.0, 2.9), gridspec_kw=dict(left=0.12, right=0.985, top=0.97, bottom=0.14))
    ax.axhspan(-chance(sel), chance(sel), color="#e4e3de", lw=0, zorder=0)
    ax.axhline(0, color=C.INK2, lw=0.5)
    ax.axvline(1.25, color=C.INK2, lw=0.5, ls=":")
    for k, t in enumerate(tn):
        ax.plot(z0, mean[:, k], MK[k] + "-", ms=3, lw=0.9, color=COL[k], mec="white", mew=0.4, label=LAB.get(t, t), zorder=3)
    ax.set(xlabel=r"window centre $z_0$", ylabel="mean correlation coefficient", xlim=(0, 2.6), ylim=(-0.09, 0.27))
    ax.legend(loc="upper center", ncol=3, fontsize=6.5, handlelength=2.0, columnspacing=1.4)
    C.save(fig, "templates.pdf")

    al = np.ones_like(sel)
    print(f"bands {ed[0]} <= l < {ed[1:][sel].max()}: {int(sel.sum())}; chance level of the mean {chance(sel):.4f}; all bands: {chance(al):.4f}")
    print("z0 | mean coefficient, l < %d: %s | rms over the same bands | mean over all bands | variance taken out, per cent" % (LMAX, " ".join(tn)))
    for i, z in enumerate(z0):
        f = lambda v: " ".join(f"{x:+.3f}" for x in v)
        print(f"  {z:.1f} | {f(mean[i])} | {f(np.sqrt((rt[i][:, sel] ** 2).mean(-1)))} | {f(rt[i].mean(-1))} | {100 * vf[i]:.2f}")
    print("largest single-band coefficient, l < %d:" % LMAX)
    for k, t in enumerate(tn):
        i, b = np.unravel_index(np.abs(rt[:, k][:, sel]).argmax(), rt[:, k][:, sel].shape)
        print(f"  {t}: {rt[i, k, b]:+.3f} at z0 = {z0[i]:.1f}, l = {ed[b]} to {ed[b + 1] - 1}")


if __name__ == "__main__":
    main()
