"""Paper figure: correlation of the penalised maps with the six systematics templates, per window, whole sky.

    python scripts/paper/fig_templates.py

From `template_corr` of reports/nn_sigma8/data/spectra_prod_sky.npz and spectra_prodh_sky.npz (spectra.py --area
sky): per band, C^{mT} / sqrt(C^{mm} C^{TT}) of the map as made (nothing projected out) and one template, pseudo-
spectra on the mask of the whole sky used. Drawn: the mean of that coefficient over the bands with 30 <= l < 310,
one line per template. Grey: one standard deviation of the same mean for two uncorrelated Gaussian fields,
sqrt(sum_b 1 / nu_b) / (number of bands) with nu_b = f_sky sum (2l + 1) modes in band b.

Error bars: delete-one jackknife over NJK regions of equal area on the sky used (k-means of the pixel directions),
of the same mean coefficient computed from the maps and templates at NSIDE 256 (clean_256_prod.npz and
clean_256_prodh.npz of spectra.py --clean-maps 256; pseudo-spectra with healpy on the cover fraction as the mask,
map and templates centred again in every jackknife mask). They are kept in reports/nn_sigma8/data/
template_corr_jk.npz, which is made when it is not there (two to three minutes); the file also holds the mean
coefficient of the NSIDE 256 maps on the full mask, which is printed against the stored one as a check.

Writes templates.pdf and prints the means with their errors, the rms over the same bands, the same two over all
bands, and the fraction of the variance of the map (pixels of NSIDE 1024) that the projection takes out."""
import os

import numpy as np

import common as C
from common import plt

RUN = C.RUNS[1][0]
LMAX = 310
LAB = dict(nhits="number of exposures", rms="noise rms", valid="fraction of valid data", stars="stellar density", ebv="dust reddening", zodi="zodiacal proxy")
COL = [C.BLUE, C.ORANGE, C.GREEN, C.YELLOW, C.PINK, C.VIOLET]
MK = ["o", "s", "^", "D", "v", "P"]
NJK = 40
JKF = os.path.join(C.S8D, "template_corr_jk.npz")


def jackknife(ed, sel, tn, z0):
    """Mean coefficient over the bands `sel` from the NSIDE 256 maps: on the full mask [window, template] and with
    each of NJK regions left out [region, window, template]."""
    import healpy as hp
    from scipy.cluster.vq import kmeans2
    K = [np.load(os.path.join(C.S8D, f"clean_256_{s}.npz")) for s in ("prod", "prodh")]
    ring = lambda x: hp.reorder(np.asarray(x, np.float64), n2r=True)
    w0 = ring(K[0]["cover"])
    nside, lmax = hp.get_nside(w0), int(ed[1:][sel].max()) - 1
    on = np.where(w0 > 0)[0]
    vec = np.array(hp.pix2vec(nside, on)).T
    _, lab = kmeans2(vec, NJK, minit="++", seed=1)
    reg = np.full(w0.size, -1)
    reg[on] = lab
    T = [np.nan_to_num(ring(K[0][f"tmpl_{t}"])) for t in tn]
    X = [np.nan_to_num(ring(K[int(z > 1.0)][f"raw_z{int(round(1000 * z)):04d}_{RUN}"])) for z in z0]
    lo, hi = ed[:-1][sel], ed[1:][sel]

    def coef(w):
        alm = lambda x: hp.map2alm((x - (x * w).sum() / w.sum()) * w, lmax=lmax, iter=0)
        band = lambda a, b: np.array([hp.alm2cl(a, b)[i:j].mean() for i, j in zip(lo, hi)])
        at, ax = [alm(t) for t in T], [alm(x) for x in X]
        tt, xx = [band(a, a) for a in at], [band(a, a) for a in ax]
        return np.array([[(band(a, b) / np.sqrt(xx[i] * tt[k])).mean() for k, b in enumerate(at)] for i, a in enumerate(ax)])

    full = coef(w0)
    jk = np.array([coef(np.where(reg == r, 0.0, w0)) for r in range(NJK)])
    np.savez(JKF, full=full, jk=jk, z0=z0, templates=np.array(tn), njk=NJK, nside=nside, lmax=lmax,
             area_deg2=np.bincount(lab, weights=w0[on]) * hp.nside2pixarea(nside, degrees=True))
    print("wrote", JKF)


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
    if not os.path.exists(JKF):
        jackknife(ed, sel, tn, z0)
    JK = np.load(JKF)
    n = len(JK["jk"])
    err = np.sqrt((n - 1) / n * ((JK["jk"] - JK["jk"].mean(0)) ** 2).sum(0))            # [window, template]

    fig, ax = plt.subplots(figsize=(5.0, 2.9), gridspec_kw=dict(left=0.12, right=0.985, top=0.97, bottom=0.14))
    ax.axhspan(-chance(sel), chance(sel), color="#e4e3de", lw=0, zorder=0)
    ax.axhline(0, color=C.INK2, lw=0.5)
    ax.axvline(1.25, color=C.INK2, lw=0.5, ls=":")
    for k, t in enumerate(tn):
        zs = z0 + 0.012 * (k - 2.5)                                                    # small offsets so that the error bars do not hide each other
        ax.errorbar(zs, mean[:, k], err[:, k], fmt="none", ecolor=COL[k], elinewidth=0.7, zorder=2)
        ax.plot(zs, mean[:, k], MK[k] + "-", ms=3, lw=0.9, color=COL[k], mec="white", mew=0.4, label=LAB.get(t, t), zorder=3)
    ax.set(xlabel=r"window centre $z_0$", ylabel="mean correlation coefficient", xlim=(0, 2.6), ylim=(-0.09, 0.27))
    ax.legend(loc="upper center", ncol=3, fontsize=6.5, handlelength=2.0, columnspacing=1.4)
    C.save(fig, "templates.pdf")

    al = np.ones_like(sel)
    print(f"bands {ed[0]} <= l < {ed[1:][sel].max()}: {int(sel.sum())}; chance level of the mean {chance(sel):.4f}; all bands: {chance(al):.4f}")
    print("z0 | mean coefficient, l < %d: %s | rms over the same bands | mean over all bands | variance taken out, per cent" % (LMAX, " ".join(tn)))
    print(f"jackknife: {n} regions of {JK['area_deg2'].min():.0f} to {JK['area_deg2'].max():.0f} deg2; mean coefficient of the NSIDE {int(JK['nside'])} maps minus the stored "
          f"one: rms {np.sqrt(((JK['full'] - mean) ** 2).mean()):.4f}, largest {np.abs(JK['full'] - mean).max():.4f}; errors {err.min():.4f} to {err.max():.4f}, "
          f"median {np.median(err):.4f}")
    print("jackknife errors of the mean coefficient, l < %d: %s" % (LMAX, " ".join(tn)))
    for i, z in enumerate(z0):
        print(f"  {z:.1f} | " + " ".join(f"{x:.3f}" for x in err[i]) + " | mean / error: " + " ".join(f"{x:+.1f}" for x in mean[i] / err[i]))
    for i, z in enumerate(z0):
        f = lambda v: " ".join(f"{x:+.3f}" for x in v)
        print(f"  {z:.1f} | {f(mean[i])} | {f(np.sqrt((rt[i][:, sel] ** 2).mean(-1)))} | {f(rt[i].mean(-1))} | {100 * vf[i]:.2f}")
    print("largest single-band coefficient, l < %d:" % LMAX)
    for k, t in enumerate(tn):
        i, b = np.unravel_index(np.abs(rt[:, k][:, sel]).argmax(), rt[:, k][:, sel].shape)
        print(f"  {t}: {rt[i, k, b]:+.3f} at z0 = {z0[i]:.1f}, l = {ed[b]} to {ed[b + 1] - 1}")


if __name__ == "__main__":
    main()
