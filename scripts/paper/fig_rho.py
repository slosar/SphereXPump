"""Paper figure: the penalised maps against their own DESI targets, spectrum by spectrum (DESI overlap).

    python scripts/paper/fig_rho.py

From reports/nn_sigma8/data/spectra_prod_all_tgt.npz (spectra.py --area all --target 1: auto-spectrum of the map on
the footprint of its target, raw auto-spectrum of the target, their cross-spectrum, the target against lensing,
covariances), the kernels of sigma8_all.npz and the windows of the targets (reports/nn_prod/data/target_kernels.npz).

Each of the three spectra has a white part of its own (map: noise and the shot noise of its sources; target: shot
noise of the galaxies; cross: the sources the two share). Each is taken from its own spectrum: the lowest band
power at l > 900.
Top row: l x (cross-spectrum of map and target minus its white part) (points) and l x O x the geometric mean of
the two auto-spectra, each minus its white part (line). O = int r W w / sqrt(int r^2 w int W^2 w) is the overlap
factor of the two redshift kernels, with r the fitted kernel of the map, W the window of the target and w the
matter power per unit redshift; it is 1 for identical kernels.
Bottom row: the ratio of points to line (filled) and the same ratio with no white part removed from any of the
three spectra (open).
Writes rho.pdf and prints, per window, the weighted means over the bands with k < 0.15 h/Mpc, also for the earlier
choice of the white parts (map: fitted with the lensing cross-spectrum; target: Poisson shot noise `nvar` of
target_multi.py; cross: none). Printed and not drawn: the auto-spectrum of the target in units of the prediction
for a tracer of unit bias with the window W in the fiducial cosmology, with the Poisson shot noise subtracted and
with the plateau subtracted, and sigma_8 from the target alone (its lensing cross-spectrum and its auto-spectrum)."""
import json
import os

import numpy as np

import common as C
from common import plt

RUN = C.RUNS[1][0]
SHOW = [0.3, 0.5, 0.8, 1.0]
LMAX = 640


def main():
    from spherexpump.nn import sigma8 as S8
    th = S8.Theory()
    S = np.load(os.path.join(C.S8D, "spectra_prod_all_tgt.npz"))
    A, J = np.load(os.path.join(C.S8D, "sigma8_all.npz")), json.load(open(os.path.join(C.S8D, "sigma8_all.json")))
    TK = np.load(os.path.join(C.ROOT, "reports", "nn_prod", "data", "target_kernels.npz"))
    leff, z0s = S["leff"], [round(float(z), 3) for z in S["z0"]]
    ir = [str(x) for x in S["runs"]].index(RUN)
    w = th.w(leff)
    res = {}
    for iz, z in enumerate(z0s):
        i = int(np.argmin(np.abs(TK["z0"] - z)))
        W = np.interp(th.z, TK["zc"], TK["W"][i], left=0, right=0)
        W /= W.sum() * th.dz
        r = A[f"r_{RUN}_{z}"]
        Ttt, Tmm, Tmt = ((w * x).sum(1) * th.dz for x in (W * W, r * r, r * W))
        Tkt = {c: (w * th.wcmb[None] * W).sum(1) * th.dz for c in ("act", "planck_noact")}
        O = Tmt / np.sqrt(Tmm * Ttt)
        mm, tt, mt = S["cl_mm_tfoot"][ir, iz], S["cl_tt"][iz], S["cl_mt"][ir, iz]
        cv = {k: S[f"tcov_{k}"][ir, iz].astype(float) for k in ("mt_mt", "mm_mm", "tt_tt", "mt_mm", "mt_tt", "mm_tt")}
        npl = float(mm[leff > 900].min())
        tpl = float(S["cl_tt_raw"][iz][leff > 900].min())                    # plateau of the raw target auto-spectrum
        nfit = float(np.clip(J["maps"][f"{RUN} {z}"]["data"]["act+planck_noact"]["p"][2], 0.0, npl))
        gm = lambda n, O=O, mm=mm, tt=tt: O * np.sqrt(np.maximum((mm - n) * tt, 0.0))
        rho = mt / gm(nfit)
        sel = S["edges"][1:] - 1 <= max(0.15 * th.chi_of(z), S["edges"][1] - 1)
        wm = lambda v, e: (float((v[sel] / e[sel] ** 2).sum() / (1 / e[sel] ** 2).sum()), float(1 / np.sqrt((1 / e[sel] ** 2).sum())))
        # error of the ratio from the Gaussian covariance of the three spectra (diagonal in the bands)
        d = lambda k: np.diag(cv[k])
        ms = mm - nfit
        var = d("mt_mt") / mt ** 2 + 0.25 * d("mm_mm") / ms ** 2 + 0.25 * d("tt_tt") / tt ** 2 - d("mt_mm") / (mt * ms) - d("mt_tt") / (mt * tt) \
            + 0.5 * d("mm_tt") / (ms * tt)
        erho = np.abs(rho) * np.sqrt(np.maximum(var, 0))
        bt2, ebt2 = tt / Ttt, np.sqrt(d("tt_tt")) / Ttt
        bt2p = (S["cl_tt_raw"][iz] - tpl) / Ttt
        # every spectrum minus its own white part (lowest band power at l > 900)
        ttr = S["cl_tt_raw"][iz]
        nx = float(mt[leff > 900].min())
        mtc, mmc, ttc = mt - nx, mm - npl, ttr - tpl
        gmw = O * np.sqrt(np.maximum(mmc * ttc, 0.0))
        rw = mtc / gmw
        varw = d("mt_mt") / mtc ** 2 + 0.25 * d("mm_mm") / mmc ** 2 + 0.25 * d("tt_tt") / ttc ** 2 - d("mt_mm") / (mtc * mmc) - d("mt_tt") / (mtc * ttc) \
            + 0.5 * d("mm_tt") / (mmc * ttc)
        erw = np.abs(rw) * np.sqrt(np.maximum(varw, 0))
        rraw = mt / (O * np.sqrt(mm * ttr))
        res[z] = dict(O=O, gm=gm, mt=mt, emt=np.sqrt(d("mt_mt")), rho=rho, erho=erho, mtc=mtc, gmw=gmw, rw=rw, erw=erw, rraw=rraw, mean_rw=wm(rw, erw),
                      mean_rraw=wm(rraw, erw), white=(npl, tpl, nx), wfrac=np.array([(npl / mm)[sel][[0, -1]], (tpl / ttr)[sel][[0, -1]], (nx / mt)[sel][[0, -1]]]),
                      rw_at=float(np.interp(600.0, leff, rw)), rho0=mt / gm(0.0), rho1=mt / gm(npl), bt2=bt2, ebt2=ebt2, sel=sel,
                      mean_rho=wm(rho, erho), mean_rho0=wm(mt / gm(0.0), erho), mean_rho1=wm(mt / gm(npl), erho), mean_bt2=wm(bt2, ebt2), npl=npl, nfit=nfit,
                      bt2p=bt2p, mean_bt2p=wm(bt2p, ebt2), pois=float(S["n_tt"][iz].mean() / tpl), nfrac=(S["n_tt"][iz] / tt)[sel][[0, -1]])
        if "cl_kt_act" in S.files:                                           # sigma_8 from the target alone
            num = den = 0.0
            for c in ("act", "planck_noact"):
                y, cov, t = S[f"cl_kt_{c}"][iz][sel], S[f"cov_kt_{c}"][iz][np.ix_(sel, sel)].astype(float), Tkt[c][sel]
                ic = np.linalg.inv(cov)
                num, den = num + t @ ic @ y, den + t @ ic @ t
            a_k, e_k = num / den, 1 / np.sqrt(den)
            b2, eb2 = res[z]["mean_bt2"]
            res[z]["s8_target"] = (th.sigma8 * a_k / np.sqrt(b2), th.sigma8 * a_k / np.sqrt(b2) * np.hypot(e_k / a_k, 0.5 * eb2 / b2), a_k, e_k)
            res[z]["s8_target_p"] = th.sigma8 * a_k / np.sqrt(res[z]["mean_bt2p"][0])

    fig, axs = plt.subplots(2, len(SHOW), figsize=(C.WIDTH, 3.6), sharex=True,
                            gridspec_kw=dict(left=0.085, right=0.995, top=0.94, bottom=0.12, wspace=0.28, hspace=0.1, height_ratios=[1.0, 0.9]))
    for k, z in enumerate(SHOW):
        x, sh = res[z], leff < LMAX
        ax = axs[0, k]
        sc = 1.0 / (leff * x["mtc"])[sh].max()
        ax.axvspan(leff[0] * 0.8, leff[x["sel"]].max() * 1.08, color="#efeee9", lw=0)
        ax.plot(leff[sh], sc * (leff * x["gmw"])[sh], color=C.BLUE, lw=0.9)
        ax.errorbar(leff[sh], sc * (leff * x["mtc"])[sh], sc * (leff * x["emt"])[sh], fmt="o", ms=2, color=C.INK, elinewidth=0.5, lw=0, zorder=4)
        ax.set(xscale="log", xlim=(leff[0] * 0.8, LMAX), ylim=(0, 1.3))
        ax.set_title(f"$z_0={z:.1f}$", pad=2)
        ax = axs[1, k]
        ax.axvspan(leff[0] * 0.8, leff[x["sel"]].max() * 1.08, color="#efeee9", lw=0)
        ax.axhline(1, color=C.INK2, lw=0.6)
        ax.plot(leff[sh], x["rraw"][sh], "s", ms=2, color=C.INK2, mfc="white", mew=0.5, zorder=3)
        ax.errorbar(leff[sh], x["rw"][sh], x["erw"][sh], fmt="o", ms=2, color=C.INK, elinewidth=0.5, lw=0, zorder=4)
        ax.set(ylim=(0.35, 1.45), xlabel=r"multipole $\ell$")
        ax.set_xticks([50, 100, 200, 400])
        ax.set_xticklabels(["50", "100", "200", "400"])
        ax.minorticks_off()
    axs[0, 0].set_ylabel(r"$\ell\,C_\ell$ (scaled)", labelpad=8)
    axs[1, 0].set_ylabel("cross / geometric mean")
    h = [plt.Line2D([], [], color=C.INK, marker="o", ms=2.5, lw=0, label="cross-spectrum"),
         plt.Line2D([], [], color=C.BLUE, lw=0.9, label=r"geom. mean $\times\,\mathcal{O}$")]
    axs[0, 3].legend(handles=h, loc="lower left", fontsize=6.0, handlelength=1.0, borderaxespad=0.2)
    h = [plt.Line2D([], [], color=C.INK, marker="o", ms=2.5, lw=0, label="white parts removed"),
         plt.Line2D([], [], color=C.INK2, marker="s", ms=2.5, mfc="white", mew=0.5, lw=0, label="nothing removed")]
    axs[1, 0].legend(handles=h, loc="lower left", fontsize=6.3, handlelength=1.2)
    C.save(fig, "rho.pdf")
    print("z0 | overlap O (first band) | N fitted / plateau | cross / geometric mean, k < 0.15: N fitted, N = 0, N = plateau | target auto / unit-bias prediction"
          + (" | sigma_8 from the target alone, lensing amplitude" if "s8_target" in res[z0s[0]] else "")
          + " || Poisson noise of the target / plateau of its raw auto-spectrum | Poisson noise / signal, first and last band | target auto / prediction with the "
            "plateau subtracted | sigma_8 from the target alone with it")
    for z in z0s:
        x = res[z]
        print(f"  {z:.1f}  {x['O'][0]:.3f}  {x['nfit'] / x['npl']:.2f}  {x['mean_rho'][0]:.3f} ± {x['mean_rho'][1]:.3f}  {x['mean_rho0'][0]:.3f}  {x['mean_rho1'][0]:.3f}  "
              f"{x['mean_bt2'][0]:.3f} ± {x['mean_bt2'][1]:.3f}" + (f"  {x['s8_target'][0]:.3f} ± {x['s8_target'][1]:.3f}  {x['s8_target'][2]:.3f} ± {x['s8_target'][3]:.3f}" if "s8_target" in x else "")
              + f"  ||  {x['pois']:.2f}  {x['nfrac'][0]:.2f} {x['nfrac'][1]:.2f}  {x['mean_bt2p'][0]:.3f}" + (f"  {x['s8_target_p']:.3f}" if "s8_target_p" in x else ""))

    print("every spectrum minus its own white part (lowest band power at l > 900)")
    print("z0 | bands, to l | cross / geometric mean, k < 0.15 | the same with nothing removed | at l = 600 | white part of the cross / geometric mean of the white parts "
          "of the autos | plateau of the target / its Poisson noise | white / total in the first and last band: map, target, cross")
    for z in z0s:
        x = res[z]
        nm, nt, nx = x["white"]
        print(f"  {z:.1f}  {int(x['sel'].sum()):2d} {leff[x['sel']].max():4.0f}  {x['mean_rw'][0]:.3f} ± {x['mean_rw'][1]:.3f}  {x['mean_rraw'][0]:.3f}  {x['rw_at']:.2f}  "
              f"{nx / np.sqrt(nm * nt):.2f}  {1 / x['pois']:.2f}  " + "  ".join(f"{a:.2f} {b:.2f}" for a, b in x["wfrac"]))


if __name__ == "__main__":
    main()
