"""Paper figure: the penalised maps against their own DESI targets, spectrum by spectrum (DESI overlap).

    python scripts/paper/fig_rho.py

From reports/nn_sigma8/data/spectra_prod_all_tgt.npz (spectra.py --area all --target 1: auto-spectrum of the map on
the footprint of its target, auto-spectrum of the target without its shot noise, their cross-spectrum, the target
against lensing, covariances), the kernels of sigma8_all.npz and the windows of the targets
(reports/nn_prod/data/target_kernels.npz).

Top row: l x cross-spectrum of map and target (points) and l x the geometric mean of the two auto-spectra times the
overlap factor O of the two redshift kernels (line: white part of the map as fitted with its lensing
cross-spectrum; band: white part between zero and the plateau of the auto-spectrum at l > 900). O = int r W w /
sqrt(int r^2 w int W^2 w), with r the fitted kernel of the map, W the window of the target and w the matter power
per unit redshift; it is 1 for identical kernels.
Bottom row: the ratio of the two (filled), and the auto-spectrum of the target in units of the prediction for a
tracer of unit bias with the window W in the fiducial cosmology (open: the Poisson shot noise of the target,
`nvar` of target_multi.py, subtracted; band: down to the points with the whole plateau of the raw target
auto-spectrum at l > 900 subtracted instead, the largest white part the target can have).
Writes rho.pdf and prints, per window, the weighted means over the bands with k < 0.15 h/Mpc, and sigma_8 from the
target alone (its lensing cross-spectrum and its auto-spectrum)."""
import json
import os

import numpy as np

import common as C
from common import plt

RUN = C.RUNS[1][0]
SHOW = [0.3, 0.5, 0.8, 1.0]
LMAX = 430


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
        nfit = float(np.clip(J["maps"][f"{RUN} {z}"]["data"]["act+planck_noact"]["p"][2], 0.0, npl))
        gm = lambda n, O=O, mm=mm, tt=tt: O * np.sqrt(np.maximum((mm - n) * tt, 0.0))
        rho = mt / gm(nfit)
        # error of the ratio from the Gaussian covariance of the three spectra (diagonal in the bands)
        d = lambda k: np.diag(cv[k])
        ms = mm - nfit
        var = d("mt_mt") / mt ** 2 + 0.25 * d("mm_mm") / ms ** 2 + 0.25 * d("tt_tt") / tt ** 2 - d("mt_mm") / (mt * ms) - d("mt_tt") / (mt * tt) \
            + 0.5 * d("mm_tt") / (ms * tt)
        erho = np.abs(rho) * np.sqrt(np.maximum(var, 0))
        bt2, ebt2 = tt / Ttt, np.sqrt(d("tt_tt")) / Ttt
        tpl = float(S["cl_tt_raw"][iz][leff > 900].min())                    # plateau of the raw target auto-spectrum
        bt2p = (S["cl_tt_raw"][iz] - tpl) / Ttt
        sel = S["edges"][1:] - 1 <= max(0.15 * th.chi_of(z), S["edges"][1] - 1)
        wm = lambda v, e: (float((v[sel] / e[sel] ** 2).sum() / (1 / e[sel] ** 2).sum()), float(1 / np.sqrt((1 / e[sel] ** 2).sum())))
        res[z] = dict(O=O, gm=gm, mt=mt, emt=np.sqrt(d("mt_mt")), rho=rho, erho=erho, rho0=mt / gm(0.0), rho1=mt / gm(npl), bt2=bt2, ebt2=ebt2, sel=sel,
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
        sc = 1.0 / (leff * x["mt"])[sh].max()
        ax.axvspan(leff[0] * 0.8, leff[x["sel"]].max() * 1.08, color="#efeee9", lw=0)
        ax.fill_between(leff[sh], sc * (leff * np.nan_to_num(x["gm"](x["npl"])))[sh], sc * (leff * x["gm"](0.0))[sh], color=C.BLUE, alpha=0.25, lw=0)
        ax.plot(leff[sh], sc * (leff * x["gm"](x["nfit"]))[sh], color=C.BLUE, lw=0.9)
        ax.errorbar(leff[sh], sc * (leff * x["mt"])[sh], sc * (leff * x["emt"])[sh], fmt="o", ms=2, color=C.INK, elinewidth=0.5, lw=0, zorder=4)
        ax.set(xscale="log", xlim=(leff[0] * 0.8, LMAX), ylim=(0, 1.3))
        ax.set_title(f"$z_0={z:.1f}$", pad=2)
        ax = axs[1, k]
        ax.axvspan(leff[0] * 0.8, leff[x["sel"]].max() * 1.08, color="#efeee9", lw=0)
        ax.axhline(1, color=C.INK2, lw=0.6)
        ax.fill_between(leff[sh], x["rho0"][sh], x["rho1"][sh], color=C.BLUE, alpha=0.2, lw=0)
        ax.errorbar(leff[sh], x["rho"][sh], x["erho"][sh], fmt="o", ms=2, color=C.INK, elinewidth=0.5, lw=0, zorder=4)
        ax.fill_between(leff[sh] * 1.04, x["bt2p"][sh], x["bt2"][sh], color=C.ORANGE, alpha=0.2, lw=0)
        ax.errorbar(leff[sh] * 1.04, x["bt2"][sh], x["ebt2"][sh], fmt="s", ms=2, color=C.ORANGE, mfc="white", mew=0.6, elinewidth=0.5, lw=0, zorder=3)
        ax.set(ylim=(0.75, 1.85), xlabel=r"multipole $\ell$")
        ax.set_xticks([50, 100, 200, 400])
        ax.set_xticklabels(["50", "100", "200", "400"])
        ax.minorticks_off()
    axs[0, 0].set_ylabel(r"$\ell\,C_\ell$ (scaled)", labelpad=8)
    axs[1, 0].set_ylabel("ratio")
    h = [plt.Line2D([], [], color=C.INK, marker="o", ms=2.5, lw=0, label=r"map $\times$ target"),
         plt.Line2D([], [], color=C.BLUE, lw=0.9, label=r"$\mathcal{O}\,[(C^{mm}-N)\,C^{tt}]^{1/2}$")]
    axs[0, 0].legend(handles=h, loc="lower left", fontsize=6.3, handlelength=1.5)
    h = [plt.Line2D([], [], color=C.INK, marker="o", ms=2.5, lw=0, label="points / line above"),
         plt.Line2D([], [], color=C.ORANGE, marker="s", ms=2.5, mfc="white", lw=0, label=r"$C^{tt}$ / prediction")]
    axs[1, 2].legend(handles=h, loc="upper right", fontsize=6.3, handlelength=1.2)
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


if __name__ == "__main__":
    main()
