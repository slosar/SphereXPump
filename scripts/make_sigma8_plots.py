"""Figures of the sigma_8 measurement (spherexpump/nn/sigma8.py), locally:

    python scripts/make_sigma8_plots.py <spectra_<set>.npz> <directory with sigma8<tag>.json / .npz> <output directory> [tag] [other tag]

Per run of the spectra file (suffix _<run>):
  s8_01_response   the response model of every window through the grid data
  s8_02_auto       auto-spectra with the fit (signal + white noise)
  s8_03_lensing    cross-spectra with ACT DR6 and Planck PR4 lensing with the fit
  s8_04_cross      cross-spectra of every pair of maps against the prediction from the auto-spectra and the responses
and for all runs together:
  s8_05_sigma8     sigma_8 per window (with `other tag`: the second variant of the fit next to the first)
  s8_06_crossamp   amplitude of the measured cross-spectra in units of the prediction, and the correlation coefficients
  s8_07_templates  correlation of the maps with the systematics templates and what the deprojection changes
  s8_08_routes     sigma_8 with the normalisation of the response from the auto-spectrum and from DESI
  s8_09_corr       correlation of sigma_8 between windows, from the spectra alone and with the response
Nothing here uses the test area."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SER = ["#2a78d6", "#eb6834", "#1baf7a", "#f2a600", "#ee7fac", "#6a4ce2"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.4, "legend.frameon": False, "figure.facecolor": "white",
})
RUNLAB = {"lam0ft_s0": "no penalty", "lam3ft_s0": "penalty λ = 3", "lam0ft2_s0": "no penalty, refined", "lam3ft2_s0": "penalty λ = 3, refined"}
DSLAB = {"act+planck_noact": "ACT + Planck outside ACT", "act": "ACT DR6", "planck": "Planck PR4"}


def panels(n, w=2.7, h=2.3, ncol=5, **kw):
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow + 0.6), constrained_layout=True, squeeze=False, **kw)
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    return fig, axs.ravel()


def main():
    fs, d, out = sys.argv[1], sys.argv[2], sys.argv[3]
    tag = sys.argv[4] if len(sys.argv) > 4 else ""
    tag2 = sys.argv[5] if len(sys.argv) > 5 else None
    S, J, A = np.load(fs), json.load(open(os.path.join(d, f"sigma8{tag}.json"))), np.load(os.path.join(d, f"sigma8{tag}.npz"))
    os.makedirs(out, exist_ok=True)
    z0s, runs, leff, z = [round(float(x), 3) for x in S["z0"]], [str(x) for x in S["runs"]], S["leff"], A["z"]
    nz, s8f = len(z0s), J["sigma8_fid"]
    what = f"k < {J['kmax']} h/Mpc" + ("; response zero beyond about z0 + 1" if J["cut"] else "; broad component of the response free")
    for ir, run in enumerate(runs):
        lab = RUNLAB.get(run, run)
        E = [J["maps"][f"{run} {z0}"] for z0 in z0s]
        lf = [e["data"]["act+planck_noact"]["lmax"] for e in E]
        # ---- response
        fig, axs = panels(nz)
        for i, z0 in enumerate(z0s):
            ax, g, r, band = axs[i], A[f"grid_{run}_{z0}"], A[f"r_{run}_{z0}"], A[f"rdraw_{run}_{z0}"]
            sc = g[1].max()
            ax.axhline(0, color=INK2, lw=0.7)
            ax.errorbar(g[0], g[1] / sc, g[2] / sc, fmt="o", ms=2.8, color=INK, elinewidth=0.6, lw=0, label="grid windows (data)", zorder=3)
            ax.plot(g[0], g[3] / sc, color=SER[1], lw=1.1, label="model through the windows", zorder=2)
            ax.fill_between(z, band[0] / r.max(), band[1] / r.max(), color=SER[0], alpha=0.25, lw=0)
            ax.plot(z, r / r.max(), color=SER[0], lw=1.3, label="r(z), peak = 1 (band: realisations)", zorder=1)
            ax.set(title=f"z0 = {z0}", xlim=(0, 3.0), ylim=(-0.3, 1.15))
            if i >= nz - 5:
                ax.set_xlabel("redshift")
        axs[0].set_ylabel("response (scaled)")
        axs[0].legend(fontsize=6.5, loc="upper right")
        fig.suptitle(f"Response model through the grid of DESI windows, {lab}; the data hold the quasar magnification, r(z) does not; {what}", fontsize=9.5, x=0.01, ha="left")
        fig.savefig(os.path.join(out, f"s8_01_response_{run}.png"))
        plt.close(fig)
        # ---- auto-spectra
        fig, axs = panels(nz)
        for i, z0 in enumerate(z0s):
            ax, cl, e, th = axs[i], S["cl_mm"][ir, i, i], np.sqrt(np.diag(S["cov_auto"][ir, i])), A[f"th_mm_{run}_{z0}"]
            ax.axvspan(leff[0] * 0.8, lf[i], color="#efeee9", lw=0)
            ax.errorbar(leff, cl, e, fmt="o", ms=2.5, color=INK, elinewidth=0.6, lw=0, label="measured", zorder=3)
            ax.plot(leff, th[0] + th[1], color=SER[0], label="fit: signal + N")
            ax.plot(leff, th[0], color=SER[1], lw=1.0, ls=(0, (4, 2)), label="signal")
            if th[1][0] > 0:
                ax.plot(leff, th[1], color=SER[2], lw=1.0, ls=(0, (1, 1.5)), label="N")
            ax.set(title=f"z0 = {z0}", xscale="log", yscale="log", xlim=(leff[0] * 0.8, 1200), ylim=(cl[leff < 1150].min() * 0.3, cl.max() * 2.5))
            if i >= nz - 5:
                ax.set_xlabel("multipole l")
        axs[0].set_ylabel("C_l of the map")
        axs[0].legend(fontsize=6.5, loc="lower left")
        fig.suptitle(f"Auto-spectra of the maps, {lab}; training and validation areas, templates projected out; grey: bands of the fit ({what})", fontsize=9.5, x=0.01, ha="left")
        fig.savefig(os.path.join(out, f"s8_02_auto_{run}.png"))
        plt.close(fig)
        # ---- lensing
        fig, axs = panels(nz)
        for i, z0 in enumerate(z0s):
            ax = axs[i]
            ax.axvspan(0, lf[i], color="#efeee9", lw=0)
            ax.axhline(0, color=INK2, lw=0.7)
            top = 0.0
            for k, (c, cl_) in enumerate((("act", "ACT DR6"), ("planck", "Planck PR4"))):
                cl, e = S[f"cl_km_{c}"][ir, i], np.sqrt(np.diag(S[f"cov_km_{c}"][ir, i]))
                sel = leff < 620
                ax.errorbar(leff[sel] * (1.0 + 0.03 * (k - 0.5)), (leff * cl)[sel], (leff * e)[sel], fmt="os"[k], ms=2.8, color=SER[k], elinewidth=0.6, lw=0, label=cl_, zorder=3)
                ax.plot(leff[sel], (leff * A[f"th_km_{c}_{run}_{z0}"][0])[sel], color=SER[k], lw=1.1)
                top = max(top, np.abs((leff * cl)[sel & (leff < max(lf[i], 150))]).max())
            x = E[i]["data"]
            ax.set(title=f"z0 = {z0}:  S/N {x['act']['snr_km']:.1f} (ACT), {x['planck']['snr_km']:.1f} (Planck)", xlim=(20, 620), ylim=(-1.2 * top, 2.2 * top))
            ax.title.set_fontsize(8)
            if i >= nz - 5:
                ax.set_xlabel("multipole l")
        axs[0].set_ylabel("l x C_l (lensing x map)")
        axs[0].legend(fontsize=6.5, loc="upper right")
        fig.suptitle(f"Cross-spectra of the maps with CMB lensing, {lab}; lines: fit of each data set with the auto-spectrum; grey: bands of the fit ({what})", fontsize=9.5, x=0.01, ha="left")
        fig.savefig(os.path.join(out, f"s8_03_lensing_{run}.png"))
        plt.close(fig)
        # ---- all pairs
        fig, axs = plt.subplots(nz - 1, nz - 1, figsize=(1.75 * (nz - 1), 1.45 * (nz - 1) + 0.6), constrained_layout=True, squeeze=False)
        for i in range(nz - 1):
            for j in range(1, nz):
                ax = axs[j - 1, i]
                if j <= i:
                    ax.set_visible(False)
                    continue
                cl, e = S["cl_mm"][ir, i, j], np.sqrt(np.diag(S["cov_cross"][ir, i, j]))
                sel = leff < 1150
                ax.axvspan(leff[0] * 0.8, lf[i], color="#efeee9", lw=0)
                ax.axhline(0, color=INK2, lw=0.6)
                ax.errorbar(leff[sel], (leff * cl)[sel], (leff * e)[sel], fmt="o", ms=1.8, color=INK, elinewidth=0.5, lw=0, zorder=3)
                k = f"cross_pred_{run}_{i}_{j}"
                if k in A:
                    ax.plot(leff[sel], (leff * A[k.replace("pred", "predn")])[sel], color=SER[1], lw=1.0)
                    ax.plot(leff[sel], (leff * A[k])[sel], color=SER[0], lw=1.1)
                ax.set(xscale="log", xlim=(leff[0] * 0.8, 1200))
                ax.tick_params(labelsize=6)
                ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
                ax.yaxis.get_offset_text().set_fontsize(6)
                ax.text(0.96, 0.9, f"{z0s[i]} x {z0s[j]}", transform=ax.transAxes, ha="right", va="top", fontsize=7)
                if j == nz - 1:
                    ax.set_xlabel("l", fontsize=7)
        fig.suptitle(f"Cross-spectra of all pairs of maps, l x C_l, {lab}. Blue: prediction from the two auto-spectrum fits and the overlap of the responses;\n"
                     f"orange: with the white parts added at the same overlap; grey: bands with {what.split(';')[0]} of the lower window", fontsize=10, x=0.01, ha="left")
        fig.savefig(os.path.join(out, f"s8_04_cross_{run}.png"))
        plt.close(fig)

    # ---- sigma_8
    Js = [(J, tag)] + ([(json.load(open(os.path.join(d, f"sigma8{tag2}.json"))), tag2)] if tag2 is not None else [])
    fig, axs = plt.subplots(len(Js), len(runs), figsize=(5.6 * len(runs), 3.3 * len(Js) + 0.5), constrained_layout=True, squeeze=False, sharey=True, sharex=True)
    for a, (Jx, tg) in enumerate(Js):
        for ir, run in enumerate(runs):
            ax = axs[a, ir]
            ax.axhline(s8f, color=INK2, lw=0.9, ls=(0, (4, 2)))
            ax.text(z0s[0] - 0.04, s8f + 0.012, f"fiducial {s8f:.3f}", fontsize=7, color=INK2)
            for k, ds in enumerate(DSLAB):
                x = [Jx["maps"][f"{run} {z0}"]["data"][ds] for z0 in z0s]
                zz = np.array(z0s) + 0.018 * (k - 1)
                v, ef, et = (np.array([y[q] for y in x], float) for q in ("sigma8", "err_fit", "err_total"))
                ax.errorbar(zz, v, et, fmt="none", ecolor=SER[k], elinewidth=0.7, capsize=0)
                ax.errorbar(zz, v, ef, fmt="osD"[k], ms=4, color=SER[k], elinewidth=1.8, lw=0, label=DSLAB[ds])
            cj = Jx.get("combined", {}).get(f"{run} act+planck_noact", {}).get("joint")
            if cj:                                                              # mean of the windows with their covariance
                zc = Jx["combined"][f"{run} act+planck_noact"]["windows"]
                ax.fill_between([min(zc) - 0.05, max(zc) + 0.05], cj["sigma8"] - cj["err"], cj["sigma8"] + cj["err"], color=SER[0], alpha=0.15, lw=0, zorder=0)
                ax.plot([min(zc) - 0.05, max(zc) + 0.05], [cj["sigma8"]] * 2, color=SER[0], lw=1.0, zorder=0)
                ax.text(max(zc) + 0.05, 0.27, f"mean with covariance: {cj['sigma8']:.3f} ± {cj['err']:.3f}", ha="right", fontsize=7.5, color=INK)
            ax.set(ylim=(0.2, 1.6), title=f"{RUNLAB.get(run, run)}; k < {Jx['kmax']} h/Mpc; "
                   + ("response zero beyond about z0 + 1" if Jx["cut"] else "broad component of the response free"))
            if a == len(Js) - 1:
                ax.set_xlabel("window centre z0")
        axs[a, 0].set_ylabel("sigma_8")
    axs[0, 0].legend(fontsize=7.5, loc="upper right", ncol=3)
    fig.suptitle("sigma_8 per window from the lensing cross-spectrum and the auto-spectrum; thick bars: error of the fit, thin: with the uncertainty of the response",
                 fontsize=9.5, x=0.01, ha="left")
    fig.savefig(os.path.join(out, "s8_05_sigma8.png"))
    plt.close(fig)

    # ---- amplitude of the cross-spectra and correlation coefficients
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    div = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f6a57b", "#c9501a"])
    fig, axs = plt.subplots(2, len(runs), figsize=(5.4 * len(runs), 9.6), constrained_layout=True, squeeze=False)
    for ir, run in enumerate(runs):
        for a, (key, ttl) in enumerate((("cross_amp", "signal only"), ("cross_ampn", "signal + white parts at the same overlap"))):
            ax, amp, err = axs[a, ir], A[f"{key}_{run}"], A[f"cross_err_{run}"]
            amp = np.where(err < 0.5, amp, np.nan)                               # pairs whose prediction is too small to test are left blank
            im = ax.imshow(np.ma.masked_invalid(amp.T), cmap=div, norm=TwoSlopeNorm(1.0, 0.0, 2.0), origin="upper")
            for i in range(nz):
                for j in range(nz):
                    if np.isfinite(amp[i, j]):
                        ax.text(i, j, f"{amp[i, j]:.2f}\n±{err[i, j]:.2f}", ha="center", va="center", fontsize=5.8, color=INK)
            ax.set(xticks=range(nz), yticks=range(nz), xticklabels=z0s, yticklabels=z0s, xlabel="lower window", ylabel="upper window",
                   title=f"{RUNLAB.get(run, run)}: {ttl}")
            ax.grid(False)
    fig.colorbar(im, ax=axs.ravel().tolist(), shrink=0.5, label="measured / predicted")
    fig.suptitle(f"Cross-spectra of pairs of maps: amplitude of the measurement in units of the prediction ({what.split(';')[0]} of the lower window); "
                 "blank: error above 0.5", fontsize=9.5, x=0.01, ha="left")
    fig.savefig(os.path.join(out, "s8_06_crossamp.png"))
    plt.close(fig)

    # ---- correlation of sigma_8 between windows
    if f"corr_{runs[0]}_act+planck_noact" in A:
        fig, axs = plt.subplots(2, len(runs), figsize=(5.2 * len(runs), 9.2), constrained_layout=True, squeeze=False)
        for ir, run in enumerate(runs):
            zc = [round(float(x), 2) for x in A[f"corr_z_{run}_act+planck_noact"]]
            for a, (key, ttl) in enumerate((("corr_data", "spectra alone"), ("corr", "spectra and response"))):
                ax, cm = axs[a, ir], A[f"{key}_{run}_act+planck_noact"]
                im = ax.imshow(cm, cmap=div, vmin=-1, vmax=1, origin="upper")
                for i in range(len(zc)):
                    for j in range(len(zc)):
                        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color=INK)
                ax.set(xticks=range(len(zc)), yticks=range(len(zc)), xticklabels=zc, yticklabels=zc, xlabel="window centre z0", ylabel="window centre z0",
                       title=f"{RUNLAB.get(run, run)}: {ttl}")
                ax.grid(False)
        fig.colorbar(im, ax=axs.ravel().tolist(), shrink=0.5, label="correlation of sigma_8")
        fig.suptitle(f"Correlation of sigma_8 between windows (ACT + Planck outside ACT), from joint realisations; {what}", fontsize=9.5, x=0.01, ha="left")
        fig.savefig(os.path.join(out, "s8_09_corr.png"))
        plt.close(fig)

    # ---- the two routes
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9), constrained_layout=True)
    ax = axs[0]
    ax.axhline(s8f, color=INK2, lw=0.9, ls=(0, (4, 2)))
    for ir, run in enumerate(runs):
        x = [J["maps"][f"{run} {z0}"]["data"]["act+planck_noact"] for z0 in z0s]
        zz = np.array(z0s)
        ax.errorbar(zz - 0.012 + 0.024 * ir, [y["sigma8"] for y in x], [y["err_total"] for y in x], fmt="o", ms=4, color=SER[ir], elinewidth=0.9, lw=0,
                    label=f"{RUNLAB.get(run, run)}: lensing cross and auto-spectrum")
        ax.errorbar(zz - 0.012 + 0.024 * ir, [y["sigma8_desi"] for y in x], [np.hypot(y["sigma8_desi_err_fit"], y["sigma8_desi_err_nz"]) for y in x], fmt="s", ms=4,
                    mfc="white", color=SER[ir], elinewidth=0.9, lw=0, label=f"{RUNLAB.get(run, run)}: lensing cross and the DESI normalisation (f = {J['f_central']})")
    ax.set(xlabel="window centre z0", ylabel="sigma_8", ylim=(0.2, 1.8), title="Two routes to sigma_8 (ACT + Planck outside ACT)")
    ax.legend(fontsize=6.8, loc="upper right")
    ax = axs[1]
    ax.axhline(1, color=INK2, lw=0.8)
    ax.axhline(J["f_central"] ** 2, color=INK2, lw=0.8, ls=(0, (1, 1.5)))
    ax.text(z0s[0] - 0.04, J["f_central"] ** 2 - 0.07, "value if the auto-spectrum agreed with f = 1", fontsize=7, color=INK2)
    for ir, run in enumerate(runs):
        ax.plot(z0s, [J["maps"][f"{run} {z0}"]["data"]["act+planck_noact"]["p2_over_desi"] for z0 in z0s], "o-", ms=4, color=SER[ir], label=RUNLAB.get(run, run))
    ax.set(xlabel="window centre z0", ylabel="ratio", ylim=(0, 2.1), title=f"Signal of the auto-spectrum / (response against DESI)², f = {J['f_central']}")
    ax.legend(fontsize=7.5)
    fig.suptitle(f"Normalisation of the response from the auto-spectrum and from DESI; {what}", fontsize=9.5, x=0.01, ha="left")
    fig.savefig(os.path.join(out, "s8_08_routes.png"))
    plt.close(fig)

    # ---- templates
    tn = [str(x) for x in S["templates"]]
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 6.6), constrained_layout=True)
    ir = len(runs) - 1
    lowb = leff < 320
    ax = axs[0, 0]
    rms = np.sqrt((S["template_corr"][ir][:, :, lowb] ** 2).mean(-1))                 # [window, template]
    for k, t in enumerate(tn):
        ax.plot(z0s, rms[:, k], "o-", ms=3.5, color=SER[k % len(SER)], label=t)
    ax.set(xlabel="window centre z0", ylabel="rms correlation over the bands with l < 320", title=f"Correlation of the maps with the templates before deprojection ({RUNLAB.get(runs[ir], runs[ir])})", ylim=(0, None))
    ax.legend(fontsize=7.5, ncol=3)
    ax = axs[0, 1]
    for k, run in enumerate(runs):
        ax.plot(z0s, 100 * S["varfrac_all"][k], "o-", ms=3.5, color=SER[k], label=RUNLAB.get(run, run))
    ax.set(xlabel="window centre z0", ylabel="per cent", title="Variance of the map removed by the deprojection (pixels of NSIDE 1024)", ylim=(0, None))
    ax.legend(fontsize=7.5)
    ax = axs[1, 0]
    for i, z0 in enumerate(z0s):
        ax.plot(leff[lowb], (S["cl_auto_raw_all"][ir, i] / S["cl_auto_all"][ir, i])[lowb], color=plt.cm.Blues(0.3 + 0.07 * i), lw=1.2, label=f"{z0}")
    ax.axhline(1, color=INK2, lw=0.7)
    ax.set(xlabel="multipole l", ylabel="without / with deprojection", title="Auto-spectrum: effect of the deprojection (one line per window, light to dark with z0)")
    ax.legend(fontsize=6.5, ncol=5, title="z0", title_fontsize=7)
    ax = axs[1, 1]
    for k, (c, cl_) in enumerate((("act", "ACT DR6"), ("planck", "Planck PR4"))):
        dcl = (S[f"cl_km_raw_{c}"][ir] - S[f"cl_km_{c}"][ir]) / np.sqrt(np.array([np.diag(S[f"cov_km_{c}"][ir, i]) for i in range(nz)]))
        ax.plot(z0s, np.sqrt((dcl[:, lowb] ** 2).mean(1)), "os"[k] + "-", ms=3.5, color=SER[k], label=cl_)
    ax.set(xlabel="window centre z0", ylabel="rms change per band, in units of the error", title="Lensing cross-spectrum: change by the deprojection, l < 320", ylim=(0, None))
    ax.legend(fontsize=7.5)
    fig.suptitle("Systematics templates: " + ", ".join(tn), fontsize=9.5, x=0.01, ha="left")
    fig.savefig(os.path.join(out, "s8_07_templates.png"))
    plt.close(fig)
    print("wrote the figures to", out)


if __name__ == "__main__":
    main()
