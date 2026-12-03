"""Paper figure: cross-spectra of the penalised maps with CMB lensing, whole sky.

    python scripts/paper/fig_lensing.py

z0 <= 1: reports/nn_sigma8/data/spectra_prod_sky.npz with the fits of sigma8_sky.npz (lensing cross-spectrum and
auto-spectrum of the map fitted together, ACT + Planck outside ACT; the line of the Planck panel points is the same
amplitude on the whole Planck mask). z0 = 1.5, 2.0, 2.5: spectra_prodh_sky.npz; the line is the measured kernel of
the map (reports/nn_prod/data/xkern_h/response_all.json, linear between the slices, zero outside z = 0.05 to 3.35)
with one free amplitude fitted to the lensing cross-spectra on the grey bands, a guide and nothing more: these
windows enter no fit of sigma_8. Grey: the bands with
l <= 0.15 h/Mpc x chi(z0). The number in every panel is the significance of the detection on those bands, ACT and
Planck outside ACT together: sqrt(chi2 of zero signal - number of bands), Gaussian covariance. Writes lensing.pdf
and prints the numbers (also the signal-to-noise of the fitted amplitude for z0 <= 1)."""
import json
import os

import numpy as np

import common as C
from common import plt
from fig_kernels import layout

RUN = C.RUNS[1][0]
LMAXSHOW = 640


def detect(S, ir, iz, sel, cs=("act", "planck_noact")):
    chi2, n = 0.0, 0
    for c in cs:
        d, cov = S[f"cl_km_{c}"][ir, iz][sel], S[f"cov_km_{c}"][ir, iz][np.ix_(sel, sel)]
        chi2, n = chi2 + float(d @ np.linalg.solve(cov, d)), n + int(sel.sum())
    return float(np.sqrt(max(chi2 - n, 0.0))), chi2, n


def guide(SP, S, ir, iz, z0, bsel):
    """Broad windows: the shape int R W_cmb w_l of the measured kernel R with one amplitude fitted to the lensing
    cross-spectra (ACT + Planck outside ACT, Gaussian covariance). Returns the amplitude (no meaning: R of
    response.py is not in the units of the map), its error, chi2, degrees of freedom, and the curve on the Planck mask."""
    m = json.load(open(os.path.join(C.XKH, "response_all.json")))["maps"][f"{z0:.1f}"]
    zk, R = np.array(m["z"]), np.array(m["R"])[m["runs"].index(RUN)]
    r = np.interp(SP.th.z, np.r_[zk[0] - 0.05, zk, zk[-1] + 0.05], np.r_[0.0, R, 0.0], left=0.0, right=0.0)
    num = den = 0.0
    for c in ("act", "planck_noact"):
        t, ic = (SP.op_km[c] @ r)[bsel], np.linalg.inv(S[f"cov_km_{c}"][ir, iz][np.ix_(bsel, bsel)].astype(float))
        num, den = num + t @ ic @ S[f"cl_km_{c}"][ir, iz][bsel], den + t @ ic @ t
    amp = num / den
    chi2 = sum(float((d := S[f"cl_km_{c}"][ir, iz][bsel] - amp * (SP.op_km[c] @ r)[bsel]) @ np.linalg.solve(S[f"cov_km_{c}"][ir, iz][np.ix_(bsel, bsel)].astype(float), d))
               for c in ("act", "planck_noact"))
    return amp, 1 / np.sqrt(den), chi2, 2 * int(bsel.sum()) - 1, amp * (SP.op_km["planck"] @ r)


def main():
    from spherexpump.nn import sigma8 as S8
    th = S8.Theory()
    SPH = S8.Spectra(os.path.join(C.S8D, "spectra_prodh_sky.npz"), th, 0.15)
    gd = {}
    SN, SH = np.load(os.path.join(C.S8D, "spectra_prod_sky.npz")), np.load(os.path.join(C.S8D, "spectra_prodh_sky.npz"))
    J, A = json.load(open(os.path.join(C.S8D, "sigma8_sky.json"))), np.load(os.path.join(C.S8D, "sigma8_sky.npz"))
    fig, axs = layout(own_y=True)
    rows = []
    for i, z0 in enumerate(C.NARROW + C.BROAD):
        S = SN if z0 <= 1.0 else SH
        ax, leff = axs[i], S["leff"]
        ir, iz = [str(x) for x in S["runs"]].index(RUN), [round(float(x), 3) for x in S["z0"]].index(z0)
        lfit = 0.15 * th.chi_of(z0)
        bsel = S["edges"][1:] - 1 <= max(lfit, S["edges"][1] - 1)
        lf = float(S["edges"][1:][bsel].max() - 1)
        ax.axvspan(0, lf, color="#efeee9", lw=0)
        ax.axhline(0, color=C.INK2, lw=0.5)
        sel = leff < LMAXSHOW
        top = 0.0
        if z0 > 1.0:
            gd[z0] = guide(SPH, S, ir, iz, z0, bsel)
            ax.plot(leff[sel], 1e6 * (leff * gd[z0][4])[sel], color=C.INK, lw=0.8, zorder=5)
        for k, (c, col, mk) in enumerate((("act", C.BLUE, "o"), ("planck", C.ORANGE, "s"))):
            cl, e = S[f"cl_km_{c}"][ir, iz], np.sqrt(np.diag(S[f"cov_km_{c}"][ir, iz]))
            if z0 <= 1.0 and c == "planck":                              # one amplitude for both data sets
                ax.plot(leff[sel], 1e6 * (leff * A[f"th_km_{c}_{RUN}_{z0}"][1])[sel], color=C.INK, lw=0.8, zorder=5)
            ax.errorbar(leff[sel] * (1.0 + 0.03 * (k - 0.5)), 1e6 * (leff * cl)[sel], 1e6 * (leff * e)[sel], fmt=mk, ms=1.8, color=col, mfc="white" if k else col,
                        mew=0.6, elinewidth=0.5, lw=0, zorder=3 + k)
            top = max(top, 1e6 * np.abs((leff * cl)[sel & (leff < max(lf, 150))]).max())
        sn, chi2, n = detect(S, ir, iz, bsel)
        fit = J["maps"][f"{RUN} {z0}"]["data"] if z0 <= 1.0 else None
        rows.append((z0, lf, sn, chi2, n, detect(S, ir, iz, bsel, ("act",))[0], detect(S, ir, iz, bsel, ("planck",))[0],
                     fit["act+planck_noact"]["snr_km"] if fit else np.nan, fit["act"]["snr_km"] if fit else np.nan, fit["planck"]["snr_km"] if fit else np.nan))
        ax.set(xlim=(20, LMAXSHOW), ylim=(-0.5 * top, 1.75 * top))
        ax.text(0.97, 0.95, f"$z_0={z0:.1f}$\n${sn:.0f}\\sigma$", transform=ax.transAxes, ha="right", va="top", fontsize=7, linespacing=1.3)
        ax.tick_params(pad=1.5)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
    h = [plt.Line2D([], [], color=C.BLUE, marker="o", ms=2.5, lw=0.8, label="ACT DR6"),
         plt.Line2D([], [], color=C.ORANGE, marker="s", ms=2.5, mfc="white", lw=0.8, label="Planck PR4"),
         plt.Line2D([], [], color=C.INK, lw=0.8, label="fit"),
         plt.Rectangle((0, 0), 1, 1, fc="#efeee9", ec="none", label=r"bands with $k<0.15\,h$/Mpc")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.53, 0.0), handlelength=2.2, columnspacing=1.4)
    fig.text(0.53, 0.062, r"multipole $\ell$", ha="center")
    fig.text(0.008, 0.55, r"$10^6\,\ell\,C_\ell^{\kappa m}$ (units of the map)", rotation=90, va="center")
    C.save(fig, "lensing.pdf")
    print("z0 | bands to l | detection sigma (ACT + Planck outside ACT), chi2 / bands | ACT alone | Planck alone | S/N of the fitted amplitude: both, ACT, Planck")
    for r in rows:
        print(f"  {r[0]:.1f}  {r[1]:4.0f}  {r[2]:5.1f}  {r[3]:7.1f} / {r[4]:2d}  {r[5]:5.1f}  {r[6]:5.1f}  |  {r[7]:5.1f} {r[8]:5.1f} {r[9]:5.1f}")
    print("broad windows, shape of the measured kernel with a free amplitude: chi2 / dof, signal-to-noise of the amplitude")
    for z0, g in gd.items():
        print(f"  {z0:.1f}  {g[2]:.1f} / {g[3]}  {g[0] / g[1]:.1f}")


if __name__ == "__main__":
    main()
