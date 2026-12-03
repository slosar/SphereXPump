"""Paper figures of sigma_8 per window and of the test of generalisation (penalised maps):

    python scripts/paper/fig_sigma8.py

sigma8.pdf          sigma_8 per window on the whole sky (reports/nn_sigma8/data/sigma8_sky.json, lensing data set
                    ACT + Planck outside ACT, k < 0.15 h/Mpc), for the two normalisations of the map: from its own
                    auto-spectrum (filled) and from the kernel in the units of the map measured against DESI (open).
                    Thick bars: error of the fit; thin: with the uncertainty of the kernel. Band: mean of the first
                    over z0 = 0.3 to 1.0 with the covariance between windows.
generalisation.pdf  amplitude of the lensing cross-spectrum and of the signal in the auto-spectrum on the held-out
                    area and on the sky outside the DESI footprint, relative to the training area, all fitted with
                    the same kernel (reports/nn_sigma8/data/areas.json, scripts/compare_areas.py)."""
import json
import os

import numpy as np

import common as C
from common import plt

RUN, DS = C.RUNS[1][0], "act+planck_noact"


def main():
    J = json.load(open(os.path.join(C.S8D, "sigma8_sky.json")))
    z0s = C.NARROW
    s8f = J["sigma8_fid"]
    x = [J["maps"][f"{RUN} {z}"]["data"][DS] for z in z0s]
    zz = np.array(z0s)
    fig, ax = plt.subplots(figsize=(C.WIDTH * 0.72, 2.7), gridspec_kw=dict(left=0.12, right=0.99, top=0.97, bottom=0.15))
    ax.axhline(s8f, color=C.INK2, lw=0.8, ls=(0, (4, 2)))
    ax.text(0.06, s8f + 0.02, f"fiducial {s8f:.3f}", fontsize=6.5, color=C.INK2)
    cj = J["combined"][f"{RUN} {DS}"]
    j = cj["joint"]
    zc = cj["windows"]
    ax.fill_between([min(zc) - 0.05, max(zc) + 0.05], j["sigma8_diag_weights"] - j["err_diag_weights"], j["sigma8_diag_weights"] + j["err_diag_weights"],
                    color=C.BLUE, alpha=0.15, lw=0, zorder=0)
    v, ef, et = (np.array([y[q] for y in x]) for q in ("sigma8", "err_fit", "err_total"))
    vd, efd = np.array([y["sigma8_desi"] for y in x]), np.array([y["sigma8_desi_err_fit"] for y in x])
    etd = np.hypot(efd, [y["sigma8_desi_err_nz"] for y in x])
    for dx, val, e1, e2, col, kw, lab in ((-0.012, v, ef, et, C.BLUE, dict(), "normalised with the auto-spectrum of the map"),
                                          (0.012, vd, efd, etd, C.ORANGE, dict(mfc="white"), "normalised with the kernel measured against DESI")):
        ax.errorbar(zz + dx, val, e2, fmt="none", ecolor=col, elinewidth=0.6)
        ax.errorbar(zz + dx, val, e1, fmt="o" if not kw else "s", ms=3.2, color=col, elinewidth=1.6, lw=0, mew=0.8, label=lab, **kw)
    ax.set(xlabel=r"window centre $z_0$", ylabel=r"$\sigma_8$", ylim=(0.2, 1.75), xlim=(0.04, 1.06))
    ax.legend(loc="upper right")
    C.save(fig, "sigma8.pdf")
    print("auto:", [f"{a:.3f}±{b:.3f}" for a, b in zip(v, et)], "| desi:", [f"{a:.3f}±{b:.3f}" for a, b in zip(vd, etd)])
    print(f"mean auto {j['sigma8_diag_weights']:.3f} ± {j['err_diag_weights']:.3f}; S/N of the lensing cross-spectrum per window: "
          f"{[round(y['snr_km'], 1) for y in x]}; ACT {[round(J['maps'][f'{RUN} {z}']['data']['act']['snr_km'], 1) for z in z0s]}; "
          f"Planck {[round(J['maps'][f'{RUN} {z}']['data']['planck']['snr_km'], 1) for z in z0s]}")

    # ---- generalisation
    A = json.load(open(os.path.join(C.S8D, "areas.json")))
    fig, axs = plt.subplots(1, 2, figsize=(C.WIDTH, 2.4), sharey=True, gridspec_kw=dict(left=0.075, right=0.995, top=0.92, bottom=0.165, wspace=0.06))
    for ax, (q, ttl) in zip(axs, (("p1", "lensing cross-spectrum"), ("p2", "auto-spectrum (signal)"))):
        ax.axhline(1.0, color=C.INK2, lw=0.7)
        for k, (a, lab, col) in enumerate((("test", "held-out area", C.ORANGE), ("skyout", "sky outside the DESI footprint", C.BLUE))):
            d = A[f"{RUN} {q} {a}"]
            z, val, err = np.array(d["z0"]), np.array(d["value"]), np.array(d["err"])
            m = z > 0.25
            ax.errorbar(z[m] + (k - 0.5) * 0.016, val[m], err[m], fmt="os"[k], ms=3.2, color=col, mfc="white" if k == 0 else col, elinewidth=0.7, lw=0, mew=0.8,
                        label=lab)
            print(q, a, [f"{x:.2f}±{y:.2f}" for x, y in zip(val, err)], "mean z0 >= 0.3:", round(d["mean"], 3), "±", round(d["mean_err"], 3))
        ax.set(xlabel=r"window centre $z_0$", ylim=(0.35, 1.65), xlim=(0.24, 1.06))
        ax.set_title(ttl, pad=2)
    axs[0].set_ylabel("amplitude / training area")
    axs[0].legend(loc="upper left")
    C.save(fig, "generalisation.pdf")


if __name__ == "__main__":
    main()
