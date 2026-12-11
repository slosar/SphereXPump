"""Paper figures of sigma_8 per window and of the test of generalisation (penalised maps):

    python scripts/paper/fig_sigma8.py

sigma8.pdf          sigma_8 per window on the whole sky with the Gaussian response kernels
                    (reports/nn_sigma8/data/gauss/gaussian_sigma8.npz from spherexpump/nn/gaussian_sigma8.py; lensing
                    data set ACT + Planck outside ACT, k < 0.15 h/Mpc), the map normalised with its own auto-spectrum.
                    Thick bars: statistical error from 32 sky deletions; thin: with the response error from kernel
                    draws added. Band: mean over z0 = 0.2 to 1.0 with the total covariance between windows.
generalisation.pdf  amplitude of the lensing cross-spectrum and of the signal in the auto-spectrum on the held-out
                    area and on the sky outside the DESI footprint, relative to the training area, all fitted with
                    the same kernel (reports/nn_sigma8/data/gauss/areas.json, scripts/compare_areas.py)."""
import json
import os

import numpy as np

import common as C
from common import plt

RUN, DS = C.RUNS[1][0], "act+planck_noact"


def main():
    J = json.load(open(os.path.join(C.S8G, "sigma8_sky.json")))
    G = np.load(os.path.join(C.S8G, "gaussian_sigma8.npz"), allow_pickle=True)
    z0s = C.NARROW
    assert np.allclose(G["z0"], z0s)
    s8f = J["sigma8_fid"]
    x = [J["maps"][f"{RUN} {z}"]["data"][DS] for z in z0s]
    zz = np.array(z0s)
    v, es, er, et = G["sigma8"], G["stat"], G["response"], G["total"]
    assert np.allclose(v, [y["sigma8"] for y in x], rtol=1e-6)
    fig, ax = plt.subplots(figsize=(C.WIDTH * 0.72, 2.7), gridspec_kw=dict(left=0.12, right=0.99, top=0.97, bottom=0.15))
    ax.axhline(s8f, color=C.INK2, lw=0.8, ls=(0, (4, 2)))
    ax.text(0.06, s8f + 0.02, f"fiducial {s8f:.3f}", fontsize=6.5, color=C.INK2)
    zc, m, em = G["combined_z"], float(G["combined"]), float(G["combined_total"])
    ax.fill_between([zc.min() - 0.05, zc.max() + 0.05], m - em, m + em, color=C.BLUE, alpha=0.15, lw=0, zorder=0)
    ax.errorbar(zz, v, et, fmt="none", ecolor=C.BLUE, elinewidth=0.6)
    ax.errorbar(zz, v, es, fmt="o", ms=3.2, color=C.BLUE, elinewidth=1.6, lw=0, mew=0.8)
    ax.set(xlabel=r"window centre $z_0$", ylabel=r"$\sigma_8$", ylim=(0.4, 1.08), xlim=(0.04, 1.06))
    C.save(fig, "sigma8.pdf")
    print("sigma_8 per window, statistical (sky jackknife), response, total:")
    for row in zip(zz, v, es, er, et):
        print("   %.1f  %.3f  %.3f  %.3f  %.3f" % row)
    ct = G["cov_total"]
    st = np.sqrt(np.diag(ct))
    print(f"mean over z0 = {zc.min():.1f} to {zc.max():.1f} with the total covariance: {m:.3f} +- {em:.3f} (statistical {float(G['combined_stat']):.3f}, "
          f"response {float(G['combined_response']):.3f}); chi2 of the windows about the mean {float(G['combined_chi2']):.1f} for {len(zc) - 1}; correlation of neighbouring windows {np.round(np.diag(ct, 1) / (st[:-1] * st[1:]), 2).tolist()}")
    print(f"fit error of sigma8.py for comparison: {[round(y['err_fit'], 3) for y in x]}; S/N of the lensing cross-spectrum per window: "
          f"{[round(y['snr_km'], 1) for y in x]}; ACT {[round(J['maps'][f'{RUN} {z}']['data']['act']['snr_km'], 1) for z in z0s]}; "
          f"Planck {[round(J['maps'][f'{RUN} {z}']['data']['planck']['snr_km'], 1) for z in z0s]}; chi2 / data {[(round(y['chi2'], 1), y['ndata']) for y in x]}")

    # ---- generalisation
    A = json.load(open(os.path.join(C.S8G, "areas.json")))
    fig, axs = plt.subplots(1, 2, figsize=(C.WIDTH, 2.4), sharey=True, gridspec_kw=dict(left=0.075, right=0.995, top=0.92, bottom=0.165, wspace=0.06))
    for ax, (q, ttl) in zip(axs, (("p1", "lensing cross-spectrum"), ("p2", "auto-spectrum (signal)"))):
        ax.axhline(1.0, color=C.INK2, lw=0.7)
        for k, (a, lab, col) in enumerate((("test", "held-out area", C.ORANGE), ("skyout", "sky outside the DESI footprint", C.BLUE))):
            d = A[f"{RUN} {q} {a}"]
            z, val, err = np.array(d["z0"]), np.array(d["value"]), np.array(d["err"])
            m = z > 0.15
            ax.errorbar(z[m] + (k - 0.5) * 0.016, val[m], err[m], fmt="os"[k], ms=3.2, color=col, mfc="white" if k == 0 else col, elinewidth=0.7, lw=0, mew=0.8,
                        label=lab)
            print(q, a, [f"{x:.2f}±{y:.2f}" for x, y in zip(val, err)], "mean z0 >= 0.2:", round(d["mean"], 3), "±", round(d["mean_err"], 3), "; with correlated windows ±", round(d["mean_err_corr"], 3))
        ax.set(xlabel=r"window centre $z_0$", ylim=(0.25, 1.75), xlim=(0.14, 1.06))
        ax.set_title(ttl, pad=2)
    axs[0].set_ylabel("amplitude / training area")
    axs[0].legend(loc="upper left")
    C.save(fig, "generalisation.pdf")


if __name__ == "__main__":
    main()
