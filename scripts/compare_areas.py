"""The user's test of 2026-12-02: do the lensing cross-spectrum and the auto-spectrum of the maps agree between the
training area, the held-out area and the whole sky? Locally, from the fits of spherexpump/nn/sigma8.py per area
(sigma8_<area>.json, all made with the same response):

    python scripts/compare_areas.py <directory with sigma8_<area>.json> <output directory> [areas, the first is the reference]

Per window and run: the amplitude of the lensing cross-spectrum p1 = b A and of the signal in the auto-spectrum
p2 = b^2 A in units of the reference area, and sigma_8. Errors of the ratios: the two errors in quadrature, which is
right for areas that do not overlap (training against held-out, DESI footprint against the sky outside it) and too
large for an area that contains the reference. Writes s8_10_areas.png and areas.json; prints the table and, per
quantity, chi2 of ratio = 1 over the windows from z0 = 0.2 (0.3 until 2026-12-10; the windows are correlated: a guide, not a
test). mean_err_corr: error of the same mean if the windows are correlated as sigma_8 is between windows on the whole
sky (statistical covariance in gaussian_sigma8.npz of the same directory, a stand-in)."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SER = ["#2a78d6", "#eb6834", "#1baf7a", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.4, "legend.frameon": False, "figure.facecolor": "white",
})
LAB = dict(train="training area", val="validation area", test="held-out area", all="training + validation + held-out", trainval="training + validation",
           sky="whole sky", skyout="sky outside the DESI footprint")
RUNLAB = {"lam0ft_s0": "no penalty", "lam3ft_s0": "penalty λ = 3", "lam0ft2_s0": "no penalty, refined", "lam3ft2_s0": "penalty λ = 3, refined"}
DS = "act+planck_noact"


ZMIN = 0.2            # windows from this z0 enter the means (0.3 until 2026-12-10)


def main():
    d, out = sys.argv[1], sys.argv[2]
    areas = (sys.argv[3] if len(sys.argv) > 3 else "train,test,sky,skyout").split(",")
    J = {a: json.load(open(os.path.join(d, f"sigma8_{a}.json"))) for a in areas}
    ref = areas[0]
    runs = sorted({k.split()[0] for k in J[ref]["maps"]})
    z0s = sorted({float(k.split()[1]) for k in J[ref]["maps"]})
    res, rho = {}, None
    gs = os.path.join(d, "gaussian_sigma8.npz")
    if os.path.exists(gs):
        G = np.load(gs, allow_pickle=True)
        if np.allclose(G["z0"], z0s):
            rho = G["cov_stat"] / np.outer(G["stat"], G["stat"])
    fig, axs = plt.subplots(len(runs), 3, figsize=(15, 3.4 * len(runs) + 0.5), constrained_layout=True, squeeze=False)
    for ir, run in enumerate(runs):
        g = lambda a, z: J[a]["maps"][f"{run} {z}"]["data"][DS]
        for k, (q, ttl) in enumerate((("p1", "lensing cross-spectrum: amplitude / reference"), ("p2", "auto-spectrum signal: amplitude / reference"), ("s8", "sigma_8"))):
            ax = axs[ir, k]
            ax.axhline(1.0 if q != "s8" else J[ref]["sigma8_fid"], color=INK2, lw=0.8, ls=(0, (4, 2)) if q == "s8" else "-")
            for n, a in enumerate(areas):
                if q != "s8" and a == ref:
                    continue
                v, e = [], []
                for z in z0s:
                    x, r0 = g(a, z), g(ref, z)
                    if q == "s8":
                        v.append(x["sigma8"]), e.append(x["err_fit"])
                    else:
                        i = 0 if q == "p1" else 1
                        rr = x["p"][i] / r0["p"][i]
                        v.append(rr), e.append(abs(rr) * np.hypot(x["p_err"][i] / x["p"][i], r0["p_err"][i] / r0["p"][i]))
                v, e = np.array(v), np.array(e)
                ax.errorbar(np.array(z0s) + 0.012 * (n - len(areas) / 2), v, e, fmt="osD^v"[n], ms=4, color=SER[n], elinewidth=0.9, lw=0, label=LAB.get(a, a))
                sel = np.array(z0s) >= ZMIN - 1e-6
                w = 1 / e[sel] ** 2
                w /= w.sum()
                res[f"{run} {q} {a}"] = dict(z0=z0s, value=v.tolist(), err=e.tolist(),
                                            chi2=float((((v - 1) / e)[sel] ** 2).sum()) if q != "s8" else None, n=int(sel.sum()),
                                            mean=float(w @ v[sel]), mean_err=float(1 / np.sqrt(np.sum(1 / e[sel] ** 2))),
                                            mean_err_corr=None if rho is None else float(np.sqrt(w @ (np.outer(e[sel], e[sel]) * rho[np.ix_(sel, sel)]) @ w)))
            ax.set(title=f"{RUNLAB.get(run, run)}: {ttl}", ylim=(0.3, 1.7) if q != "s8" else (0.3, 1.3))
            if ir == len(runs) - 1:
                ax.set_xlabel("window centre z0")
        axs[ir, 0].legend(fontsize=7.5, loc="upper left", ncol=2)
        axs[ir, 2].legend(fontsize=7.5, loc="lower left", ncol=2)
    fig.suptitle(f"Maps on different areas, same response; reference: {LAB.get(ref, ref)}; ACT + Planck outside ACT; errors of the fits "
                 f"(k < {J[ref]['kmax']} h/Mpc)", fontsize=9.5, x=0.01, ha="left")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "s8_10_areas.png"))
    json.dump(res, open(os.path.join(d, "areas.json"), "w"), indent=1)
    np.set_printoptions(linewidth=220, precision=2, suppress=True)
    for k, v in res.items():
        c = "" if v["chi2"] is None else f"; chi2 of 1: {v['chi2']:.1f} for {v['n']} windows"
        cc = "" if v["mean_err_corr"] is None else f" (± {v['mean_err_corr']:.3f} with correlated windows)"
        print(f"{k:32s} mean over z0 >= {ZMIN}: {v['mean']:.3f} ± {v['mean_err']:.3f}{cc}{c}\n      {np.array(v['value'])}\n    ± {np.array(v['err'])}")


if __name__ == "__main__":
    main()
