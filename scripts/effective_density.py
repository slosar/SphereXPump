"""Effective density of sources behind each map, for a tracer of unit bias, per window and for the windows
below and above z = 1 together.

    python scripts/effective_density.py

A galaxy sample of bias b and density n has C_l = b^2 C_matter + 1/n. A map with response R(z) = b r(z) to matter
and white auto-power N has the same signal-to-noise per mode as a unit-bias sample of density

    n_eff = b^2 / N .

N is always the white part of the auto-spectrum of the map on the whole sky (fit of sigma8.py on the bands
with k < 0.15 h/Mpc). Estimates per window (penalised maps), by the bias used:

  kappa      b the amplitude of the CMB lensing cross-spectrum (ACT, and Planck outside the ACT mask) at the
             fiducial cosmology, with the shape r(z) of the Gaussian response fit. This is the baseline
             (user, 2026-12-08: the bias trusted most).
  response   b = int R dz from the Gaussian response fit (normalised to the DESI biases).
  auto       b^2 the clustering amplitude of the same auto-spectrum fit at the fiducial cosmology.
  cross      DESI cross-spectra alone: if the sources of the map at redshift z carry the weight that the DESI
             galaxies there carry, the white cross-power N_x(z) of the response fit is that weight and the shot
             noise of the map is int R N_x dz for unit bias, so n = (int R dz)^2 / int R N_x dz. Kept in the
             JSON only, not in the figure: N_x sees only the noise shared with the DESI galaxies, scaled by their
             bias and weight, and not the noise of the map that does not correlate with DESI.

Totals. With the maps scaled to unit bias the white parts form a matrix Nt_ij = N_ij / (b_i b_j). A weighted
sum of the maps with weights of unit sum has unit bias on the summed kernel and white power w^T Nt w. The total
quoted is the largest 1 / (w^T Nt w) over non-negative weights, so that the summed kernel stays a positive
selection. With independent white parts this is the sum of the n_i. Without the sign condition the optimum is
b^T N^-1 b, which uses differences of neighbouring maps to cancel shared white power (also given). N_ij = rho_ij sqrt(N_i N_j) with rho_ij the correlation coefficient of the two maps at l > 900, where
the spectra are close to white (on the linear bands the white part of a cross-spectrum cannot be told from a
small clustering term). Also given: the same with weights in proportion to n_i (what stacking samples does).
Errors of the totals: draws of b from the errors of the lensing amplitudes (independent between maps, which
neglects the lensing noise that neighbouring windows share) and of N from its fit, kept between zero and the
level of the auto-spectrum at l > 900.

The effective number of sources is the total density times the accepted SPHEREx sky (the area of the spectra),
for the windows below and above z = 1 added; this neglects white power shared between the two groups, whose
cross-spectra have not been measured.

Writes reports/nn_sigma8/data/effective_density.json, reports/nn_sigma8/effective_density.png and
Paper/figures/neff.pdf.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper"))
import common as C
from common import plt

from spherexpump.nn import sigma8 as S8

RUN = "lam3ft_s0"
SR2AM = (180 * 60 / np.pi) ** 2                # arcmin^2 per steradian
SETS = [("z0 <= 1", "spectra_prod_sky.npz", C.NARROW), ("z0 > 1", "spectra_prodh_sky.npz", C.BROAD)]
NDRAW = 4000


def gauss_curves(z, p):
    G = np.exp(-0.5 * ((z[:, None] - p[:, 0]) / p[:, 1]) ** 2)
    return G @ p[:, 2], G @ p[:, 3]


def response_numbers(z0, th):
    """int R dz and int R N_x dz of the full fit and of the jackknife deletions."""
    f = json.load(open(os.path.join(C.RF, "noprior", f"z{round(z0 * 1000):04d}.json")))
    t = f["trials"][f["retained"] - 1]

    def q(p):
        R, N = gauss_curves(th.z, np.array(p))
        return R.sum() * th.dz, (R * N).sum() * th.dz, R / (R.sum() * th.dz)
    b, rn, r = q(t["full"])
    jk = np.array([q(p)[:2] for p in t["deletions"]])
    return b, rn, r, jk


def total(b, N):
    """Density of the best unit-bias combination with non-negative weights, its weights, the density with weights
    in proportion to n_i, and the optimum without the sign condition."""
    n = b * b / np.diag(N)
    nat = n.sum() ** 2 / ((n / b)[:, None] * N * (n / b)[None]).sum()
    keep = np.ones(len(b), bool)
    while True:                                        # active set: drop the most negative weight and solve again
        x = np.linalg.solve(N[np.ix_(keep, keep)], b[keep])
        w = b[keep] * x
        if w.min() >= 0:
            break
        keep[np.flatnonzero(keep)[np.argmin(w)]] = False
    wt = np.zeros(len(b))
    wt[keep] = w / w.sum()
    return float(b[keep] @ x), wt, float(nat), float(b @ np.linalg.solve(N, b))


def one_set(name, spectra, z0s, th, rng):
    SP = S8.Spectra(os.path.join(C.S8D, spectra), th, 0.15, 1)
    S, ir = SP.S, SP.runs.index(RUN)
    hi = SP.leff > 900
    rows = []
    for z0 in z0s:
        iz = SP.z0.index(z0)
        b, rn, r, jk = response_numbers(z0, th)
        nj = len(jk)
        ft = SP.fit(ir, iz, r, S8.DATASETS["act+planck_noact"])
        p, cp = ft["p"], ft["cov"]
        g = np.array([0, 1 / p[1], -1 / p[2]])
        x, xe = rn / b ** 2, np.sqrt((nj - 1) / nj * ((jk[:, 1] / jk[:, 0] ** 2 - (jk[:, 1] / jk[:, 0] ** 2).mean()) ** 2).sum())
        be = np.sqrt((nj - 1) / nj * ((jk[:, 0] - jk[:, 0].mean()) ** 2).sum())
        bk, bke = ft["p1_km"], ft["p1_km_err"]
        rows.append(dict(z0=z0, bands=ft["nbands"], lmax=ft["lmax"], b_kappa=bk, b_kappa_err=bke, n_kappa=bk * bk / p[2] / SR2AM,
                         n_kappa_err=bk * bk / p[2] / SR2AM * np.hypot(2 * bke / bk, np.sqrt(cp[2, 2]) / p[2]),
                         n_kappa_plateau=bk * bk / ft["plateau"] / SR2AM,
                         b_response=b, b_response_err=be, b_auto=float(np.sqrt(p[1])),
                         N=float(p[2]), N_err=float(np.sqrt(cp[2, 2])), N_plateau=ft["plateau"],
                         n_response=b * b / p[2] / SR2AM, n_response_err=b * b / p[2] / SR2AM * np.hypot(2 * be / b, np.sqrt(cp[2, 2]) / p[2]),
                         n_auto=float(p[1] / p[2] / SR2AM), n_auto_err=float(p[1] / p[2] / SR2AM * np.sqrt(g @ cp @ g)),
                         n_response_plateau=b * b / ft["plateau"] / SR2AM,
                         shot_from_cross=rn, inv_n_cross=x * SR2AM, inv_n_cross_err=xe * SR2AM,
                         n_cross=(1 / (x * SR2AM) if x > 0 else None)))
    idx = [SP.z0.index(z) for z in z0s]
    cl = S["cl_mm"][ir][np.ix_(idx, idx)][:, :, hi].sum(-1)
    rho = cl / np.sqrt(np.outer(np.diag(cl), np.diag(cl)))
    assert np.linalg.eigvalsh(rho).min() > 0
    b, bk, bke = (np.array([r[k] for r in rows]) for k in ("b_response", "b_kappa", "b_kappa_err"))
    N, Ne, Np = (np.array([r[k] for r in rows]) for k in ("N", "N_err", "N_plateau"))
    mat = lambda n: rho * np.sqrt(np.outer(n, n))
    tot = {}
    for label, bb, nn in (("kappa", bk, N), ("response", b, N), ("auto", np.array([r["b_auto"] for r in rows]), N), ("kappa_plateau", bk, Np)):
        t, w, nat, free = total(bb, mat(nn))
        tot[label] = dict(n=t / SR2AM, weights=w.tolist(), n_weights_by_density=nat / SR2AM, n_weights_of_either_sign=free / SR2AM,
                          sum=float((bb * bb / nn).sum() / SR2AM))
    draws, sums = [], []
    while len(draws) < NDRAW:
        nd = N + Ne * rng.standard_normal(len(N))
        if np.any(nd <= 0) or np.any(nd > Np):
            continue
        bd = bk + bke * rng.standard_normal(len(bk))
        draws.append(total(bd, mat(nd))[0] / SR2AM)
        sums.append((bd * bd / nd).sum() / SR2AM)
    tot["kappa"]["n_16_50_84"] = np.percentile(draws, [16, 50, 84]).tolist()
    tot["kappa"]["sum_16_50_84"] = np.percentile(sums, [16, 50, 84]).tolist()
    area = float(S["area_deg2"][list(S["configs"]).index("all")])
    for t in tot.values():
        t["sources"] = t["n"] * 3600 * area
    return dict(name=name, area_deg2=area, windows=rows, noise_correlation=rho.tolist(), total=tot)


def bar(ax, x, v, e, **kw):
    """Point at 1 / v with the interval 1 / (v + e) to 1 / (v - e); a lower limit with an arrow when v - e <= 0."""
    if v + e <= 0:
        return
    lo = 1 / (v + e)
    if v - e > 0:
        ax.errorbar([x], [1 / v], [[1 / v - lo], [1 / (v - e) - 1 / v]], lw=0, **kw)
    else:
        if v > 0:
            ax.plot([x], [1 / v], marker=kw["fmt"], ms=kw["ms"], color=kw["color"], lw=0, zorder=kw["zorder"])
        ax.plot([x], [lo], marker="_", ms=5, color=kw["color"], mew=0.9, zorder=kw["zorder"])
        ax.annotate("", (x, max(lo * 2.3, 2.0 / v if v > 0 else 0)), (x, lo), arrowprops=dict(arrowstyle="-|>", color=kw["color"], lw=kw["elinewidth"], mutation_scale=5), zorder=kw["zorder"])


def figure(out, paths):
    fig = plt.figure(figsize=(C.WIDTH, 2.9))
    ax = fig.add_axes([0.085, 0.14, 0.905, 0.72])
    pos, lab, x0 = [], [], 0
    for s in out["sets"]:
        rows = s["windows"]
        x = x0 + np.arange(len(rows))
        pos += list(x)
        lab += [f"{r['z0']:.1f}" for r in rows]
        ax.plot(x - 0.2, [r["n_auto"] for r in rows], "s", ms=3.0, mfc="white", mec=C.INK2, mew=0.7, zorder=4)
        for xx, r in zip(x, rows):
            bar(ax, xx, 1 / r["n_kappa"], r["n_kappa_err"] / r["n_kappa"] ** 2, fmt="o", ms=3.6, color=C.BLUE, elinewidth=0.8, zorder=5)
        t = s["total"]["kappa"]
        a, b = x[0] - 0.45, x[-1] + 0.45
        ax.fill_between([a, b], t["n_16_50_84"][0], t["n_16_50_84"][2], color=C.BLUE, alpha=0.13, lw=0, zorder=1)
        ax.plot([a, b], [t["n"], t["n"]], color=C.BLUE, lw=1.3, zorder=2)
        ax.plot([a, b], [t["sum"], t["sum"]], color=C.BLUE, lw=0.8, ls=(0, (3, 2)), zorder=2)
        ax.text(b, t["sum"] * 1.1, f"sum {t['sum']:.1f}", ha="right", va="bottom", fontsize=6.5, color=C.BLUE)
        ax.text(a, t["n_16_50_84"][0] / 1.08, f"together {t['n']:.1f}", ha="left", va="top", fontsize=6.5, color=C.BLUE)
        x0 = x[-1] + 2
    ax.set(yscale="log", ylim=(0.012, 6), xticks=pos, xticklabels=lab, xlim=(-0.8, pos[-1] + 0.8), xlabel=r"window centre $z_0$",
           ylabel=r"$n_{\rm eff}$ at unit bias  [arcmin$^{-2}$]")
    ax.set_yticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    ax.grid(axis="x", visible=False)
    h = [plt.Line2D([], [], color=C.BLUE, marker="o", ms=3.6, lw=0.8, label="bias from the CMB lensing cross-spectrum"),
         plt.Line2D([], [], marker="s", ms=3.0, mfc="white", mec=C.INK2, mew=0.7, lw=0, label="bias from the clustering of the map spectrum"),
         plt.Line2D([], [], color=C.BLUE, lw=1.3, label="windows together, shared white parts"),
         plt.Line2D([], [], color=C.BLUE, lw=0.8, ls=(0, (3, 2)), label="sum of the windows")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.075, 1.0), ncol=2, fontsize=6.8, handlelength=1.8, columnspacing=2.0, labelspacing=0.3)
    for path in paths:
        fig.savefig(path, dpi=220)
        print("wrote", path)
    plt.close(fig)


def main():
    th = S8.Theory()
    rng = np.random.default_rng(1)
    out = dict(unit="per arcmin^2, unit bias", run=RUN, sets=[one_set(n, s, z, th, rng) for n, s, z in SETS])
    for s in out["sets"]:
        print(f"== {s['name']}")
        for r in s["windows"]:
            print(f"  z0 {r['z0']:.1f}: b from kappa {r['b_kappa']:.4f} +- {r['b_kappa_err']:.4f} (DESI response {r['b_response']:.4f}, auto-spectrum {r['b_auto']:.4f}); "
                  f"N {r['N']:.3e} +- {r['N_err']:.1e} (level at l > 900: {r['N_plateau']:.3e}); n = {r['n_kappa']:.3f} +- {r['n_kappa_err']:.3f}; "
                  f"with the response bias {r['n_response']:.3f}; auto-spectrum alone {r['n_auto']:.3f}; noise = level at l > 900: {r['n_kappa_plateau']:.3f}")
        for k, t in s["total"].items():
            e = (f"; draws 16/50/84%: " + "/".join(f"{v:.2f}" for v in t["n_16_50_84"]) + "; sum " + "/".join(f"{v:.2f}" for v in t["sum_16_50_84"])) if "n_16_50_84" in t else ""
            print(f"  total, {k}: together {t['n']:.2f}, weights by density {t['n_weights_by_density']:.2f}, weights of either sign {t['n_weights_of_either_sign']:.2f}, sum {t['sum']:.2f}{e}; weights " + " ".join(f"{w:+.2f}" for w in t["weights"]))
    out["sources_total"] = sum(s["total"]["kappa"]["sources"] for s in out["sets"])
    print("area %.0f deg2; effective number of unit-bias sources: " % out["sets"][0]["area_deg2"]
          + " + ".join(f"{s['total']['kappa']['sources']:.3g}" for s in out["sets"]) + f" = {out['sources_total']:.3g}")
    json.dump(out, open(os.path.join(C.S8D, "effective_density.json"), "w"), indent=1)
    figure(out, [os.path.join(C.S8D, "..", "effective_density.png"), os.path.join(C.OUT, "neff.pdf")])


if __name__ == "__main__":
    main()
