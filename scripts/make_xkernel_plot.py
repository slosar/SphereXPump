"""Redshift response of the production maps from the window grid shared by all DESI tracers
(spherexpump.nn.xkernel), locally:

    python scripts/make_xkernel_plot.py <directory with xkernel_fit_<ztag>.npz> <output directory> \
        [lam0ft_s0=no penalty,lam3ft_s0=penalty λ = 3] [train|val] [lin|all]

Per window of the production set and per map: the response to matter per unit redshift, averaged over the
selection of each grid window (sigma 0.05, centres 0.1 apart), from the bands below k = 0.15 h/Mpc at the
redshift of the grid window ("lin") or from all bands of the loss. Estimators (xkernel.py): BGS, LRG and
quasars through their own noise-subtracted auto-spectrum; the ELGs through their cross-spectrum with the
quasars, which needs neither the ELG shot noise nor the ELG bias. The line is the mean of the tracers at each
redshift weighted with the inverse jackknife variance, without the LRGs where ELGs or quasars exist (z >= 0.9):
the maps contain the LRGs themselves, so the LRG points are upper limits. A panel is scaled so that the Gaussian fitted to the unpenalised
map (the window of the target convolved with the grid window) has height 1. The quasars (and ELGs) far above a
window show a negative floor of the size expected from their magnification by the matter in the window; it is
part of what is plotted (summary: "far_mean"). Writes prod_04_response_<split>.png,
prod_05_tracers.png (the tracers against each other, from the file with the largest lmax) and
xkernel_summary_<split>.json next to the fit files.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spherexpump.nn import xkernel as XK  # noqa: E402

SER = ["#2a78d6", "#eb6834"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.2, "legend.frameon": False, "figure.facecolor": "white",
})
LABEL = {"BGS_BRIGHT": "BGS Bright", "LRG": "LRG", "ELG_LOPnotqso": "ELG (through the quasars)", "QSO": "quasars"}
MARK = {"BGS_BRIGHT": "o", "LRG": "s", "ELG_LOPnotqso": "^", "QSO": "D"}
HOW = {"BGS_BRIGHT": "S", "LRG": "S", "ELG_LOPnotqso": "XQSO", "QSO": "S"}


def jk(x):
    return np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))


def legs(F, sp, bn):
    """Per tracer: z, response [nmaps, n], jackknife samples [ncell, nmaps, n], with the estimator of HOW. Each map
    is divided by one number, its rms over all bands of the loss on the quasar footprint. (Until 2026-11-30 the
    rms was taken over the bands of each grid window, which changes with redshift for the "lin" bands and so
    distorted the shape: points far above a low-redshift window came out too small.)"""
    tr = [str(x) for x in F["tracers"]]
    R, J = XK.responses(F, sp, bn), XK.responses(F, sp, bn, jk=True)
    q = int(np.flatnonzero(F["sl_tr"] == tr.index("QSO"))[0])
    rms, rms_j = np.sqrt(F[f"{sp}_all_mm"][:, q]), np.sqrt(F[f"{sp}_all_mm_jk"][:, :, q].astype(np.float64))
    out = {}
    for t, name in enumerate(tr):
        how = HOW[name]
        how = f"X{tr.index(how[1:])}" if how.startswith("X") else how
        m = (F["sl_tr"] == t) & F["ok"] & np.isfinite(R[how][0])
        out[name] = (F["sl_z"][m], R[how][:, m] / rms[:, None], J[how][:, :, m] / rms_j[:, :, None])
    return out


def combine(L):
    """One value per grid redshift: the mean over the tracers weighted with the inverse jackknife variance of the
    first map. Where ELG or quasar windows exist, the LRG windows are left out: the maps are partly made of the
    LRGs themselves, which adds shot noise to their cross-spectrum (the LRG points lie 7 to 50% above the others
    at z = 0.9 and 1.0), while ELGs and quasars are not seen individually (their two estimates agree).
    Returns z, R [nmaps, nz], samples [ncell, nmaps, nz]."""
    clean = np.round(np.concatenate([L[t][0] for t in ("ELG_LOPnotqso", "QSO") if t in L]), 3)
    zs = np.unique(np.round(np.concatenate([v[0] for v in L.values()]), 3))
    nm, nc = next(iter(L.values()))[1].shape[0], next(iter(L.values()))[2].shape[0]
    R, J, W = np.zeros((nm, len(zs))), np.zeros((nc, nm, len(zs))), np.zeros(len(zs))
    for name, (z, r, j) in L.items():
        use = ~np.isin(np.round(z, 3), clean) if name == "LRG" else np.ones(len(z), bool)
        i = np.searchsorted(zs, np.round(z[use], 3))
        w = 1.0 / np.maximum(jk(j[:, 0][:, use]), 1e-300) ** 2
        R[:, i] += w * r[:, use]
        J[:, :, i] += w * j[:, :, use]
        W[i] += w
    return zs, R / W, J / W


AREA = {"train": "training area", "val": "validation area", "test": "held-out area", "all": "all three areas"}


def main():
    d, outdir = sys.argv[1], sys.argv[2]
    pairs = [x.split("=", 1) for x in (sys.argv[3] if len(sys.argv) > 3 else "lam0ft_s0=no penalty,lam3ft_s0=penalty λ = 3").split(",")]
    split = sys.argv[4] if len(sys.argv) > 4 else "train"
    bands = sys.argv[5] if len(sys.argv) > 5 else "lin"
    files = sorted(glob.glob(os.path.join(d, "xkernel_fit_z*.npz")))
    ncol = 5
    nrow = int(np.ceil(len(files) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(13.5, 2.7 * nrow + 0.7), constrained_layout=True, squeeze=False)
    for ax in axs.ravel()[len(files):]:
        ax.set_visible(False)
    res = {}
    for n, f in enumerate(files):
        F, ax = np.load(f), axs.ravel()[n]
        z0, sig = float(F["z0"]), float(F["sigma_z"])
        bn = bands
        maps = [str(x) for x in F["maps"]]
        idx = [maps.index(r) for r, _ in pairs]
        L = legs(F, split, bn)
        zs, R, J = combine(L)
        sg = np.hypot(sig, float(F["sigw"]))                          # target window seen through the grid windows
        g = np.exp(-0.5 * ((zs - z0) / sg) ** 2)
        w = 1.0 / jk(J[:, idx[0]]) ** 2
        fitA = lambda r: (w * g * r).sum(-1) / (w * g * g).sum()
        A = fitA(R[idx[0]])
        far_from = max(0.5, 4 * sg)
        inw, far = np.abs(zs - z0) < 2 * sg, zs > z0 + far_from - 1e-6
        near = ~inw & (np.abs(zs - z0) < far_from - 1e-6)
        res[f"{z0:.1f}"] = {"sigma_z": sig, "bands": bn, "z": zs.tolist(), "far_from": z0 + far_from}
        for c, (i, (r, lab)) in enumerate(zip(idx, pairs)):
            for name, (z, rr, jj) in L.items():
                ax.errorbar(z, rr[i] / A, jk(jj[:, i]) / A, color=SER[c], marker=MARK[name], ms=3.2, mfc="white", mew=0.8, lw=0, elinewidth=0.6,
                            zorder=3 + c, alpha=0.9)
            ax.plot(zs, R[i] / A, color=SER[c], lw=1.3, zorder=2 + c)
            sm = lambda m, f=np.sum: [float(f(R[i][m]) / A), float(jk(f(J[:, i][:, m], axis=1)) / A)] if m.any() else [float("nan")] * 2
            res[f"{z0:.1f}"][r] = {"R": (R[i] / A).tolist(), "err": (jk(J[:, i]) / A).tolist(), "inside": sm(inw), "near": sm(near),
                                   "far_mean": sm(far, np.mean), "height": [float(fitA(R[i]) / A), float(jk(fitA(J[:, i])) / A)]}
        zf = np.linspace(0, 3.0, 400)
        ax.plot(zf, np.exp(-0.5 * ((zf - z0) / sg) ** 2), color=INK2, lw=1.0, ls=(0, (4, 2)), zorder=1)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"z0 = {z0:.1f}, σ_z = {sig:.2f}", loc="left")
        ax.set_xlim(0, min(3.0, max(1.6, z0 + 1.2, z0 + 3.2 * sig)))
        ax.set_ylim(-0.45, 1.45)
    h = [plt.Line2D([], [], color=SER[c], lw=1.6, label=lab) for c, (_, lab) in enumerate(pairs)]
    h += [plt.Line2D([], [], color=INK2, marker=MARK[t], mfc="white", lw=0, ms=4.5, label=LABEL[t]) for t in MARK]
    h += [plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (4, 2)), label="window of the target")]
    fig.legend(handles=h, loc="outside lower center", ncol=7, fontsize=8.5)
    for ax in axs[-1]:
        ax.set_xlabel("redshift")
    for ax in axs[:, 0]:
        ax.set_ylabel("response to matter per unit z (scaled)")
    what = "k < 0.15 h/Mpc at each redshift" if bands == "lin" else "all bands of the loss"
    fig.suptitle(f"Response of the production maps to matter against redshift, {AREA.get(split, split)}, {what}; "
                 "grid windows of σ = 0.05; errors: jackknife over cells", fontsize=9.5, x=0.01, ha="left")
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"prod_04_response_{split}{'' if bands == 'lin' else '_' + bands}.png"))
    plt.close(fig)
    json.dump(res, open(os.path.join(d, f"xkernel_summary_{split}{'' if bands == 'lin' else '_' + bands}.json"), "w"), indent=1)
    print(f"{split} area, bands {bands}: response summed inside 2 sigma of the window | outside it up to max(0.5, 4 sigma) away | mean beyond that, "
          "above the window | height of the fitted Gaussian; runs: " + ", ".join(l for _, l in pairs))
    for z0, v in res.items():
        print(f"{z0:>5s}  " + "   ||   ".join(
            f"{v[r]['inside'][0]:+5.2f}±{v[r]['inside'][1]:4.2f} | {v[r]['near'][0]:+5.2f}±{v[r]['near'][1]:4.2f} | {v[r]['far_mean'][0]:+6.3f}±{v[r]['far_mean'][1]:5.3f} | "
            f"{v[r]['height'][0]:4.2f}±{v[r]['height'][1]:4.2f}" for r, _ in pairs))

    # ---- the tracers against each other, from the file with the largest lmax
    F = np.load(max(files, key=lambda f: int(np.load(f)["lmax"])))
    tr = [str(x) for x in F["tracers"]]
    st, sz, I = F["sl_tr"], F["sl_z"], F["I"]
    b = XK.bias_at(tr, st, sz)
    PAIRS = [("ELG_LOPnotqso", "LRG"), ("ELG_LOPnotqso", "QSO"), ("QSO", "LRG")]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.3), constrained_layout=True, sharey=False)
    T = {}
    for ax, (a_, b_) in zip(axs, PAIRS):
        t, t2 = tr.index(a_), tr.index(b_)
        for c, bn in enumerate(("lin", "all")):
            X, S = F[f"{split}_{bn}_X"], F[f"{split}_{bn}_S"]
            Xj, Sj = F[f"{split}_{bn}_X_jk"].astype(float), F[f"{split}_{bn}_S_jk"].astype(float)
            j = np.flatnonzero((st == t) & np.isfinite(X[t2]))
            k = np.array([np.flatnonzero((st == t2) & np.isclose(sz, sz[i]))[0] for i in j])
            fr = lambda X_, S_: X_[..., t2, j] / S_[..., k] * I[t2, k] / I[t2, j]
            r, e = fr(X, S), jk(fr(Xj, Sj))
            ax.errorbar(sz[j] + 0.008 * (c - 0.5), r, e, color=SER[c], marker="o", ms=4, lw=0, elinewidth=1.0,
                        label="k < 0.15 h/Mpc" if bn == "lin" else "all bands, k < 0.4 h/Mpc")
            T[f"{a_}/{b_} {bn}"] = {"z": sz[j].tolist(), "ratio": r.tolist(), "err": e.tolist(), "stored": (b[j] / b[k]).tolist()}
        ax.plot(sz[j], b[j] / b[k], color=INK2, lw=1.2, ls=(0, (4, 2)), label="from the auto-spectra (desi_bias.json)")
        ax.set(xlabel="redshift", title=f"b({LABEL[a_].split(' (')[0]}) / b({LABEL[b_].split(' (')[0]})")
        ax.set_xlim(0.82, 1.58 if b_ == "QSO" else 1.08)
    axs[0].legend(fontsize=8, loc="best")
    axs[0].set_ylabel("bias ratio from the cross-spectrum")
    fig.suptitle(f"DESI tracers against each other on the same redshift windows (σ = 0.05), l ≤ {int(F['lmax'])}, "
                 f"{AREA.get(split, split)}", fontsize=9.5, x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "prod_05_tracers.png"))
    json.dump(T, open(os.path.join(d, f"tracers_{split}.json"), "w"), indent=1)
    for k_, v in T.items():
        print(f"{k_:28s} z {np.round(v['z'], 1).tolist()}  ratio {np.round(v['ratio'], 3).tolist()} ± {np.round(v['err'], 3).tolist()}  stored {np.round(v['stored'], 3).tolist()}")


if __name__ == "__main__":
    main()
