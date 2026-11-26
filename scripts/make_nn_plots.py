"""Plots of the network runs, made locally.

    python scripts/make_nn_plots.py <dir with analysis_*.json, lowres_*.npz, <ztag>_<run>/history.json> <out dir> [ztag]
"""
import json
import os
import sys

import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
DIV = LinearSegmentedColormap.from_list("div", ["#0d3d78", "#2a78d6", "#e8e7e3", "#eb6834", "#8a2e0b"])
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "legend.frameon": False, "figure.facecolor": "white",
})
# colour follows the map, in every figure
LABEL = {"cnn": "network", "linear": "linear in the spectrum", "null": "network, spectra zeroed",
         "photoz_z21": "LS photo-z counts, z < 21", "photoz_z22": "LS photo-z counts, z < 22",
         "cnn_flag": "network + OUTLIER bit", "null_flag": "spectra zeroed + OUTLIER bit",
         "outlier_frac": "OUTLIER fraction per block (no network)",
         "shuffle": "network, tiles shuffled", "shuffle_flag": "network + OUTLIER bit, tiles shuffled"}
COLOR = {"cnn": SER[0], "linear": SER[1], "null": SER[2], "photoz_z21": SER[3], "photoz_z22": SER[4],
         "cnn_flag": SER[6], "null_flag": SER[7], "outlier_frac": SER[5], "shuffle": SER[5], "shuffle_flag": SER[4]}


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def training(src, out, zt, runs):
    ncol = min(4, len(runs))
    nrow = int(np.ceil(len(runs) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.3 * nrow), squeeze=False, sharey=True)
    for ax in axs.ravel()[len(runs):]:
        ax.set_visible(False)
    for ax, r in zip(axs.ravel(), runs):
        h = json.load(open(os.path.join(src, f"{zt}_{r}", "history.json")))
        f = json.load(open(os.path.join(src, f"{zt}_{r}", "final.json")))
        s = [x["step"] for x in h]
        ax.plot(s, [x["train"]["score"] for x in h], color=INK2, label="train (70%)")
        ax.plot(s, [x["val"]["score"] for x in h], color=COLOR[r], label="validation (10%)")
        ax.axvline(f["best_step"], color=GRID, lw=1)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"{LABEL[r]}\nkept step {f['best_step']}, test {f['test']['score']:+.3f}", fontsize=9)
        ax.set_xlabel("optimiser step")
        ax.legend(loc="upper left" if f["test"]["score"] < 0.5 else "lower right", fontsize=8)
    for row in axs:
        row[0].set_ylabel("band-averaged correlation")
    save(fig, out, f"nn_01_training_{zt}.png")


def bands(A, out, zt, names, fname, title):
    e = np.array(A["edges"])
    lc = 0.5 * (e[:-1] + e[1:] - 1)
    chi = A["info"]["chi_mpc_h"]
    names = [n for n in names if n in A["maps"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.plot(lc, A["ceiling"]["test"], color=INK2, ls="--", lw=1.2, label="noiseless tracer of the LRG field (target shot noise)")
    off = np.linspace(-5, 5, len(names)) if len(names) > 1 else [0]
    for o, name in zip(off, names):
        t = A["maps"][name]["test"]
        ax.errorbar(lc + o, t["r"], t["r_err"], color=COLOR.get(name, INK), marker="o", ms=4, lw=1.4, capsize=2,
                    label=f"{LABEL.get(name, name)}: {t['score']:+.3f} ± {t['score_err']:.3f}")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylim(min(-0.1, ax.get_ylim()[0]), 1.0)
    ax.set_xlabel("multipole ℓ")
    ax.set_ylabel("correlation with DESI LRG, test area")
    ax.set_title(f"{title}\nheld-out 20% of the sky, z0 = {A['info']['z0']}, σz = {A['info']['sigma_z']}; "
                 f"errors: jackknife over {A['n_test_cells']} cells")
    sec = ax.secondary_xaxis("top", functions=(lambda l: l / chi, lambda k: k * chi))
    sec.set_xlabel("k = ℓ / χ  [h / Mpc]")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8)
    save(fig, out, fname)


def maps(src, out, zt, name="cnn"):
    """A 40 x 24 degree piece of the northern cap: target and network map, smoothed to 0.7 degrees."""
    L = np.load(os.path.join(src, f"lowres_{zt}.npz"))
    if name not in L:
        return
    w = L["weight"]
    ok = w > 0.3 * np.median(w[w > 0])
    fwhm = np.radians(0.7)
    den = np.maximum(hp.smoothing(hp.reorder(ok.astype(float), n2r=True), fwhm=fwhm), 1e-3)
    fig = plt.figure(figsize=(11, 7.6))
    for i, (key, title) in enumerate([("target", "DESI LRG target, (D − R) / R"), (name, LABEL[name] + " on SPHEREx spectra")]):
        m = hp.reorder(np.where(ok, L[key], 0.0).astype(np.float64), n2r=True)
        good = hp.reorder(ok, n2r=True)
        m[good] -= m[good].mean()
        sm = hp.smoothing(m, fwhm=fwhm) / den
        sm /= sm[good].std()
        sm[~good] = hp.UNSEEN
        hp.cartview(sm, fig=fig.number, sub=(2, 1, i + 1), cmap=DIV, min=-2.5, max=2.5, rot=(190, 3, 0),
                    lonra=[-20, 20], latra=[-12, 12], title=title + " (0.7° smoothing, in units of its rms)",
                    badcolor="white", cbar=False, notext=True)
    fig.suptitle("RA 170° to 210° (east left), Dec −9° to +15°; the area contains train, validation and test cells",
                 y=1.0, color=INK2, fontsize=9)
    fig.savefig(os.path.join(out, f"nn_03_maps_{zt}.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"nn_03_maps_{zt}.png")


def jk_err(x):
    n = x.shape[0]
    return np.sqrt((n - 1) / n * ((x - x.mean(0)) ** 2).sum(0))


def pz(src, out, zt, A):
    """Redshift kernels from fine DESI slices (spherexpump/nn/kernel.py, kernel_fit_<zt>.npz)
    against the target n(z). Every kernel is divided by its sum over the LRG slices times dz."""
    path = os.path.join(src, f"kernel_fit_{zt}.npz")
    if not os.path.exists(path):
        return
    F = np.load(path)
    z0, sig = A["info"]["z0"], A["info"]["sigma_z"]
    L, Bg = "LRG", "BGS_BRIGHT"
    ze = F[f"{L}_z_edges"]
    dz, zc = ze[1] - ze[0], 0.5 * (ze[1:] + ze[:-1])
    has_b = f"{Bg}_maps" in F
    summary = {}

    def kern(tr, sp, name, shot=0):
        """Kernel per unit z and its jackknife error, in units of the map's sum over the LRG slices."""
        i = list(F[f"{tr}_maps"]).index(name)
        il = list(F[f"{L}_maps"]).index(name)
        if tr == L:
            k, jk = F[f"{L}_{sp}_K{shot}"][il], F[f"{L}_{sp}_J{shot}"][:, il].astype(float)
            return k / (k.sum() * dz), jk_err(jk / (jk.sum(-1, keepdims=True) * dz))
        n = F[f"{L}_{sp}_K{shot}"][il].sum() * dz
        return F[f"{tr}_{sp}_K{shot}"][i] / n, jk_err(F[f"{tr}_{sp}_J{shot}"][:, i].astype(float)) / n

    def stats(sp, name, shot=0):
        i = list(F[f"{L}_maps"]).index(name)

        def f(k):
            p_ = k / k.sum(-1, keepdims=True)
            mean = (p_ * zc).sum(-1)
            return np.stack([mean, p_[..., (zc > z0 - 2 * sig) & (zc < z0 + 2 * sig)].sum(-1), p_[..., zc > 0.7].sum(-1),
                             p_.max(-1) / dz], -1)
        return f(F[f"{L}_{sp}_K{shot}"][i]), jk_err(f(F[f"{L}_{sp}_J{shot}"][:, i].astype(float)))

    def points(ax, name, sp="test", shot=0, off=0.0, label=None, both=True, **kw):
        y, e = kern(L, sp, name, shot)
        st = dict(color=COLOR[name], ms=4, lw=0, elinewidth=1.1, capsize=1.5)
        st.update(kw)
        ax.errorbar(zc + off, y, e, marker="o", label=label or LABEL[name], **st)
        if has_b and both and name in F[f"{Bg}_maps"]:
            ok = F[f"{Bg}_ok"]
            zb = 0.5 * (F[f"{Bg}_z_edges"][1:] + F[f"{Bg}_z_edges"][:-1])
            y, e = kern(Bg, sp, name, shot)
            ax.errorbar(zb[ok] + off, y[ok], e[ok], marker="s", mfc="white", **st)

    fig = plt.figure(figsize=(11.5, 8.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    axa, axb, axc = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    zf, nz = F[f"{L}_zfine"], F[f"{L}_target_pz"]
    for ax in (axa, axb, axc):
        ax.fill_between(zf, nz, color=GRID, lw=0, label="target n(z): LRG dN/dz × window")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axvline(ze[0], color=INK2, lw=0.6, ls=":")
        ax.set_xlim(0.0 if has_b else ze[0] - 0.02, ze[-1] + 0.01)
        ax.set_xlabel("redshift of the DESI slice")
    # (a) the network
    y, _ = kern(L, "train", "cnn")
    axa.stairs(y, ze, color=INK2, lw=1.1, label="network, training area (LRG slices)")
    points(axa, "cnn", label="network, held-out test area (LRG slices)", ms=5)
    axa.errorbar([], [], [], marker="s", mfc="white", color=COLOR["cnn"], ms=5, lw=0, elinewidth=1.1,
                 label="same, DESI BGS Bright slices (per unit BGS overdensity, same scale)")
    y, _ = kern(L, "test", "target")
    axa.plot(zc, y, color=INK, lw=0, marker="x", ms=4, label="target map through the same fit (check)")
    axa.set_title("Redshift kernel of the network map")
    axa.set_ylabel("kernel per unit z")
    axa.legend(fontsize=8, loc="upper right")
    # (b) other maps
    names = [n for n in ("cnn_flag", "photoz_z21", "linear") if n in F[f"{L}_maps"]]
    for o, n in zip(np.linspace(-0.005, 0.005, len(names)), names):
        points(axb, n, off=o, both=(n != "linear"))       # the linear map is too noisy on the BGS slices
    axb.set_ylim(axa.get_ylim())
    axb.set_title("Other maps, test area (circles: LRG slices, squares: BGS Bright)")
    axb.set_ylabel("kernel per unit z")
    axb.legend(fontsize=7.5, loc="upper right")
    # (c) checks: the other convention and the null
    points(axc, "cnn", shot=1, both=False, label="network, slice shot noise subtracted", mfc="white")
    ic = list(F[f"{L}_maps"]).index("cnn")
    ref = F[f"{L}_test_K0"][ic].sum() * dz / F[f"{L}_test_rms"][ic]          # per unit map rms, the network's scale
    for o, n in zip((-0.004, 0.004), ("shuffle", "shuffle_flag")):
        if n in F[f"{L}_maps"]:
            i = list(F[f"{L}_maps"]).index(n)
            k, e = F[f"{L}_test_K0"][i] / F[f"{L}_test_rms"][i], jk_err(F[f"{L}_test_J0"][:, i].astype(float)) / F[f"{L}_test_rms"][i]
            axc.errorbar(zc + o, k / ref, e / ref, color=COLOR[n], marker="o", ms=3.5, lw=0, elinewidth=1.1, capsize=1.5,
                         label=LABEL[n] + " (null)")
            summary[f"null_{n}_chi2"] = float(((k / e) ** 2).sum())
    axc.set_xlim(ze[0] - 0.02, ze[-1] + 0.01)
    axc.set_ylim(axa.get_ylim())
    axc.set_title("Checks on LRG slices, test area")
    axc.legend(fontsize=7.5, loc="upper right")
    fig.suptitle(f"DESI slices of width {dz:.2f}, 30 ≤ ℓ ≤ {A['info']['lmax']}; target z0 = {z0}, σz = {sig}; every kernel divided by its "
                 f"integral over 0.4 < z < 1.1;\nerrors: jackknife over the cells of the area ({len(F[f'{L}_test_cells'])} in the test area)",
                 y=0.995, fontsize=9, color=INK2)
    save(fig, out, f"nn_05_pz_{zt}.png")

    g = F[f"{L}_g"]
    summary["target"] = dict(mean=float((g * zc).sum()), core=float(g[(zc > z0 - 2 * sig) & (zc < z0 + 2 * sig)].sum()),
                             above07=float(g[zc > 0.7].sum()), peak=float(nz.max()))
    for n in F[f"{L}_maps"]:
        if n in ("target", "shuffle", "shuffle_flag"):
            continue
        for sp in ("test", "train"):
            for shot in (0, 1):
                v, e = stats(sp, n, shot)
                summary[f"{n}_{sp}_shot{shot}"] = dict(zip(["mean", "core", "above07", "peak"], [f"{a:.3f} ± {b:.3f}" for a, b in zip(v, e)]))
    if has_b:
        ok = F[f"{Bg}_ok"]
        zb = 0.5 * (F[f"{Bg}_z_edges"][1:] + F[f"{Bg}_z_edges"][:-1])
        lo = ok & (zb < 0.36)
        for n in F[f"{Bg}_maps"]:
            if n.startswith("shuffle"):
                continue
            i, il = list(F[f"{Bg}_maps"]).index(n), list(F[f"{L}_maps"]).index(n)
            nrm = F[f"{L}_test_K0"][il].sum()
            summary[f"{n}_bgs_below036"] = (f"{F[f'{Bg}_test_K0'][i][lo].sum() / nrm:.3f} ± "
                                             f"{jk_err(F[f'{Bg}_test_J0'][:, i][:, lo].astype(float).sum(-1)) / nrm:.3f}")
            hi = ok & (zb > 0.4)
            summary[f"{n}_bgs_040_048"] = (f"{F[f'{Bg}_test_K0'][i][hi].sum() / nrm:.3f} ± "
                                            f"{jk_err(F[f'{Bg}_test_J0'][:, i][:, hi].astype(float).sum(-1)) / nrm:.3f}")
            summary[f"{n}_lrg_040_048"] = float(F[f"{L}_test_K0"][il][:int(hi.sum())].sum() / nrm)
    json.dump(summary, open(os.path.join(src, f"kernel_summary_{zt}.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


def lensing(src, out, zt, A):
    """Cross-spectra with Planck PR4 lensing on the training area and on the rest of the sky
    (spherexpump/nn/lensing.py), against the prediction from the redshift kernel."""
    path, kpath = os.path.join(src, f"lensing_{zt}.npz"), os.path.join(src, f"kernel_fit_{zt}.npz")
    if not (os.path.exists(path) and os.path.exists(kpath)):
        return
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from spherexpump.nn.lensing import Lensing, amplitude, predict, shells
    F = np.load(kpath)
    if "LRG_train_slice_cl" in F:                              # top-hat slices: bias from their own auto-spectra
        ck, bias, _ = predict(F["LRG_z_edges"], F["LRG_train_slice_cl"], F["nmodes"], F["edges"], F["LRG_ok"])
    else:                                                      # Gaussian windows: the kernel is given on bins, b(z) from bias.py
        cth, lcmb = shells(F["LRG_z_edges"], F["nmodes"], F["edges"])
        bias = np.where(F["LRG_ok"], F["LRG_bias"], 0.0)
        ck = (bias * lcmb)[:, None] * cth
    e_ = F["edges"]
    lc = 0.5 * (e_[:-1] + e_[1:] - 1)
    have = np.load(path).files
    D = {d: Lensing(path, d) for d in ("train", "heldout", "outside", "rest", "outside_ls", "outside_nols") if d + "_G" in have}
    kmaps = list(F["LRG_maps"])
    AREA = {"train": ("training area", SER[0], "o"), "rest": ("everything else", SER[1], "s"),
            "heldout": ("held-out\nDESI area", SER[2], "D"), "outside": ("outside the\nDESI area", SER[3], "^"),
            "outside_ls": ("outside DESI,\nLS imaging", SER[4], "v"), "outside_nols": ("no LS\nimaging", SER[6], "P")}
    deg2 = {d: D[d].fsky * 41252.96 for d in D}
    summary = {"area_deg2": deg2, "slice_bias": bias.tolist()}
    runs = [n for n in ("cnn", "cnn_flag") if n in D["train"].names]
    fig, axs = plt.subplots(2, len(runs), figsize=(5.6 * len(runs), 7.6), squeeze=False,
                            gridspec_kw={"height_ratios": [1.5, 1]})
    for col, name in enumerate(runs):
        i = kmaps.index(name)
        K0, K1 = F["LRG_train_K0"][i], F["LRG_train_K1"][i]
        nrm = K0.sum()                                   # the map in units of its kernel sum over the LRG slices
        pred = {0: K0 @ ck / nrm, 1: K1 @ ck / nrm}
        ax = axs[0, col]
        ax.fill_between(lc, 1e6 * lc * pred[0], 1e6 * lc * pred[1], color=GRID, lw=0, label="prediction from the kernel (range of the two conventions)")
        ax.plot(lc, 1e6 * lc * pred[0], color=INK2, lw=1.2, label="kernel with slice shot noise")
        ax.plot(lc, 1e6 * lc * pred[1], color=INK2, lw=1.2, ls="--", label="kernel, shot noise subtracted")
        ax.axhline(0, color=INK2, lw=0.6)
        res = {}
        for d in D:
            c, jk = D[d].cl("kappa", name)
            c, jk = c / nrm, jk / nrm
            e = jk_err(jk)
            res[d] = {f"amp{q}": float(amplitude(c, pred[q], e)) for q in (0, 1)}
            res[d].update({f"amp{q}_err": float(jk_err(amplitude(jk, pred[q], e))) for q in (0, 1)})
            res[d].update(cl=c.tolist(), err=e.tolist(), chi2_null=float(((c / e) ** 2).sum()))
            if d in ("train", "rest"):
                lab, colr, mk = AREA[d]
                ax.errorbar(lc + (-6 if d == "train" else 6), 1e6 * lc * c, 1e6 * lc * e, color=colr, marker=mk, ms=4.5, lw=0,
                            elinewidth=1.2, capsize=2, label=f"{lab} ({deg2[d]:.0f} deg²): "
                            f"A = {res[d]['amp0']:.2f} ± {res[d]['amp0_err']:.2f}")
        summary[name] = res
        ax.set_title(LABEL[name] + " × Planck PR4 lensing")
        ax.set_xlabel("multipole ℓ")
        ax.set_ylabel("10⁶ ℓ C$_ℓ^{κm}$  (map in units of its kernel integral)")
        ax.legend(fontsize=7.5, loc="upper right")
        # amplitudes per area, relative to the first prediction
        ax = axs[1, col]
        ax.axhline(1, color=INK2, lw=1.2)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axhspan(1, pred[1].sum() / pred[0].sum(), color=GRID, lw=0)
        ax.set_ylim(-0.1, 2.0)
        order = [d for d in ("train", "rest", "heldout", "outside", "outside_ls", "outside_nols") if d in D]
        for x, d in enumerate(order):
            lab, colr, mk = AREA[d]
            ax.errorbar([x], [res[d]["amp0"]], [res[d]["amp0_err"]], color=colr, marker=mk, ms=6, lw=0, elinewidth=1.4, capsize=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{AREA[d][0]}\n{deg2[d]:.0f} deg²" for d in order], fontsize=7)
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_ylabel("amplitude A against the prediction")
        ax.grid(axis="x", visible=False)
    # checks on the DESI area: maps whose kernel is known
    for d in ("train", "heldout"):
        c, jk = D[d].cl("kappa", "target", norm="c")
        e = jk_err(jk)
        pt = F["LRG_g"] @ ck
        summary[f"target_{d}"] = dict(amp=float(amplitude(c, pt, e)), amp_err=float(jk_err(amplitude(jk, pt, e))))
        if "photoz_z21" in kmaps:
            i = kmaps.index("photoz_z21")
            K0, K1 = F["LRG_train_K0"][i], F["LRG_train_K1"][i]
            c, jk = D[d].cl("kappa", "photoz_z21")
            e = jk_err(jk)
            summary[f"photoz_z21_{d}"] = {f"amp{q}": float(amplitude(c, K @ ck, e)) for q, K in ((0, K0), (1, K1))}
            summary[f"photoz_z21_{d}"].update({f"amp{q}_err": float(jk_err(amplitude(jk, K @ ck, e))) for q, K in ((0, K0), (1, K1))})
    fig.suptitle(f"Planck PR4 lensing × network map, 30 ≤ ℓ ≤ {A['info']['lmax']}, inside the lensing mask; errors: jackknife over NSIDE-8 cells",
                 y=0.995, fontsize=9, color=INK2)
    save(fig, out, f"nn_06_lensing_{zt}.png")
    json.dump(summary, open(os.path.join(src, f"lensing_summary_{zt}.json"), "w"), indent=1)
    for k, v in summary.items():
        if isinstance(v, dict) and isinstance(v.get("train"), dict):
            for d in v:
                print(k, d, {a: round(b, 3) for a, b in v[d].items() if not isinstance(b, list)})
        elif k != "slice_bias":
            print(k, v)
    print("slice bias", np.round(bias, 2))


def auto_lensing(src, out, zt, A):
    """Auto-spectrum of the map modelled as b^2 x (Limber, halofit, over the measured kernel as
    n(z)) + white noise; the lensing cross-spectrum predicted from that b, and its amplitude."""
    path, kpath = os.path.join(src, f"lensing_{zt}.npz"), os.path.join(src, f"kernel_fit_{zt}.npz")
    if not (os.path.exists(path) and os.path.exists(kpath)):
        return
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from spherexpump.nn.lensing import Lensing, amplitude, fit_auto, limber_nz, shells
    F = np.load(kpath)
    nm, e_ = F["nmodes"], F["edges"]
    lc = 0.5 * (e_[:-1] + e_[1:] - 1)
    cth, lcmb = shells(F["LRG_z_edges"], nm, e_)
    zb = F["BGS_BRIGHT_z_edges"]
    cthb, lcmbb = shells(zb, nm, e_)
    lo = F["BGS_BRIGHT_ok"] & (0.5 * (zb[1:] + zb[:-1]) < 0.4)
    have = np.load(path).files
    doms = [d for d in ("train", "rest", "heldout", "outside", "outside_ls", "outside_nols") if d + "_G" in have]
    D = {d: Lensing(path, d) for d in doms}
    kmaps, bmaps = list(F["LRG_maps"]), list(F["BGS_BRIGHT_maps"])
    AREA = {"train": ("training area", SER[0], "o"), "rest": ("everything else", SER[1], "s")}
    summary = {}

    def model(L, name, p, ct, lm, na="n", nx="n"):
        c, jk = L.cl(name, name, norm=na)
        e = jk_err(jk)
        x, xjk = L.cl("kappa", name, norm=nx)
        ex = jk_err(xjk)
        T, X = limber_nz(p, ct, lm)
        b2, N = fit_auto(c, T, e)
        b2j, Nj = fit_auto(jk, T, e)
        b, bj = np.sqrt(b2), np.sqrt(np.abs(b2j))
        amp = amplitude(x, b * X, ex)
        ampj = amplitude(xjk, bj[:, None] * X[None], ex)        # b and the cross-spectrum from the same jackknife sample
        res = dict(b=float(b), b_err=float(jk_err(bj)), noise=float(N), noise_err=float(jk_err(Nj)),
                   chi2=float((((c - b2 * T - N) / e) ** 2).sum()), signal_frac=(b2 * T / c).tolist(),
                   amp=float(amp), amp_err=float(jk_err(ampj)))
        return res, (c, e, x, ex, T, X, b, N)

    runs = [n for n in ("cnn_flag", "cnn") if n in D["train"].names]
    fig, axs = plt.subplots(len(runs), 2, figsize=(11.5, 4.4 * len(runs)), squeeze=False)
    for row, name in enumerate(runs):
        K = F["LRG_train_K0"][kmaps.index(name)]
        p = K / K.sum()                                          # best guess n(z): the kernel on the LRG slices
        KB = F["BGS_BRIGHT_train_K0"][bmaps.index(name)][lo]
        pe = np.concatenate([KB, K]) / (KB.sum() + K.sum())      # variant: BGS slices below z = 0.4 added
        K1 = F["LRG_train_K1"][kmaps.index(name)]
        summary[name] = {}
        axa, axk = axs[row]
        for d in doms:
            res, (c, e, x, ex, T, X, b, N) = model(D[d], name, p, cth, lcmb)
            res["amp_with_bgs"] = model(D[d], name, pe, np.concatenate([cthb[lo], cth]), np.concatenate([lcmbb[lo], lcmb]))[0]["amp"]
            res["amp_shot_subtracted_kernel"] = model(D[d], name, K1 / K1.sum(), cth, lcmb)[0]["amp"]
            res["area_deg2"] = D[d].fsky * 41252.96
            summary[name][d] = res
            if d not in AREA:
                continue
            lab, colr, mk = AREA[d]
            off = -6 if d == "train" else 6
            axa.errorbar(lc + off, c / b ** 2, e / b ** 2, color=colr, marker=mk, ms=4.5, lw=0, elinewidth=1.2, capsize=2,
                         label=f"{lab}: b = {b:.4f} ± {res['b_err']:.4f} (map units)")
            axa.plot(lc, T + N / b ** 2, color=colr, lw=1.2)
            axa.axhline(N / b ** 2, color=colr, lw=1.0, ls="--")
            if d == "train":
                axa.plot(lc, T, color=INK2, lw=1.2, label="Limber, halofit, n(z) = measured kernel")
                axk.plot(lc, 1e6 * lc * X, color=INK2, lw=1.2, label="prediction from the auto-spectrum")
            axk.errorbar(lc + off, 1e6 * lc * x / b, 1e6 * lc * ex / b, color=colr, marker=mk, ms=4.5, lw=0, elinewidth=1.2,
                         capsize=2, label=f"{lab}: A = {res['amp']:.2f} ± {res['amp_err']:.2f}")
        axa.set_yscale("log")
        axa.set_title(f"{LABEL[name]}: auto-spectrum / b² (solid: model, dashed: noise)")
        axa.set_ylabel("C$_ℓ^{mm}$ / b²")
        axk.axhline(0, color=INK2, lw=0.6)
        axk.set_title(f"{LABEL[name]} × Planck PR4 lensing / b")
        axk.set_ylabel("10⁶ ℓ C$_ℓ^{κm}$ / b")
        for ax in (axa, axk):
            ax.set_xlabel("multipole ℓ")
            ax.legend(fontsize=7.5, loc="upper right")
    # the same model on maps of catalogued galaxies (DESI area only)
    for d in ("train", "heldout"):
        summary[f"target_{d}"] = model(D[d], "target", F["LRG_g"], cth, lcmb, "cc", "c")[0]
        K1 = F["LRG_train_K1"][kmaps.index("photoz_z21")]
        summary[f"photoz_z21_{d}"] = model(D[d], "photoz_z21", K1 / K1.sum(), cth, lcmb)[0]
    fig.suptitle("Map auto-spectrum = b² × (Limber, halofit, measured kernel as n(z)) + white noise; lensing predicted from that b; "
                 "errors: jackknife over NSIDE-8 cells", y=0.995, fontsize=9, color=INK2)
    save(fig, out, f"nn_07_auto_lensing_{zt}.png")
    json.dump(summary, open(os.path.join(src, f"auto_summary_{zt}.json"), "w"), indent=1)
    for k, v in summary.items():
        for d, r in (v.items() if "amp" not in v else [("", v)]):
            print(f"{k:11s} {d:13s} b {r['b']:.4f} ± {r['b_err']:.4f}  N {r['noise']:.3e}  chi2 {r['chi2']:.1f}  signal {r['signal_frac'][0]:.2f}-"
                  f"{r['signal_frac'][-1]:.2f}  A {r['amp']:.3f} ± {r['amp_err']:.3f}" + (f"  with BGS {r['amp_with_bgs']:.3f}" if "amp_with_bgs" in r else ""))


VARIANTS = [("cnn_flag", "baseline (first run, seed 0)"), ("base0", "baseline again, seed 0"), ("seed1", "seed 1"), ("seed2", "seed 2"),
            ("steps600", "600 steps"), ("conv3", "3 × 3 pixel context, mean pooling"), ("wide", "spectral CNN twice as wide"),
            ("nostars", "no stellar density input"), ("fscale1", "flux scale 1σ"), ("fscale10", "flux scale 10σ")]


def variants(src, out, zt):
    """Architecture tests (NN_TODO.md): validation score of every variant against the baseline
    and its seed scatter. The test area is not used here."""
    runs = [(r, lab) for r, lab in VARIANTS if os.path.exists(os.path.join(src, f"{zt}_{r}", "final.json"))]
    if len(runs) < 3:
        return
    H = {r: json.load(open(os.path.join(src, f"{zt}_{r}", "history.json"))) for r, _ in runs}
    Fi = {r: json.load(open(os.path.join(src, f"{zt}_{r}", "final.json"))) for r, _ in runs}
    Cf = {r: json.load(open(os.path.join(src, f"{zt}_{r}", "config.json"))) for r, _ in runs}
    seeds = [r for r in ("cnn_flag", "base0", "seed1", "seed2") if r in H]
    col = {r: (INK2 if r in seeds else SER[i % len(SER)]) for i, (r, _) in enumerate(runs)}
    rows = {}
    for r, lab in runs:
        h, f = H[r], Fi[r]
        rows[r] = dict(label=lab, n_params=Cf[r]["n_params"], steps=f["steps"], best_step=f["best_step"],
                       val=f["val"]["score"], train=f["train"]["score"], s_per_step=f["s_per_step"],
                       val_at_300=(h[299]["val"]["score"] if len(h) > 299 else None), val_r=f["val"]["r"])
    stat = [r for r in ("base0", "seed1", "seed2") if r in H] or seeds      # one run per seed (cnn_flag is seed 0 too)
    base = np.array([rows[r]["val"] for r in stat])
    ref, sd = float(base.mean()), float(base.std(ddof=1)) if len(base) > 1 else 0.0
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axs[0]
    for r, lab in runs:
        h = H[r]
        ax.plot([x["step"] for x in h], [x["val"]["score"] for x in h], color=col[r], lw=1.0 if r in seeds else 1.5,
                label=lab if r not in seeds[1:] else None)
    ax.set_ylim(ref - 0.06, ref + 0.03)
    ax.set_xlabel("optimiser step")
    ax.set_ylabel("validation score (band-averaged correlation)")
    ax.set_title("Validation score during training (grey: baseline runs)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax = axs[1]
    ax.axvspan(ref - sd, ref + sd, color=GRID, lw=0)
    ax.axvline(ref, color=INK2, lw=1.0)
    for y, (r, lab) in enumerate(runs[::-1]):
        ax.plot([rows[r]["val"]], [y], marker="o", ms=7, color=col[r], lw=0)
        ax.text(rows[r]["val"] + 0.0006, y, f"{rows[r]['val']:.4f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([lab for _, lab in runs[::-1]], fontsize=8)
    ax.set_xlabel("validation score at the kept step")
    ax.set_title(f"Band: mean ± scatter over {len(stat)} seeds of the baseline ({ref:.4f} ± {sd:.4f})")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.25)
    ax = axs[2]
    e = np.array(A_EDGES) if A_EDGES is not None else None
    lc = 0.5 * (e[:-1] + e[1:] - 1)
    b0 = np.mean([rows[r]["val_r"] for r in stat], 0)
    ax.axhline(0, color=INK2, lw=1.0)
    for r, lab in runs:
        if r not in seeds:
            ax.plot(lc, np.array(rows[r]["val_r"]) - b0, color=col[r], marker="o", ms=3.5, lw=1.4, label=lab)
    sdb = np.std([rows[r]["val_r"] for r in stat], 0, ddof=1) if len(stat) > 1 else 0 * b0
    ax.fill_between(lc, -sdb, sdb, color=GRID, lw=0, label="scatter of the baseline runs")
    ax.set_xlabel("multipole ℓ")
    ax.set_ylabel("validation correlation per band − baseline mean")
    ax.set_title("Per band, relative to the baseline")
    ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("Architecture tests, DESI LRG z0 = 0.5, validation area only (10% of the sky)", y=1.0, fontsize=9, color=INK2)
    save(fig, out, f"nn_08_variants_{zt}.png")
    kp = os.path.join(src, f"variants_kernel_fit_{zt}.npz")          # kernels of the variants (training and validation area)
    if os.path.exists(kp):
        K = np.load(kp)
        ze = K["LRG_z_edges"]
        zc, km = 0.5 * (ze[1:] + ze[:-1]), list(K["LRG_maps"])

        def kstat(k):
            p_ = k / k.sum(-1, keepdims=True)
            return np.stack([(p_ * zc).sum(-1), p_[..., (zc > 0.4) & (zc < 0.6)].sum(-1), p_[..., zc > 0.7].sum(-1)], -1)
        for r in rows:
            if r in km:
                for sp in ("train", "val"):
                    v = kstat(K[f"LRG_{sp}_K0"][km.index(r)])
                    e = jk_err(kstat(K[f"LRG_{sp}_J0"][:, km.index(r)].astype(float)))
                    rows[r][f"kernel_{sp}"] = dict(mean=[float(v[0]), float(e[0])], core=[float(v[1]), float(e[1])], above07=[float(v[2]), float(e[2])])
    json.dump(dict(baseline_mean=ref, baseline_scatter=sd, runs=rows), open(os.path.join(src, f"variants_{zt}.json"), "w"), indent=1)
    print(f"baseline validation {ref:.4f} ± {sd:.4f} ({len(stat)} seeds)")
    for r, lab in runs:
        q = rows[r]
        print(f"{r:9s} {lab:36s} params {q['n_params']:6d} steps {q['steps']:3d} kept {q['best_step']:3d}  val {q['val']:.4f} ({(q['val'] - ref) / sd if sd else 0:+.1f} sd)  "
              f"train {q['train']:.4f}  gap {q['train'] - q['val']:.4f}  {q['s_per_step']:.1f} s/step"
              + ("".join(f"  kernel {sp}: core {q[f'kernel_{sp}']['core'][0]:.3f} ± {q[f'kernel_{sp}']['core'][1]:.3f} mean {q[f'kernel_{sp}']['mean'][0]:.3f}"
                         f" >0.7 {q[f'kernel_{sp}']['above07'][0]:.3f}" for sp in ("train", "val")) if "kernel_train" in q else ""))


# architecture decision: runs of each configuration (one per seed) for every target window
CONFIGS = [("baseline", "baseline", INK2), ("conv3", "3 × 3 pixel\ncontext", SER[5]),
           ("wide", "wide spectral\nCNN", SER[6]), ("wc", "wide +\n3 × 3 context", SER[1])]
CONFIG_RUNS = {
    "z0500": {"baseline": ["base0", "seed1", "seed2"], "conv3": ["conv3", "conv3_s1", "conv3_s2"],
              "wide": ["wide", "wide_s1", "wide_s2"], "wc": ["wc_s0", "wc_s1", "wc_s2"]},
    "z0800": {c: [f"{c}_s{i}" for i in range(3)] for c in ("baseline", "conv3", "wide", "wc")},
    "z0300": {c: [f"{c}_s{i}" for i in range(3)] for c in ("baseline", "conv3", "wide", "wc")},
}
TARGET_LABEL = {"z0500": "DESI LRG, z = 0.5 ± 0.05", "z0800": "DESI LRG, z = 0.8 ± 0.06", "z0300": "DESI BGS Bright, z = 0.3 ± 0.05"}


def configs(src, out):
    """Validation score of each configuration over its seeds, for every target that has runs."""
    res = {}
    for zt, groups in CONFIG_RUNS.items():
        r = {}
        for c, runs in groups.items():
            fs = [os.path.join(src, f"{zt}_{x}", "final.json") for x in runs]
            fs = [f for f in fs if os.path.exists(f)]
            if fs:
                F = [json.load(open(f)) for f in fs]
                v = np.array([f["val"]["score"] for f in F])
                r[c] = dict(runs=[os.path.basename(os.path.dirname(f)) for f in fs], val=v.tolist(), mean=float(v.mean()),
                            sd=float(v.std(ddof=1)) if len(v) > 1 else None, train=[f["train"]["score"] for f in F],
                            best_step=[f["best_step"] for f in F], steps=[f["steps"] for f in F],
                            val_r=np.mean([f["val"]["r"] for f in F], 0).tolist())
        if r:
            res[zt] = r
    if not res:
        return
    fig, axs = plt.subplots(1, len(res), figsize=(4.6 * len(res), 4.2), squeeze=False)
    for ax, (zt, r) in zip(axs[0], res.items()):
        for x, (c, lab, colr) in enumerate(CONFIGS):
            if c not in r:
                continue
            v = np.array(r[c]["val"])
            ax.plot(np.full(len(v), x) + np.linspace(-0.12, 0.12, len(v)) * (len(v) > 1), v, marker="o", ms=5.5, lw=0, color=colr)
            ax.plot([x - 0.3, x + 0.3], [v.mean(), v.mean()], color=colr, lw=2)
            ax.text(x, v.max() + 0.0015, f"{v.mean():.4f}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(CONFIGS)))
        ax.set_xticklabels([lab for _, lab, _ in CONFIGS], fontsize=8)
        ax.set_xlim(-0.6, len(CONFIGS) - 0.4)
        ax.margins(y=0.2)
        ax.set_title(TARGET_LABEL.get(zt, zt))
        ax.grid(axis="x", visible=False)
    axs[0, 0].set_ylabel("validation score (points: seeds, bar: mean)")
    fig.suptitle("Network configurations on the validation area (10% of the sky): three seeds each, 300 steps",
                 y=1.0, fontsize=9, color=INK2)
    save(fig, out, "nn_09_configs.png")
    json.dump(res, open(os.path.join(src, "configs.json"), "w"), indent=1)
    for zt, r in res.items():
        print(zt, TARGET_LABEL.get(zt, zt))
        for c, q in r.items():
            print(f"   {c:9s} val {' '.join(f'{x:.4f}' for x in q['val'])}  mean {q['mean']:.4f} sd {q['sd'] if q['sd'] is None else round(q['sd'], 4)}"
                  f"  gap {np.mean(np.array(q['train']) - np.array(q['val'])):.4f}  kept {q['best_step']}")


def patches(src, out, zt):
    """The two anomalous 0.84 deg2 pixels of the test area (scripts/nn_patch_tile.py): images and
    per-channel statistics of the SPHEREx data there against the rest of the same tile."""
    path = os.path.join(src, f"patches_{zt}.npz")
    if not os.path.exists(path):
        return
    from matplotlib.colors import LogNorm
    d = np.load(path)
    w = d["wave"]
    rows = [(1091, 1, 1090, "IRC+10216 (carbon star), test cell 68", "4.4–5.0 µm"),
            (1195, 3, 1194, "Jupiter, 9 to 21 October 2025, test cell 74", "0.75–1.1 µm")]
    fig, axs = plt.subplots(2, 3, figsize=(14.5, 8.6), gridspec_kw={"width_ratios": [1, 1.15, 1.15]})
    for (tile, q, nb, name, band), ax3 in zip(rows, axs):
        img, quad, st, ref = d[f"t{tile}_img"], d[f"t{tile}_quad"], d[f"t{tile}_stats"], d[f"t{nb}_stats"]
        ax = ax3[0]
        med = np.nanmedian(img)
        im = ax.imshow(np.clip(img / med, 0.3, 300), origin="lower", cmap="Greys", norm=LogNorm(0.5, 100))
        ax.contour((quad == q).astype(float), levels=[0.5], colors=[SER[1]], linewidths=1.2)
        xy = d[f"t{tile}_xy"]
        ax.plot(xy[:, 0], xy[:, 1], color=SER[0], marker="o", ms=5, mfc="none", lw=1.0)
        ax.set_title(f"{name}\nmean {band} image / tile median (log scale)", fontsize=9)
        ax.set_xlabel("tile image x (12.9\" pixels)")
        ax.set_ylabel("tile image y")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ok = st[q, :, 3] > 0
        others = [k for k in range(4) if k != q]
        for ax, col, lab in ((ax3[1], 1, "scatter of the background-subtracted flux\n(1.48 × MAD, in units of the sky-wide channel noise)"),
                             (ax3[2], 0, "median surface brightness of the raw image")):
            ax.plot(w[ok], st[q, ok, col], color=SER[1], lw=1.6, label="anomalous 0.84 deg² pixel (orange outline)")
            ax.plot(w[ok], np.median(st[others][:, ok, col], 0), color=SER[0], lw=1.4, label="other three quarters of the same tile")
            ax.plot(w[ok], np.median(ref[:, ok, col], 0), color=INK2, lw=1.0, ls="--", label="neighbouring tile")
            ax.set_yscale("log")
            ax.set_xlabel("wavelength [µm]")
            ax.set_title(lab, fontsize=9)
            ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("The two anomalous patches of the test area: SPHEREx data around a very bright object (blue marks: position of the object)",
                 y=0.995, fontsize=9, color=INK2)
    save(fig, out, f"nn_10_patches_{zt}.png")


def badpatches(src, out):
    """The list of anomalous NSIDE-64 pixels (spherexpump/nn/patches.py): distribution of the
    scatter ratio and the places above the threshold."""
    path = os.path.join(src, "bad_pixels.npz")
    if not os.path.exists(path):
        return
    P = np.load(path)
    S = json.load(open(os.path.join(src, "bad_summary.json")))
    thr = S["thr"]
    ratio, gb, ra, dec, bad = P["ratio"], P["b"], P["ra"], P["dec"], P["bad"]
    have = np.isfinite(ratio)
    hi = np.abs(gb) >= 20
    inset = P["nset"].sum(0) > 0
    fig = plt.figure(figsize=(14.5, 5.0))
    ax = fig.add_axes([0.05, 0.13, 0.32, 0.76])
    bins = np.geomspace(0.6, 4.0, 90)
    for sel, col, lab in ((have & ~hi, INK2, "|b| < 20°"), (have & hi, SER[0], "|b| ≥ 20°"), (have & inset, SER[1], "DESI training set")):
        ax.hist(np.clip(ratio[sel], 0.6, 3.99), bins=bins, histtype="step", color=col, lw=1.4, label=f"{lab}: {sel.sum():,} pixels")
    ax.axvline(thr, color=INK, lw=1.0, ls="--")
    ax.axvline(1 / thr, color=INK, lw=0.8, ls=":")
    ax.text(thr * 1.03, 0.97, f"bad: ratio > {thr}", transform=ax.get_xaxis_transform(), va="top", fontsize=8)
    ax.text(1 / thr / 1.03, 0.97, f"1 / {thr}", transform=ax.get_xaxis_transform(), va="top", ha="right", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.7, 1, 1.5, 2, 3, 4])
    ax.set_xticklabels(["0.7", "1", "1.5", "2", "3", "4"])
    ax.minorticks_off()
    ax.set_xlabel("median block scatter of a 0.84 deg² pixel / median of the pixels within 4°")
    ax.set_ylabel("pixels")
    ax.set_title("Scatter ratio: the tail is on the high side only", fontsize=9)
    ax.legend(fontsize=8, loc="center right")

    ax = fig.add_axes([0.41, 0.05, 0.58, 0.88], projection="mollweide")
    lon = lambda r: -np.radians(((r + 180) % 360) - 180)      # RA increases to the left, 0 in the middle
    lat = np.radians
    ax.scatter(lon(ra[have & ~inset]), lat(dec[have & ~inset]), s=1.0, color="#e8e7e3", lw=0, rasterized=True)
    ax.scatter(lon(ra[inset]), lat(dec[inset]), s=1.0, color="#bcd4f0", lw=0, rasterized=True)
    for sel, col, lab in ((bad & ~hi, INK2, f"bad, |b| < 20°: {int((bad & ~hi).sum())} pixels"),
                          (bad & hi & ~inset, SER[0], f"bad, |b| ≥ 20°, outside the training set: {int((bad & hi & ~inset).sum())}"),
                          (bad & inset, SER[1], f"bad, in the DESI training set: {int((bad & inset).sum())}")):
        ax.scatter(lon(ra[sel]), lat(dec[sel]), s=9, color=col, lw=0, label=lab, zorder=3)
    ax.set_xticks(np.radians([-120, -60, 0, 60, 120]))
    ax.set_xticklabels(["120°", "60°", "0°", "300°", "240°"], fontsize=7, color=INK2)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title("Bad pixels on the sky (equatorial; light blue: DESI training set, grey: other SPHEREx data)", fontsize=9)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.savefig(os.path.join(out, "nn_11_badpatches.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote nn_11_badpatches.png")


A_EDGES = None


def flag_inputs(src, out):
    """Validation score against step for the chosen configuration without flags, with the own per-channel
    flags and with the per-pixel chi2 inputs, three seeds each (histories copied by hand to chi2/histories.json)."""
    p = os.path.join(src, "chi2", "histories.json")
    if not os.path.exists(p):
        return
    H = json.load(open(p))
    sets = (("wc_nobit", "no flag input", SER[0]), ("wc_own", "own flags per channel (2, 3, 5 sigma)", SER[1]),
            ("wc_chi2", "per-pixel chi2 inputs", SER[2]))
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, zoom in zip(axs, (False, True)):
        for name, lab, col in sets:
            for s, ls in zip(range(3), ("-", "--", ":")):
                h = H.get(f"z0500_{name}_s{s}")
                if h is None:
                    continue
                ax.plot(np.array(h["step"]) + 1, h["val"], color=col, ls=ls, lw=1.4,
                        label=f"{lab}: {', '.join('%.3f' % H[f'z0500_{name}_s{i}']['val'][-1] for i in range(3))}" if s == 0 else None)
        ax.set_xlabel("optimiser step")
        ax.set_ylabel("validation score")
        if zoom:
            ax.set_xlim(150, 302)
            ax.set_ylim(0.64, 0.76)
            ax.set_title("last 150 steps")
        else:
            ax.set_ylim(0, 0.8)
            ax.set_title("LRG z = 0.5, chosen configuration")
            ax.legend(loc="lower right", fontsize=8, title_fontsize=8,
                      title="validation at step 300 (seeds 0, 1, 2: solid, dashed, dotted)")
    save(fig, out, "nn_14_flag_inputs.png")


def main():
    global A_EDGES
    src, out = sys.argv[1], sys.argv[2]
    zt = sys.argv[3] if len(sys.argv) > 3 else "z0500"
    os.makedirs(out, exist_ok=True)
    A = json.load(open(os.path.join(src, f"analysis_{zt}.json")))
    runs = [r for r in ("cnn", "cnn_flag", "shuffle", "shuffle_flag", "null", "null_flag", "linear")
            if os.path.exists(os.path.join(src, f"{zt}_{r}", "history.json"))]
    training(src, out, zt, runs)
    bands(A, out, zt, ["cnn", "photoz_z21", "linear", "shuffle"], f"nn_02_correlation_{zt}.png", "Local network on SPHEREx spectra")
    bands(A, out, zt, ["cnn", "cnn_flag", "null_flag", "null", "shuffle_flag"], f"nn_04_outlier_flag_{zt}.png",
          "Effect of the OUTLIER flag bit as an input")
    maps(src, out, zt)
    pz(src, out, zt, A)
    lensing(src, out, zt, A)
    auto_lensing(src, out, zt, A)
    A_EDGES = A["edges"]
    variants(src, out, zt)
    configs(src, out)
    patches(src, out, zt)
    badpatches(src, out)
    flag_inputs(src, out)


if __name__ == "__main__":
    main()
