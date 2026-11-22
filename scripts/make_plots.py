"""Plots of the product statistics (stage 'stats' output), made locally.

    python scripts/make_plots.py <dir with stats.npz, spx_sample.npz, checks.json, index.h5> <out dir>
"""
import json
import os
import sys

import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#a9c8ef", "#2a78d6", "#0d3d78"])
DIV = LinearSegmentedColormap.from_list("div", ["#0d3d78", "#2a78d6", "#e8e7e3", "#eb6834", "#8a2e0b"])
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "legend.frameon": False, "figure.facecolor": "white",
})
REG = ["north", "south"]
NMGY_MJYSR = 3.631e-12 / (4 * np.pi / (12 * 16384 ** 2))    # 1 nanomaggy in one SPHEREx pixel, in MJy/sr
NOISY = [14, 15, 16]      # 1.05-1.10 micron: background and noise many times the neighbours (He I 1.083?)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def counts_per_pixel(S, out):
    H = S["count_hist"]          # [region, cov, cat, N]
    cats = list(S["cats"])
    n = np.arange(H.shape[-1])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for v, ax in enumerate(axs):
        for r in (0, 1):
            h = H[r, v, cats.index("all")].astype(float)
            if h.sum() == 0:
                continue
            p = h / h.sum()
            mu = (n * p).sum()
            var = ((n - mu) ** 2 * p).sum()
            ax.step(n, p, where="mid", color=SER[r], label=f"{REG[r]}: mean {mu:.2f}, var {var:.2f}")
            from scipy.stats import poisson
            ax.plot(n, poisson.pmf(n, mu), color=SER[r], ls=":", lw=1.2)
        ax.set_yscale("log")
        ax.set_xlim(-0.5, 25)
        ax.set_ylim(1e-7, 1)
        ax.set_xlabel("Legacy Surveys DR11 sources in a SPHEREx pixel (12.9\")")
        ax.set_title(f"all sources, {S['covs'][v]} pixels (dotted: Poisson, same mean)")
        ax.legend(loc="upper right")
    axs[0].set_ylabel("fraction of pixels")
    save(fig, out, "01_sources_per_pixel.png")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    show = ["gal", "gal_z21", "gal_z22", "gal_z23", "psf", "desi", "desi_lrg"]
    lab = {"gal": "galaxies (all)", "gal_z21": "galaxies z<21", "gal_z22": "galaxies z<22", "gal_z23": "galaxies z<23",
           "psf": "PSF (stars, QSOs)", "desi": "DESI DR1 redshift", "desi_lrg": "DESI LRG (clustering)"}
    for r, ax in enumerate(axs):
        for j, c in enumerate(show):
            h = H[r, 1, cats.index(c)].astype(float)
            if h.sum() == 0:
                continue
            p = h / h.sum()
            mu = (n * p).sum()
            ax.step(n, p, where="mid", color=SER[j], label=f"{lab[c]} ({mu:.3f})")
        ax.set_yscale("log")
        ax.set_xlim(-0.5, 15)
        ax.set_ylim(1e-7, 1)
        ax.set_xlabel("sources of the class in a SPHEREx pixel")
        ax.set_title(f"{REG[r]}, clean pixels (mean per pixel in brackets)")
        ax.legend(loc="upper right", fontsize=7.5)
    axs[0].set_ylabel("fraction of pixels")
    save(fig, out, "02_sources_per_pixel_by_class.png")


def occupancy(S, out):
    B = S["brightest_gal_z_hist"]   # [region, cov, magbin] (last = no galaxy)
    m = S["mag_bins"]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for r in (0, 1):
        h = B[r, 1].astype(float)
        if h.sum() == 0:
            continue
        frac = np.cumsum(h[:-1]) / h.sum()
        ax.plot(m[1:], frac, color=SER[r], label=REG[r])
    ax.set_xlim(16, 25)
    ax.set_ylim(0, 1)
    ax.set_xlabel("z-band magnitude limit (AB, dereddened)")
    ax.set_ylabel("fraction of pixels with ≥1 galaxy brighter")
    ax.set_title("Pixel occupancy by galaxies, clean pixels")
    ax.legend()
    save(fig, out, "03_pixel_occupancy_vs_mag.png")


def mags(S, out):
    M = S["mag_hist"]     # [region, class(all, gal, psf), band(z, W1), bin]
    m = 0.5 * (S["mag_bins"][1:] + S["mag_bins"][:-1])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for b, ax in enumerate(axs):
        for r in (0, 1):
            for ci, (cn, ls) in enumerate([("galaxies", "-"), ("PSF", "--")]):
                h = M[r, ci + 1, b]
                if h.sum():
                    ax.plot(m, h, color=SER[r], ls=ls, label=f"{REG[r]} {cn}")
        ax.set_yscale("log")
        ax.set_xlim(12, 27)
        ax.set_xlabel(["z", "W1"][b] + " magnitude (AB, dereddened)")
        ax.set_ylabel("sources per 0.1 mag (clean pixels)")
        ax.legend(fontsize=7.5)
    save(fig, out, "04_magnitudes.png")

    P = S["photoz_hist"]
    z = 0.5 * (S["pz_bins"][1:] + S["pz_bins"][:-1])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for r, ax in enumerate(axs):
        for ci, lim in enumerate([21, 22, 23]):
            h = P[r, ci].astype(float)
            if h.sum():
                ax.plot(z, h / h.sum() / np.diff(S["pz_bins"]), color=SER[ci], label=f"z < {lim}  ({int(h.sum()):,})")
        ax.set_xlabel("Legacy Surveys photo-z (Z_PHOT_MEDIAN)")
        ax.set_title(f"{REG[r]} galaxies, clean pixels")
        ax.legend()
    axs[0].set_ylabel("normalised dN/dz")
    save(fig, out, "05_photoz.png")


def types(S, out):
    T = S["type_counts"].reshape(2, 8)
    names = ["other", "PSF", "REX", "EXP", "DEV", "SER", "DUP"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(names))
    for r in (0, 1):
        f = T[r, :7] / max(T[r].sum(), 1)
        ax.bar(x + (r - 0.5) * 0.38, f, 0.36, color=SER[r], label=f"{REG[r]} ({T[r].sum() / 1e9:.2f} B)")
    ax.set_xticks(x, names)
    ax.set_ylabel("fraction of sources")
    ax.set_title("Tractor morphological type")
    ax.legend()
    save(fig, out, "06_types.png")


def desi(S, out, checks):
    Z = S["desi_z_hist"]       # [tracers + 3 spectypes, matched?, bin]
    zb = S["dz_bins"]
    zc = 0.5 * (zb[1:] + zb[:-1])
    tr = list(S["tracers"])
    names = tr + ["ZWARN=0 GALAXY", "ZWARN=0 QSO", "ZWARN=0 STAR"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axs[0]
    for j, t in enumerate(tr):
        h = Z[j].sum(0)
        ax.plot(zc, h, color=SER[j], label=t)
    ax.set_xlim(0, 3.5)
    ax.set_xlabel("DESI redshift")
    ax.set_ylabel("objects per Δz = 0.01")
    ax.set_title("DESI DR1 clustering samples in the product")
    ax.legend(fontsize=7.5)
    ax = axs[1]
    fr = [Z[j, 1].sum() / max(Z[j].sum(), 1) for j in range(len(names))]
    ax.barh(np.arange(len(names)), fr, color=SER[0])
    for i, f in enumerate(fr):
        ax.text(f - 0.01, i, f"{100 * f:.2f}%", va="center", ha="right", color="white", fontsize=7.5)
    ax.set_yticks(np.arange(len(names)), names)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("fraction matched to a DR11 source (≤ 1\")")
    ax.set_title("Match to DR11 by class")
    ax = axs[2]
    D = S["match_dist_hist"]
    db = S["dist_bins"]
    for c, nm in enumerate(["GALAXY", "QSO", "STAR"]):
        ax.step(0.5 * (db[1:] + db[:-1]), D[c] / max(D[c].sum(), 1), where="mid", color=SER[c], label=nm)
    ax.axvline(1.0, color=INK2, lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("distance to the nearest DR11 source (arcsec)")
    ax.set_ylabel("fraction")
    ax.set_title("DESI → DR11 match distance (ZWARN = 0)")
    ax.legend()
    save(fig, out, "07_desi.png")


def skymaps(S, out):
    rows = S["tile_rows"]
    names = list(S["tile_row_names"])
    col = lambda c: rows[:, names.index(c)]
    tile = col("tile").astype(int)
    maps = [("n_gal_z22_clean", "n_pix_clean", "galaxies z<22 per clean pixel", False),
            ("n_src", None, "LS sources per tile (log10)", True),
            ("n_desi_matched", "n_pix_footprint", "DESI redshifts per 1000 footprint pixels", False),
            ("n_pix_clean", None, "fraction of the tile in clean pixels", False)]
    fig = plt.figure(figsize=(12, 7.6))
    for i, (a, b, title, lg) in enumerate(maps):
        m = np.full(12 * 32 ** 2, hp.UNSEEN)
        v = col(a).astype(float)
        if b:
            with np.errstate(invalid="ignore", divide="ignore"):
                v = v / col(b)
            if "1000" in title:
                v = v * 1000
        if a == "n_pix_clean":
            v = v / 512 ** 2
        if lg:
            v = np.log10(np.maximum(v, 1))
        good = np.isfinite(v)
        m[tile[good]] = v[good]
        vv = v[good & (col("n_pix_clean") > 0.5 * 512 ** 2)] if not lg else v[good]
        lo, hi = (np.percentile(vv, 1), np.percentile(vv, 99)) if len(vv) else (0, 1)
        hp.mollview(m, nest=True, sub=(2, 2, i + 1), title=title, cmap=SEQ, min=lo, max=hi, fig=fig.number,
                    badcolor="#f0f0ee", bgcolor="white", format="%.3g")
        hp.graticule(dpar=30, dmer=60, color=GRID, alpha=0.8)
    fig.subplots_adjust(hspace=0.35)
    fig.savefig(os.path.join(out, "08_sky_maps.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote 08_sky_maps.png")


def tiles_volume(S, out, index):
    rows = S["tile_rows"]
    names = list(S["tile_row_names"])
    n = rows[:, names.index("n_src")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].hist(np.log10(np.maximum(n, 1)), 60, color=SER[0])
    axs[0].set_xlabel("log10 LS sources per tile")
    axs[0].set_ylabel("tiles")
    axs[0].set_title(f"{len(n):,} tiles, {n.sum() / 1e9:.2f} billion sources")
    if index is not None and "max_per_pixel" in index:
        axs[1].hist(index["max_per_pixel"], np.arange(0, index["max_per_pixel"].max() + 2), color=SER[1])
        axs[1].set_yscale("log")
        axs[1].set_xlabel("maximum sources in one pixel of the tile")
        axs[1].set_ylabel("tiles")
    save(fig, out, "09_tiles.png")


def spherex(X, out):
    wl = X["wl"]
    use = np.array([c for c in range(len(wl)) if c not in (50, 51)])
    o = use[np.argsort(wl[use])]
    sp = X["spec_by_n"]              # [tile, N(0..5+), stat, chan]
    npix = X["npix_by_n"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axs[0]
    med = np.nanmedian(sp[:, :, 1, :], 0)
    for n in range(6):
        lab = f"N = {n}" if n < 5 else "N ≥ 5"
        ax.plot(wl[o], med[n, o], color=SER[n], label=f"{lab}  ({npix[n] / npix.sum() * 100:.1f}% of pixels)")
    ax.set_xlabel("wavelength (µm)")
    ax.set_ylabel("median pixel intensity (MJy/sr)")
    for c in NOISY:
        ax.axvline(wl[c], color=GRID, lw=3, zorder=0)
    ax.set_yscale("log")
    ax.set_title(f"SPHEREx pixels by number of LS sources ({len(X['tiles'])} tiles)")
    ax.legend(fontsize=7.5)
    ax = axs[1]
    ne = X["noise_empty"].copy()
    ne[:, NOISY] = np.nan
    med = med.copy()
    med[:, NOISY] = np.nan
    ax.plot(wl[o], np.nanmedian(ne, 0)[o], color=SER[0], label="robust σ of empty pixels (median over tiles)")
    ax.fill_between(wl[o], np.nanpercentile(ne, 16, 0)[o], np.nanpercentile(ne, 84, 0)[o], color=SER[0], alpha=0.2, lw=0)
    ax.plot(wl[o], (med[1] - med[0])[o], color=SER[1], label="median(N=1) − median(N=0)")
    ax.set_yscale("log")
    ax.set_xlabel("wavelength (µm)")
    ax.set_ylabel("MJy/sr")
    ax.set_title("Per-pixel noise and the signal of one source (channels 14–16 masked)", fontsize=9)
    ax.legend(fontsize=7.5)
    save(fig, out, "10_spherex_spectra_by_count.png")

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    b = X["w1_bins"]
    tick = np.array([-0.1, 0, 0.1, 1, 10, 100])
    for ax, key, t in [(axs[0], "w1_2d", "W1 flux of the sources in the pixel"),
                       (axs[1], "w1_2d_3x3", "W1 flux of the sources in the 3×3 block")]:
        H = X[key].T
        ax.pcolormesh(b, b, np.where(H > 0, H, np.nan), norm=LogNorm(), cmap=SEQ, rasterized=True)
        ax.plot(b, b, color=INK2, lw=0.8, ls="--")
        ax.set_xticks(np.arcsinh(tick / 0.01), [f"{x:g}" for x in tick])
        ax.set_yticks(np.arcsinh(tick / 0.01), [f"{x:g}" for x in tick])
        ax.set_xlabel(f"LS {t} (MJy/sr)")
        ax.set_ylabel(f"SPHEREx {wl[int(X['c34'])]:.2f} µm (MJy/sr)")
        ax.grid(False)
    axs[0].set_title("Layout check: LS W1 vs SPHEREx (asinh axes)")
    ax = axs[2]
    nh = X["nhits_hist"]
    q = lambda h, f: np.searchsorted(np.cumsum(h), f * h.sum()) if h.sum() else np.nan
    for f, lab, ls in [(0.05, "5%", ":"), (0.5, "median", "-"), (0.95, "95%", ":")]:
        ax.plot(wl[o], np.array([q(h, f) for h in nh], float)[o], ls, color=SER[0], label=lab, lw=1.4)
    ax.set_xlabel("wavelength (µm)")
    ax.set_ylabel("NHITS of valid pixels")
    ax.set_title("Exposures per pixel and channel (sample tiles)")
    ax.legend()
    save(fig, out, "11_spherex_vs_ls_w1.png")

    # stacked spectra of DESI objects: background (median of empty pixels of the same tile)
    # subtracted, divided by the W1 flux of the matched LS source in the same units
    z, st, spec = X["desi_z"], X["desi_spectype"], X["desi_spec"]
    ot = np.argsort(X["tiles"])
    tix = ot[np.searchsorted(X["tiles"][ot], X["desi_tile"])]
    bg = sp[tix, 0, 1, :]
    w1 = X["desi_w1"] * NMGY_MJYSR
    good_w1 = X["desi_w1"] > 20          # W1 < 19.2 AB
    s = ((spec - bg) / np.where(good_w1, w1, np.nan)[:, None])[:, o]
    s[:, np.isin(o, NOISY)] = np.nan
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    gal = (st == 0) & good_w1
    zb = np.arange(0.0, 1.21, 0.05)
    img = np.full((len(zb) - 1, len(o)), np.nan)
    for i in range(len(zb) - 1):
        m = gal & (z >= zb[i]) & (z < zb[i + 1])
        if m.sum() >= 30:
            row = np.nanmedian(s[m], 0)
            img[i] = row / np.nanmean(row)
    im = ax.pcolormesh(wl[o], 0.5 * (zb[1:] + zb[:-1]), np.log10(np.clip(img, 1e-2, None)), cmap=DIV, vmin=-0.5,
                       vmax=0.5, shading="nearest", rasterized=True)
    ax.plot(1.6 * (1 + zb), zb, color=INK, lw=1, ls="--", label="1.6 µm stellar bump × (1+z)")
    ax.set_xlim(wl[o].min(), wl[o].max())
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("observed wavelength (µm)")
    ax.set_ylabel("DESI redshift")
    ax.set_title(f"SPHEREx spectra of DESI galaxies, W1 < 19.2 ({gal.sum():,} objects)", fontsize=9)
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="log10 (median stack / its mean)")
    ax = axs[1]
    for j, (lo, hi) in enumerate([(0.05, 0.15), (0.3, 0.4), (0.5, 0.6), (0.7, 0.8), (0.9, 1.0)]):
        m = gal & (z >= lo) & (z < hi)
        if m.sum() >= 30:
            ax.plot(wl[o], np.nanmedian(s[m], 0), color=SER[j], label=f"{lo} < z < {hi} ({m.sum():,})")
    m = (st == 2) & good_w1
    if m.sum() >= 30:
        ax.plot(wl[o], np.nanmedian(s[m], 0), color=INK2, ls="--", label=f"stars ({m.sum():,})")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("observed wavelength (µm)")
    ax.set_ylabel("SPHEREx pixel − background, ÷ LS W1 flux")
    ax.set_title("Median stacks in redshift slices (channels 14–16 masked)", fontsize=9)
    ax.legend(fontsize=7.5)
    save(fig, out, "12_spherex_desi_stacks.png")


def main(d, out):
    os.makedirs(out, exist_ok=True)
    S = dict(np.load(os.path.join(d, "stats.npz")))
    checks = json.load(open(os.path.join(d, "checks.json"))) if os.path.exists(os.path.join(d, "checks.json")) else None
    index = None
    if os.path.exists(os.path.join(d, "index.h5")):
        import h5py
        with h5py.File(os.path.join(d, "index.h5"), "r") as h:
            index = {k: h[f"tiles/{k}"][:] for k in h["tiles"].keys()}
    counts_per_pixel(S, out)
    occupancy(S, out)
    mags(S, out)
    types(S, out)
    desi(S, out, checks)
    skymaps(S, out)
    tiles_volume(S, out, index)
    if os.path.exists(os.path.join(d, "spx_sample.npz")):
        spherex(dict(np.load(os.path.join(d, "spx_sample.npz"))), out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
