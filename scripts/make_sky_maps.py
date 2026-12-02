"""Mollweide pictures of the whole-sky maps, locally, from the file of scripts/sky_lowres.py:

    python scripts/make_sky_maps.py <lowres_<nside>.npz> <output directory> [FWHM in degrees, default 1.5]

sky_01_maps_<run>.png   every window of a run, smoothed with a Gaussian of the given FWHM inside the area that the
                        spectra use (valid blocks, stellar density and reddening inside the range of the training
                        set), in units of the rms of the smoothed map; grey: no data or cut
sky_02_areas.png        the areas (training, validation, held-out, sky outside the DESI footprint, cut, no data), the
                        number of SPHEREx exposures, stellar density, E(B-V)
Equatorial coordinates, RA increasing to the left, centre RA = 180 deg."""
import os
import sys

import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

INK = "#0b0b0b"
GREY = "#d6d5d0"
RUNLAB = {"lam0ft_s0": "no penalty", "lam3ft_s0": "penalty λ = 3", "lam0ft2_s0": "no penalty, refined", "lam3ft2_s0": "penalty λ = 3, refined"}
plt.rcParams.update({"font.size": 9, "text.color": INK, "figure.facecolor": "white", "savefig.dpi": 130, "figure.dpi": 130})


def main():
    f, out = sys.argv[1], sys.argv[2]
    fwhm = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
    L = np.load(f)
    os.makedirs(out, exist_ok=True)
    ring = lambda x: hp.reorder(x, n2r=True)
    cut, cover = L["cut"], L["cover"]
    use = ring(((cover > 0.5) & ~cut).astype(float))
    wsm = hp.smoothing(use, fwhm=np.radians(fwhm))
    div = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#1b64be", "#84b9f3", "#efefef", "#f6a57b", "#c9501a", "#8f3208"])
    div.set_bad(GREY)
    div.set_under(GREY)
    names = [str(x) for x in L["names"]]
    runs = sorted({n.split("_", 1)[1] for n in names})
    for run in runs:
        zs = sorted(int(n[1:5]) / 1000 for n in names if n.endswith(run))
        ncol = 2
        nrow = int(np.ceil(len(zs) / ncol))
        fig = plt.figure(figsize=(7.2 * ncol, 3.9 * nrow + 0.5))
        for i, z in enumerate(zs):
            m = ring(L[f"map_z{int(round(1000 * z)):04d}_{run}"].astype(np.float64))
            ok = (use > 0) & np.isfinite(m)
            m = np.where(ok, m - m[ok].mean(), 0.0)
            sm = hp.smoothing(m, fwhm=np.radians(fwhm)) / np.maximum(wsm, 1e-3)
            good = (use > 0) & (wsm > 0.5)
            sm = np.where(good, sm / sm[good].std(), hp.UNSEEN)
            hp.mollview(sm, fig=fig.number, sub=(nrow, ncol, i + 1), title=f"z0 = {z}", cmap=div, min=-3, max=3, cbar=False, rot=(180, 0, 0),
                        badcolor=GREY, bgcolor="white", notext=True, margins=(0.005, 0.01, 0.005, 0.03))
            hp.graticule(dpar=30, dmer=60, color="#8a8984", lw=0.3, verbose=False) if "verbose" in hp.graticule.__code__.co_varnames else hp.graticule(dpar=30, dmer=60, color="#8a8984", lw=0.3)
        cax = fig.add_axes([0.35, 0.012, 0.3, 0.008])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-3, 3), cmap=div), cax=cax, orientation="horizontal")
        cb.set_label(f"map smoothed to {fwhm}° FWHM, in units of its rms", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        fig.suptitle(f"Whole-sky maps, {RUNLAB.get(run, run)}: equatorial coordinates, RA = 180° at the centre, RA increasing to the left; grey: no data or outside the "
                     f"stellar-density and reddening range of the training set", fontsize=9.5, x=0.01, ha="left", y=0.995)
        fig.savefig(os.path.join(out, f"sky_01_maps_{run}.png"))
        plt.close(fig)

    # ---- areas and auxiliary maps
    fig = plt.figure(figsize=(14.4, 9.4))
    area = L["area"].astype(int)
    cls = np.where(area == 0, 0, np.where(cut, 5, area))                 # 0 no data, 1 train, 2 val, 3 held-out, 4 outside, 5 cut
    cols = ["#ffffff", "#2a78d6", "#1baf7a", "#eb6834", "#f2a600", GREY]
    labs = ["no data", "training", "validation", "held-out", "outside the DESI footprint", "cut: stars or dust above the training range"]
    mg = (0.01, 0.12, 0.01, 0.06)
    hp.mollview(ring(cls.astype(float)), fig=fig.number, sub=(2, 2, 1), title="Areas (pixels of NSIDE %d by majority)" % int(L["nside"]), cmap=ListedColormap(cols),
                min=-0.5, max=5.5, cbar=False, rot=(180, 0, 0), bgcolor="white", notext=True, margins=mg)
    hp.graticule(dpar=30, dmer=60, color="#8a8984", lw=0.3)
    px = hp.nside2pixarea(int(L["nside"]), degrees=True)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#8a8984", lw=0.5) for c in cols[1:]]
    fig.legend(handles, [f"{lab}: {np.sum(cls == k + 1) * px:,.0f} deg²" for k, lab in enumerate(labs[1:])], loc="upper left", bbox_to_anchor=(0.03, 0.555), ncol=3,
               fontsize=7.5, frameon=False)
    seq = plt.cm.Blues.copy()
    seq.set_bad(GREY)
    seq.set_under(GREY)
    for k, (key, ttl, lo, hi) in enumerate((("nhits", "Mean number of SPHEREx exposures per channel-pixel (deep fields at the ecliptic poles saturate)", 5, 30),
                                           ("stars", "log10 stellar density (Gaia, 12 < G < 20, per deg²)", 3.0, 5.0), ("ebv", "E(B−V), SFD", 0.0, 0.3))):
        m = L[key].astype(np.float64)
        m = np.where(np.isfinite(m) & (area > 0), m, hp.UNSEEN)
        hp.mollview(ring(m), fig=fig.number, sub=(2, 2, k + 2), title=ttl, cmap=seq, min=lo, max=hi, cbar=True, rot=(180, 0, 0), badcolor=GREY, bgcolor="white",
                    notext=True, margins=mg)
        hp.graticule(dpar=30, dmer=60, color="#8a8984", lw=0.3)
        plt.gca().title.set_fontsize(9.5)
    fig.text(0.01, 0.985, f"Sky of the maps: tiles inside the ACT DR6 or Planck PR4 lensing masks; equatorial, RA = 180° at the centre; cut: log10 stellar density > "
             f"{float(L['lim_stars']):.2f} or E(B−V) > {float(L['lim_ebv']):.3f}; grey in the last three panels: no data", fontsize=9.5, ha="left", va="top")
    fig.savefig(os.path.join(out, "sky_02_areas.png"))
    plt.close(fig)
    print("wrote the figures to", out)


if __name__ == "__main__":
    main()
