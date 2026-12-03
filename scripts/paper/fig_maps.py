"""Paper figures on the sphere, from the low-resolution files of scripts/sky_lowres.py
(reports/nn_sigma8/data/lowres_256.npz for the set `prod`, lowres_256_prodh.npz for the three broad windows):

    python scripts/paper/fig_maps.py

areas.pdf   left: the sky on which the maps are made and used, by area (training, validation, held-out, outside the
            DESI footprint, cut for stellar density or dust), the deep fields marked; right: the ACT DR6 and Planck
            PR4 lensing masks on the sky used.
maps.pdf    the thirteen penalised maps, smoothed with a Gaussian of 1.5 degrees FWHM inside the sky used for the
            spectra (deep fields left out), in units of the rms of the smoothed map.
maps_deproj.pdf   the same with the six systematics templates of the spectra projected out of every map before the
            smoothing (clean_256_prod.npz and clean_256_prodh.npz: spherexpump/nn/spectra.py --area sky
            --clean-maps 256, the least squares of NaMaster on the whole sky used, at NSIDE 1024). Written when the
            two files are there; the rms of the smoothed map before and after the projection is then printed.
Equatorial coordinates, RA = 180 deg at the centre, RA increasing to the left. The images inside the PDF are raster."""
import os

import healpy as hp
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

import common as C
from common import plt

GREY = "#d6d5d0"
NHITS_MAX, FWHM = 18.0, 1.5
ring = lambda x: hp.reorder(x, n2r=True)


def grat():
    hp.graticule(dpar=30, dmer=60, color="#8a8984", lw=0.25)


def main():
    L = np.load(os.path.join(C.S8D, "lowres_256.npz"))
    H = np.load(os.path.join(C.S8D, "lowres_256_prodh.npz"))
    nside = int(L["nside"])
    px = hp.nside2pixarea(nside, degrees=True)
    cut, cover, area, nhits = L["cut"], L["cover"], L["area"].astype(int), np.nan_to_num(L["nhits"])
    have = cover > 0.5
    deep = have & ~cut & (nhits >= NHITS_MAX)

    # ---- areas
    fig = plt.figure(figsize=(C.WIDTH, 2.55))
    cls = np.where(~have, 0, np.where(cut, 5, np.where(deep, 6, area)))        # 1 train, 2 val, 3 held-out, 4 outside, 5 cut, 6 deep
    cols = ["#ffffff", C.BLUE, C.GREEN, C.ORANGE, C.YELLOW, GREY, C.INK]
    labs = ["training", "validation", "held-out", "outside DESI", "cut: stars or dust", "deep fields"]
    mg = (0.005, 0.30, 0.005, 0.02)
    hp.mollview(ring(cls.astype(float)), fig=fig.number, sub=(1, 2, 1), title="", cmap=ListedColormap(cols), min=-0.5, max=6.5, cbar=False,
                rot=(180, 0, 0), bgcolor="white", notext=True, margins=mg, xsize=1400)
    grat()
    hnd = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#8a8984", lw=0.4) for c in cols[1:]]
    ar = [np.sum(cls == k + 1) * px for k in range(6)]
    fig.legend(hnd, [f"{lab} ({a:,.0f} deg$^2$)" for lab, a in zip(labs, ar)], loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=2, fontsize=6.5,
               handlelength=1.0, columnspacing=1.0, labelspacing=0.3)
    use = have & ~cut & ~deep
    act, pl = L["kmask_act_dr6"] > 0.5, L["kmask_planck_pr4"] > 0.5
    k = np.where(~use, 0, np.where(act & pl, 1, np.where(act, 2, np.where(pl, 3, 4))))
    kc = ["#ffffff", C.VIOLET, C.PINK, "#9ec5f4", GREY]
    kl = ["ACT and Planck", "ACT only", "Planck only", "neither"]
    hp.mollview(ring(k.astype(float)), fig=fig.number, sub=(1, 2, 2), title="", cmap=ListedColormap(kc), min=-0.5, max=4.5, cbar=False,
                rot=(180, 0, 0), bgcolor="white", notext=True, margins=mg, xsize=1400)
    grat()
    hk = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#8a8984", lw=0.4) for c in kc[1:]]
    ak = [np.sum(k == j + 1) * px for j in range(4)]
    fig.legend(hk, [f"{lab} ({a:,.0f} deg$^2$)" for lab, a in zip(kl, ak) if a > 0], loc="lower left", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.3,
               handlelength=1.0, columnspacing=1.0, labelspacing=0.3)
    C.save(fig, "areas.pdf")
    print("areas, deg2:", dict(zip(labs, np.round(ar))), "| lensing:", dict(zip(kl, np.round(ak))), "| used for the spectra:", round(use.sum() * px))

    # ---- maps
    div = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#1b64be", "#84b9f3", "#efefef", "#f6a57b", "#c9501a", "#8f3208"])
    div.set_bad(GREY)
    div.set_under(GREY)
    run = C.RUNS[1][0]
    usef = ring(use.astype(float))
    panels(lambda z: ((L if z <= 1.0 else H)[f"map_z{int(round(1000 * z)):04d}_{run}"], usef), "maps.pdf", div)
    fc = [os.path.join(C.S8D, f"clean_256_{s}.npz") for s in ("prod", "prodh")]
    if all(os.path.exists(f) for f in fc):
        K = [np.load(f) for f in fc]
        get = lambda kind: (lambda z: (K[z > 1.0][f"{kind}_z{int(round(1000 * z)):04d}_{run}"], ring(K[z > 1.0]["cover"].astype(np.float64))))
        s0, s1 = panels(get("raw"), None, div), panels(get("clean"), "maps_deproj.pdf", div)
        print("rms of the smoothed map with the templates projected out / without:", {z: round(b / a, 3) for z, a, b in zip(C.NARROW + C.BROAD, s0, s1)})


def panels(get, name, div):
    """One panel per window: get(z0) -> (map, NESTED, NaN where there is none; weight of every pixel, RING).
    Returns the rms of every smoothed map; no file is written when name is None."""
    zs = C.NARROW + C.BROAD
    ncol, nrow = 3, 5
    fig = plt.figure(figsize=(C.WIDTH, 5.85))
    rms = []
    for i, z in enumerate(zs):
        m, usef = get(z)
        m = ring(np.asarray(m, np.float64))
        wsm = hp.smoothing(usef, fwhm=np.radians(FWHM))
        ok = (usef > 0) & np.isfinite(m)
        m = np.where(ok, m - (m[ok] * usef[ok]).sum() / usef[ok].sum(), 0.0) * usef
        sm = hp.smoothing(m, fwhm=np.radians(FWHM)) / np.maximum(wsm, 1e-3)
        good = (usef > 0) & (wsm > 0.5)
        rms.append(float(sm[good].std()))
        sm = np.where(good, sm / sm[good].std(), hp.UNSEEN)
        hp.mollview(sm, fig=fig.number, sub=(nrow, ncol, i + 1), title="", cmap=div, min=-3, max=3, cbar=False, rot=(180, 0, 0), badcolor=GREY,
                    bgcolor="white", notext=True, margins=(0.004, 0.004, 0.004, 0.004), xsize=1000)
        grat()
        bb = plt.gca().get_position()
        fig.text(bb.x0 + 0.002, bb.y1 - 0.004, f"$z_0={z:.1f}$", fontsize=7.5, ha="left", va="top")
    cax = fig.add_axes([0.72, 0.105, 0.22, 0.014])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-3, 3), cmap=div), cax=cax, orientation="horizontal")
    cb.set_label("smoothed map / its rms", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.4)
    if name:
        C.save(fig, name)
    else:
        plt.close(fig)
    return rms


if __name__ == "__main__":
    main()
