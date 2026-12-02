"""Redshift response of the trained maps on one coarse grid of Gaussian redshift windows shared by all
DESI tracers, and the tracers against each other (one GPU):

    python -m spherexpump.nn.xkernel --name prodw --prep 1                        # window maps, once per set (CPU)
    python -m spherexpump.nn.xkernel --name prodw --z0 1.2 --runs lam0ft_s0,lam3ft_s0
    python -m spherexpump.nn.xkernel --name prodw --z0 1.2 --fit <directory with xkernel_<ztag>.npz>
    python -m spherexpump.nn.xkernel --z0 1.2 --bands <the same directory>      # clustering + shared shot noise, band by band

Windows G_j(z) = exp(-(z - z_j)^2 / 2 sigw^2) with z_j = 2 sigw, 4 sigw, ... (sigw = 0.05: 0.1, 0.2, ...),
the same for every tracer; a tracer has window j if z_j +- 2 sigw is inside its redshift range. Field of
tracer T in window j: t_Tj = (D - R) / Rbar on the footprint of T, as in kernel.py. p_Tj(z) is the
normalised selection n_T(z) G_j(z).

Why (2026-11-30). kernel.py solves for the window coefficients with the shot noise of the slices either
left in (K0) or subtracted assuming Poisson (K1). Neither is the response of a map to matter:

  * the map is partly made of the catalogue galaxies themselves (the network sees bright LRGs and BGS
    galaxies), so the cross-spectrum of the map with their slices holds a shot-noise term that K1 counts as
    response: K1 is an upper limit, K0 a lower one;
  * for the ELGs the Poisson subtraction fails: summed over windows the subtracted matrix has a negative
    eigenvalue along the uniform direction (the counts summed over redshift scatter less than Poisson).

Spectra between DIFFERENT catalogues have no shot noise. With all tracers on the same windows, per map,
tracer T and window j (sums over the modes 30 <= l <= lmax, divided by the pixel sum of the product of
the two completeness maps):

    c  = <m t_Tj>          C = <t_Tj t_Tj>          S = C - Poisson shot noise
    X  = <t_Tj t_T'j>      another tracer T' with the same window

In the Limber approximation, with R(z) the response of the map to the matter overdensity per unit z,
c = b_T int R p_Tj w, S = b_T^2 int p_Tj^2 w, X = b_T b_T' int p_Tj p_T'j w (w: the matter power per unit
z, taken as constant across a window). The response averaged over the selection of window j is then

    own, noise subtracted   R_j = b_T  c I(T, T)  / S          (the analogue of K1)
    own, as observed        R_j = b_T  c I(T, T)  / C          (K0)
    through a partner T'    R_j = b_T' c I(T, T') / X          (no shot noise anywhere)

with I(a, b) = int p_aj p_bj dz from the fine redshift histograms. The same sums give the tracers against
each other: b_T / b_T' = X I(T', T') / (S_T' I(T, T')), and the white part of the auto-spectrum of T in
units of its Poisson shot noise, (C_T - X^2 I(T,T) I(T',T') / (S_T' I(T,T')^2)) / (C_T - S_T).

`--fit` writes xkernel_fit_<ztag>.npz with these ingredients and their delete-one-cell jackknife samples
(NSIDE-8 cells), for two sets of bands: "all" (30 <= l <= lmax of the map) and "lin", per grid window the
bands with l <= 0.15 h/Mpc x chi(z_j), where the tracers at z_j follow the same linear field (at least the
first band). In "all" the ELGs fall short: their cross-spectrum with the LRGs and with the maps is below
the linear expectation at k > 0.15 h/Mpc. mm is the auto-spectrum of each map on the footprint of the
tracer over the same bands (to express a response per unit rms of the map)."""
import argparse
import json
import os

import numpy as np

from . import common as N
from . import kernel as K

TRACERS = {"BGS_BRIGHT": (0.0, 0.5), "LRG": (0.4, 1.1), "ELG_LOPnotqso": (0.8, 1.6), "QSO": (0.8, 3.5)}
SPLITS = K.SPLITS
AREAS = SPLITS + ["all"]       # "all": training, validation and held-out areas together (user, 2026-12-02)
KMAX_LIN = 0.15          # h / Mpc: "lin" keeps, for every grid window, the bands with l <= KMAX_LIN x chi(z of the window)
KEYS = ("C", "S", "X", "c", "mm")


def centres(zlo, zhi, sigw, zmax):
    g = 2 * sigw * np.arange(1, int(round(zmax / (2 * sigw))) + 1)
    return g[(g - 2 * sigw >= zlo - 1e-6) & (g + 2 * sigw <= min(zhi, zmax) + 1e-6)]


# ------------------------------------------------------------------ fit (numpy only)
def overlaps(d, sl_tr, sl_z, sigw, nt):
    """I[t', j] = int p_Tj p_t'j dz for window j (of tracer T = sl_tr[j]) and every tracer t' that has a
    window at the same centre (NaN otherwise); I[T, j] is the integral of p_Tj^2."""
    zf = np.arange(0.0, 3.6, K.DZ_FINE) + K.DZ_FINE / 2
    n = np.zeros((nt, len(zf)))
    for t in range(nt):
        e = d[f"fine_edges_{t}"]
        i0 = int(round(e[0] / K.DZ_FINE))
        n[t, i0:i0 + len(e) - 1] = np.maximum(d[f"fine_n_{t}"], 0.0)

    def p(t, z):
        w = n[t] * K.gauss(zf, z, sigw)
        return w / (w.sum() * K.DZ_FINE)

    I = np.full((nt, len(sl_z)), np.nan)
    for j, (t, z) in enumerate(zip(sl_tr, sl_z)):
        for t2 in range(nt):
            if np.any((sl_tr == t2) & np.isclose(sl_z, z)):
                I[t2, j] = (p(t, z) * p(t2, z)).sum() * K.DZ_FINE
    return I


def fit(run_dir, zt):
    path = os.path.join(run_dir, f"xkernel_{zt}.npz")
    d = np.load(path)
    tracers, maps = [str(x) for x in d["tracers"]], [str(x) for x in d["maps"]]
    sl_tr, sl_z, ok, sigw = d["sl_tr"], d["sl_z"], d["slice_ok"], float(d["sigw"])
    nt, ns = len(tracers), len(sl_z)
    names = [str(x) for x in d["names"]]
    fs = np.array([names.index(f"s{j}") for j in range(ns)])
    fm = np.array([[names.index(f"{m}@{t}") for t in tracers] for m in maps])            # [nmaps, nt]
    partner = np.full((nt, ns), -1)                                                    # window of t' at the centre of j
    for j in range(ns):
        for t2 in range(nt):
            k = np.flatnonzero((sl_tr == t2) & np.isclose(sl_z, sl_z[j]))
            if len(k):
                partner[t2, j] = k[0]
    edges, nmodes = d["edges"], d["nmodes"]
    from astropy.cosmology import Planck18
    lcut = KMAX_LIN * Planck18.comoving_distance(sl_z).value * Planck18.h                  # per window of the grid
    lin = edges[1:, None] <= lcut[None] + 1                                              # [nb, ns]
    lin[0] = True                                                                        # at least the first band
    bsets = {"all": np.ones_like(lin), "lin": lin}
    out = dict(tracers=np.array(tracers), maps=np.array(maps), sl_tr=sl_tr, sl_z=sl_z, ok=ok, sigw=sigw, ngal=d["ngal"],
               I=overlaps(d, sl_tr, sl_z, sigw, nt), lmax=int(d["lmax"]), lcut=lcut, lin_nbands=lin.sum(0), lin=lin, edges=edges,
               z0=float(d["z0"]), sigma_z=float(d["sigma_z"]))
    for t in range(nt):                                      # redshift histograms of the tracers (bins of DZ_FINE), for the selections p_Tj
        out[f"fine_edges_{t}"], out[f"fine_n_{t}"] = d[f"fine_edges_{t}"], d[f"fine_n_{t}"]
    f = nmodes / (4 * np.pi)
    fmj = fm[:, sl_tr]                                                                   # the map on the footprint of the tracer of window j

    def one(M, X, Q, mask):
        W = X[ns:ns + nt * nt].reshape(nt, nt)
        Wd = W[sl_tr, sl_tr]
        sm = lambda a: (a * mask).sum(0)                                                 # sum over the bands of each window
        C = sm(M[:, fs, fs]) / Wd
        S = C - sm(np.diag(Q)[None] * f[:, None]) / Wd
        Xr = np.full((nt, ns), np.nan)
        for t2 in range(nt):
            j = np.flatnonzero(partner[t2] >= 0)
            Xr[t2, j] = sm(M[:, fs[partner[t2]], fs])[j] / W[t2, sl_tr[j]]
        c = np.array([sm(M[:, fmj[i], fs]) / Wd for i in range(len(maps))])
        mm = np.array([sm(M[:, fmj[i], fmj[i]]) / Wd for i in range(len(maps))])
        return dict(C=C, S=S, X=Xr, c=c, mm=mm)

    for sp in [x for x in AREAS if x + "_G" in d.files]:
        s = K.Sums(path, sp)
        Q, Qc = d[sp + "_Q"], d[sp + "_Qc"]
        for bn, b in bsets.items():
            res = [one(M, X, Q if n == 0 else Q - Qc[n - 1], b) for n, (M, X) in enumerate(s.samples())]
            for k in KEYS:
                out[f"{sp}_{bn}_{k}"] = res[0][k]
                out[f"{sp}_{bn}_{k}_jk"] = np.array([r[k] for r in res[1:]]).astype(np.float32)
        out[f"{sp}_cells"] = s.cells
    np.savez(os.path.join(run_dir, f"xkernel_fit_{zt}.npz"), **out)
    print("wrote", os.path.join(run_dir, f"xkernel_fit_{zt}.npz"))


def bands(run_dir, zt, kmaxs=(0.15, 0.2, 0.3, 0.4)):
    """Band by band, for every map and grid window: the cross-spectrum of the map with the window as clustering
    plus a shared shot noise,

        c_b = beta S_b + gamma Q_b,

    S_b the noise-subtracted auto-spectrum of the window (its measured clustering, non-linear part included), Q_b
    its Poisson shot noise. gamma is the fraction of the shot noise of the window that the map carries (the map
    sees these galaxies themselves); the response is then R_j = b_T beta I(T, T) in place of b_T c I / S. Fitted
    over the bands with l <= kmax x chi(z_j) for every kmax (h/Mpc; at least three bands), weights from the
    jackknife variance of c_b; delete-one-cell jackknife samples of beta and gamma. The scale dependence of the
    map's response is assumed to be that of the tracer: compare the kmax. Writes xkernel_bands_<ztag>.npz."""
    path = os.path.join(run_dir, f"xkernel_{zt}.npz")
    d = np.load(path)
    tracers, maps = [str(x) for x in d["tracers"]], [str(x) for x in d["maps"]]
    sl_tr, sl_z = d["sl_tr"], d["sl_z"]
    nt, ns = len(tracers), len(sl_z)
    names = [str(x) for x in d["names"]]
    fs = np.array([names.index(f"s{j}") for j in range(ns)])
    fm = np.array([[names.index(f"{m}@{t}") for t in tracers] for m in maps])
    edges, nmodes = d["edges"], d["nmodes"]
    from astropy.cosmology import Planck18
    chi = Planck18.comoving_distance(sl_z).value * Planck18.h
    f = nmodes / (4 * np.pi)
    fmj = fm[:, sl_tr]
    out = dict(tracers=np.array(tracers), maps=np.array(maps), sl_tr=sl_tr, sl_z=sl_z, edges=edges, nmodes=nmodes, kmaxs=np.array(kmaxs),
               I=overlaps(d, sl_tr, sl_z, float(d["sigw"]), nt), z0=float(d["z0"]), sigma_z=float(d["sigma_z"]), chi=chi)

    def one(M, X, Q):
        Wd = X[ns:ns + nt * nt].reshape(nt, nt)[sl_tr, sl_tr]
        C = M[:, fs, fs] / Wd
        Sh = np.diag(Q)[None] * f[:, None] / Wd
        return C - Sh, Sh, np.array([M[:, fmj[i], fs] / Wd for i in range(len(maps))])        # [nb, ns], [nb, ns], [nmaps, nb, ns]

    for sp in [x for x in AREAS if x + "_G" in d.files]:
        s = K.Sums(path, sp)
        Q, Qc = d[sp + "_Q"], d[sp + "_Qc"]
        res = [one(M, X, Q if n == 0 else Q - Qc[n - 1]) for n, (M, X) in enumerate(s.samples())]
        S, Sh, c = res[0]
        cj = np.array([r[2] for r in res[1:]])
        nc = len(cj)
        cerr = np.sqrt((nc - 1) / nc * ((cj - cj.mean(0)) ** 2).sum(0))                        # [nmaps, nb, ns]
        beta, gamma = np.full((len(kmaxs), len(maps), ns), np.nan), np.full((len(kmaxs), len(maps), ns), np.nan)
        betaj, gammaj = np.full((len(kmaxs), nc, len(maps), ns), np.nan, np.float32), np.full((len(kmaxs), nc, len(maps), ns), np.nan, np.float32)
        chi2, nband = np.full((len(kmaxs), len(maps), ns), np.nan), np.zeros((len(kmaxs), ns), int)
        for ik, km in enumerate(kmaxs):
            for j in range(ns):
                sel = edges[1:] <= km * chi[j] + 1
                nband[ik, j] = sel.sum()
                if sel.sum() < 3:
                    continue
                for i in range(len(maps)):
                    w = 1.0 / cerr[i, sel, j]

                    def solve(Sx, Shx, cx):
                        A = np.stack([Sx[sel, j] * w, Shx[sel, j] * w], 1)
                        p = np.linalg.lstsq(A, cx[sel] * w, rcond=None)[0]
                        return p, float(((A @ p - cx[sel] * w) ** 2).sum())
                    (beta[ik, i, j], gamma[ik, i, j]), chi2[ik, i, j] = solve(S, Sh, c[i, :, j])
                    for n in range(nc):
                        betaj[ik, n, i, j], gammaj[ik, n, i, j] = solve(res[n + 1][0], res[n + 1][1], res[n + 1][2][i, :, j])[0]
        out.update({f"{sp}_S": S, f"{sp}_Q": Sh, f"{sp}_c": c, f"{sp}_c_err": cerr, f"{sp}_beta": beta, f"{sp}_gamma": gamma, f"{sp}_beta_jk": betaj,
                    f"{sp}_gamma_jk": gammaj, f"{sp}_chi2": chi2, f"{sp}_nband": nband, f"{sp}_cells": s.cells})
    np.savez(os.path.join(run_dir, f"xkernel_bands_{zt}.npz"), **out)
    print("wrote", os.path.join(run_dir, f"xkernel_bands_{zt}.npz"))


def bias_at(tracers, sl_tr, sl_z):
    from .target_multi import bias_ext
    b = np.zeros(len(sl_z))
    for t, tr in enumerate(tracers):
        m = sl_tr == t
        b[m] = bias_ext(tr, sl_z[m])
    return b


def responses(F, sp="train", bn="all", jk=False):
    """From an xkernel_fit file: R[how][nmaps, ns] (or the jackknife samples [ncell, nmaps, ns]) for how in
    'S' (own, noise subtracted), 'C' (own, as observed) and 'X<t>' (through tracer number t)."""
    tracers = [str(x) for x in F["tracers"]]
    sl_tr, I = F["sl_tr"], F["I"]
    b = bias_at(tracers, sl_tr, F["sl_z"])
    sfx = "_jk" if jk else ""
    g = lambda k: F[f"{sp}_{bn}_{k}{sfx}"].astype(np.float64)
    c, own = g("c"), I[sl_tr, np.arange(len(sl_tr))]
    ex = (lambda a: a[:, None]) if jk else (lambda a: a)
    out = {"S": c * b * own / ex(g("S")), "C": c * b * own / ex(g("C"))}
    X = g("X")
    for t2, tr in enumerate(tracers):
        b2 = bias_at(tracers, np.full(len(sl_tr), t2), F["sl_z"])
        with np.errstate(invalid="ignore", divide="ignore"):
            r = c * (b2 * I[t2]) / ex(X[:, t2] if jk else X[t2])
        r[..., sl_tr == t2] = np.nan
        out[f"X{t2}"] = r
    return out


# ------------------------------------------------------------------ window maps (CPU, once per set)
def window_file(root, out, tracer):
    return os.path.join(root, "runs", out, f"windows_{tracer}.npz")


def prep(a):
    """The window maps of every tracer on the blocks of the set: the same for all maps, so made once."""
    root = N.root(a.name)
    bb = np.load(os.path.join(root, "blocks.npz"))["b"]
    os.makedirs(os.path.join(root, "runs", a.out), exist_ok=True)
    for tr, (zlo, zhi) in TRACERS.items():
        zc = centres(zlo, zhi, a.sigw, a.zmax)
        D, D2, R, sl, cat = K.window_maps(bb, tr, zlo, zhi, a.sigw, 1.0, a.nproc, zc=zc)
        np.savez(window_file(root, a.out, tr), zc=zc, sigw=a.sigw, D=D, D2=D2, R=R, cat_row=cat[0], cat_z=cat[1], cat_w=cat[2],
                 fine_edges=sl["fine_edges"], fine_n=sl["fine_n"])
        print("wrote", window_file(root, a.out, tr), flush=True)


# ------------------------------------------------------------------ sums over modes (GPU)
def run(a):
    import healpy as hp
    import torch

    from ..parallel import log
    from .sht import SHT

    root, zt, dev = N.root(a.name), N.ztag(a.z0), "cuda"
    B = np.load(os.path.join(root, "blocks.npz"))
    info = json.loads(str(np.load(os.path.join(root, f"target_{zt}.npz"))["info"]))
    bb, split, cell = B["b"], B["split"], B["cell"].astype(np.int64)
    NB, valid = len(bb), N.block_valid(root)
    maps = {}
    for r in [x for x in a.runs.split(",") if x]:
        d = os.path.join(root, "runs", f"{zt}_{r}")
        if not os.path.exists(os.path.join(d, "map.npy")) or len(np.load(os.path.join(d, "rows.npy"))) != NB:
            log(f"run {r}: no map on all blocks, skipped")
            continue
        maps[r] = np.load(os.path.join(d, "map.npy")).astype(np.float32)
    tracers = list(TRACERS)
    zcs = [centres(*TRACERS[t], a.sigw, a.zmax) for t in tracers]
    ns, nt = sum(len(z) for z in zcs), len(tracers)
    nF = ns + nt * (1 + len(maps))
    F = torch.zeros((nF, NB), dtype=torch.float32, device=dev)
    X = torch.zeros((ns + nt * nt, NB), dtype=torch.float32, device=dev)
    names, ref, sl_tr, sl_z, ok, ngal, rbars, cats, bases, ones = [], [], [], [], [], [], [], [], [], []
    out = {}
    for it, tr in enumerate(tracers):
        w = np.load(window_file(root, a.out, tr))
        D, D2, R, cat = w["D"], w["D2"], w["R"], (w["cat_row"], w["cat_z"], w["cat_w"])
        if len(w["zc"]) != len(zcs[it]) or not np.allclose(w["zc"], zcs[it]) or D.shape[1] != NB:
            raise SystemExit(f"{window_file(root, a.out, tr)} was made for other windows or blocks: run --prep again")
        sl = dict(fine_edges=w["fine_edges"], fine_n=w["fine_n"])
        rall = R.sum(0, dtype=np.float64)
        cover = rall > 0
        comp = np.bincount(bb >> 4, rall, hp.nside2npix(512))[bb >> 4] / 16.0 / rall[cover].mean()
        base = valid & cover & (comp > 0)
        rbar = np.maximum(R[:, cover].mean(1, dtype=np.float64), 1e-30)
        ng = D.sum(1, dtype=np.float64)
        bt = torch.as_tensor(base, device=dev)
        ones.append(len(names))
        F[len(names)] = torch.as_tensor(np.where(base, comp, 0.0).astype(np.float32), device=dev)
        names.append(f"ones@{tr}")
        ref.append(-1)
        for j in range(len(zcs[it])):
            k = len(sl_z)
            F[len(names)] = torch.as_tensor((D[j] - R[j]) / np.float32(rbar[j]), device=dev) * bt
            X[k] = torch.as_tensor(D2[j] / np.float32(rbar[j] ** 2), device=dev) * bt          # shot-noise variance of t_j
            names.append(f"s{k}")
            ref.append(ones[it])
            sl_tr.append(it)
            sl_z.append(zcs[it][j])
        for r, m in maps.items():
            F[len(names)] = F[ones[it]] * torch.as_tensor(m, device=dev)
            names.append(f"{r}@{tr}")
            ref.append(ones[it])
        ok += (ng >= a.nmin).tolist()
        ngal += ng.tolist()
        rbars.append(rbar)
        cats.append(cat)
        bases.append(base)
        out[f"fine_edges_{it}"], out[f"fine_n_{it}"] = sl["fine_edges"], sl["fine_n"]
        log(f"{tr}: windows at {np.round(zcs[it], 2).tolist()}, weighted galaxies {np.round(ng).astype(int).tolist()}, {int(base.sum())} blocks")
        del D, D2, R
    for t1 in range(nt):
        for t2 in range(nt):
            X[ns + t1 * nt + t2] = F[ones[t1]] * F[ones[t2]]
    sl_tr, sl_z = np.array(sl_tr), np.array(sl_z)

    ms = K.ModeSums(SHT(N.NSIDE_MAP, info["lmax"], dev), B["ring"], info["lmin"], info["lmax"], N.DELTA_L)
    out.update(names=np.array(names), ref=np.array(ref), tracers=np.array(tracers), maps=np.array(list(maps)), sl_tr=sl_tr, sl_z=sl_z,
               slice_ok=np.array(ok), ngal=np.array(ngal), sigw=a.sigw, nmodes=ms.nmodes, edges=ms.edges, lmax=info["lmax"],
               z0=a.z0, sigma_z=info.get("sigma_z", N.SIGMA_Z))
    os.makedirs(os.path.join(root, "runs", a.out), exist_ok=True)
    path = os.path.join(root, "runs", a.out, f"xkernel_{zt}.npz")
    anyb = torch.as_tensor(np.any(bases, 0), device=dev)
    ct = torch.as_tensor(cell, device=dev)
    for sp in a.splits.split(","):
        dom = ms.domain(F, anyb if sp == "all" else anyb & torch.as_tensor(split == SPLITS.index(sp), device=dev), ct, X, sp)
        Qc = np.zeros((len(dom["cells"]), ns, ns))
        for it in range(nt):
            j = np.flatnonzero(sl_tr == it)
            Qc[:, j[0]:j[-1] + 1, j[0]:j[-1] + 1] = K.shot_pairs(cats[it], zcs[it], a.sigw, rbars[it], bases[it], cell, dom["cells"])
        dq = np.abs(np.diagonal(Qc.sum(0)) / np.maximum(dom["X"][:ns], 1e-30) - 1)
        log(f"{sp}: shot noise of the windows from the catalogues against the pixel sums, largest relative difference {dq.max():.2e}")
        out.update({f"{sp}_{k}": v for k, v in dom.items()})
        out.update({f"{sp}_Q": Qc.sum(0), f"{sp}_Qc": Qc})
        np.savez(path, **out)
        log(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="prodw")
    ap.add_argument("--z0", type=float, default=1.2)
    ap.add_argument("--runs", default="lam0ft_s0,lam3ft_s0")
    ap.add_argument("--sigw", type=float, default=0.05, help="sigma of the Gaussian redshift windows; centres are 2 sigma apart")
    ap.add_argument("--zmax", type=float, default=3.0, help="no windows beyond this redshift")
    ap.add_argument("--nmin", type=float, default=10000, help="windows with fewer (weighted) galaxies are flagged")
    ap.add_argument("--splits", default="train,val", help="areas to measure on: train, val, test (the held-out area), all (the three together)")
    ap.add_argument("--out", default="xkern", help="subdirectory of runs/ for the output")
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--fit", default="", help="only fit: directory with xkernel_<ztag>.npz (no GPU needed)")
    ap.add_argument("--prep", type=int, default=0, help="1: only make the window maps of the tracers (no GPU needed), once per set")
    ap.add_argument("--bands", default="", help="only the band-by-band fit of clustering plus shared shot noise: directory with xkernel_<ztag>.npz")
    a = ap.parse_args()
    if a.bands:
        bands(a.bands, N.ztag(a.z0))
    elif a.prep:
        prep(a)
    elif a.fit:
        fit(a.fit, N.ztag(a.z0))
    else:
        run(a)


if __name__ == "__main__":
    main()
