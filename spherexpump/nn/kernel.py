"""Redshift kernel of the trained maps from DESI galaxies in narrow Gaussian redshift windows
(one GPU):

    python -m spherexpump.nn.kernel --name lrg --z0 0.5 --tracer LRG --zmin 0.4 --zmax 1.1 --runs cnn,shuffle
    python -m spherexpump.nn.kernel --z0 0.5 --fit <runs dir>        # kernels from the stored sums (numpy only)

A map m is written as a linear combination of window maps of a spectroscopic tracer,
m = sum_j K_j t_j + rest, with t_j = (D_j - R_j) / Rbar_j the overdensity of the galaxies weighted
with G_j(z) = exp(-(z - z_j)^2 / 2 sigw^2). The centres z_j are 2 sigw apart and start 2 sigw
inside [zmin, zmax] (Gaussian windows and not top-hat slices: user, 2026-11-24; files made
before that date hold top-hat slices of width dz and are still read). K is the least-squares
solution over the modes 30 <= l <= lmax of the target:

    sum_k K_k C_kj = C_mj,     C_kj = sum_lm Re(a_k a_j*),   C_mj = sum_lm Re(a_m a_j*).

Neighbouring windows share galaxies, so C_kj is not diagonal; the solve takes that out. With
p_j(z) the normalised selection of window j, n(z) G_j(z) / integral, the kernel as a function
of redshift is k(z) = sum_j K_j p_j(z): the response of the map per unit galaxy overdensity
per unit z. `fit_all` stores it integrated over regular bins (`Kernel.projection`), which is
what the plots and the lensing prediction use. The response to matter is k(z) b(z), b from
spherexpump.nn.bias.

Two conventions for C_kj (`fit(..., shot=...)`):

  shot=False  C is the measured spectrum, shot noise included. Exact if the map is made
              of the catalogue galaxies themselves; the target map returns its own window
              weights (a check of the code). Too low by S / (S + N) for a map that follows the
              same density field through other objects.
  shot=True   the shot noise is subtracted from C_kj: the whole matrix, because windows that
              overlap share shot noise (clustering redshifts; the convention of
              tomoilc/kernel.py in SourceLessPhotoZ). Exact in the second case, too high by
              (S + N) / S in the first.

The GPU part stores, per split and per NSIDE-8 cell, the sums over modes of all pairs of raw
fields (10 bands). Every delete-one-cell jackknife sample, with its own mean subtraction, then
follows from these small matrices (`Kernel`), without further transforms."""
import argparse
import glob
import json
import os

import numpy as np

from . import common as N

DZ_FINE = 0.005
SPLITS = ["train", "val", "test"]


# ------------------------------------------------------------------ fit (numpy only)
class Sums:
    """Stored sums over modes of one domain (ModeSums.domain): products of all pairs of raw
    fields per band, for the domain (G) and for the pieces needed to delete one cell (G1, G2);
    pixel sums of the fields (S, Sc) and of further quantities (X, Xc)."""

    def __init__(self, path, dom):
        d = np.load(path, allow_pickle=False)
        self.d = d
        self.names = [str(x) for x in d["names"]]
        self.ref = d["ref"]
        self.nmodes, self.edges = d["nmodes"], d["edges"]
        p = dom + "_"
        self.S, self.Sc = d[p + "S"], d[p + "Sc"]
        self.G, self.G1, self.G2 = d[p + "G"], d[p + "G1"], d[p + "G2"]
        self.X, self.Xc = d[p + "X"], d[p + "Xc"]
        self.cells = d[p + "cells"]

    def _derived(self, G, S):
        """Sums over modes of the mean-subtracted fields x_i = f_i - mu_i r_i, mu_i = S_i / S_ref."""
        nF = len(self.ref)
        T = np.eye(nF)
        has = self.ref >= 0
        i = np.flatnonzero(has)
        den = S[self.ref[i]]
        T[i, self.ref[i]] = -np.where(den != 0, S[i] / np.where(den != 0, den, 1.0), 0.0)
        return T @ G @ T.T

    def samples(self):
        """(M, X) for the whole domain, then with each cell left out."""
        yield self._derived(self.G, self.S), self.X
        for c in range(len(self.cells)):
            G = self.G - self.G1[c] - np.swapaxes(self.G1[c], 1, 2) + self.G2[c]
            yield self._derived(G, self.S - self.Sc[c]), self.X - self.Xc[c]


class Kernel(Sums):
    """Kernels and jackknife errors from the stored sums of one tracer and one split."""

    def __init__(self, path, split="test"):
        super().__init__(path, split)
        d = self.d
        self.ns = int(d["ns"])
        self.gauss = "z0w" in d.files                       # Gaussian windows; older files: top-hat slices
        if self.gauss:
            self.zc, self.sigw = d["z0w"], float(d["sigw"])
            self.Q, self.Qc = d[split + "_Q"], d[split + "_Qc"]       # shot noise of all pairs of windows
            self.z_edges = None
        else:
            self.z_edges, self.zc = d["z_edges"], 0.5 * (d["z_edges"][1:] + d["z_edges"][:-1])
            self.Q = self.Qc = None
        self.ok = d["slice_ok"]
        self.ngal, self.g = d["ngal"], d["g"]
        self.fine_edges, self.fine_n, self.fine_nw = d["fine_edges"], d["fine_n"], d["fine_nw"]

    def samples_q(self):
        """(M, X, Q) for the whole domain, then with each cell left out."""
        for c, (M, X) in enumerate(self.samples()):
            yield M, X, (None if self.Q is None else self.Q if c == 0 else self.Q - self.Qc[c - 1])

    def _solve(self, M, X, Q, maps, shot, bands, band):
        sl = np.flatnonzero(self.ok)
        b = np.arange(len(self.nmodes)) if bands is None else np.asarray(bands)
        C = M[b].sum(0)
        fs = np.array([self.names.index(f"slice{j}") for j in sl])        # fields of the windows
        Css = C[np.ix_(fs, fs)].copy()
        auto = np.diag(Css).copy()
        f = self.nmodes[b].sum() / (4 * np.pi)
        noise = X[sl] * f                                                 # X[:ns]: shot-noise variance sums
        if shot and Q is not None:
            Css -= Q[np.ix_(sl, sl)] * f
        elif shot:
            Css[np.diag_indices(len(sl))] -= noise
        if band is not None:
            Css = np.where(np.abs(sl[:, None] - sl[None]) <= band, Css, 0.0)
        idx = [self.names.index(m) for m in maps]
        K = np.zeros((len(maps), self.ns))
        K[:, sl] = np.linalg.solve(Css, C[np.ix_(fs, idx)]).T
        snr = np.zeros(self.ns)
        snr[sl] = (auto - noise) / auto
        return K, snr

    def fit(self, maps, shot=False, bands=None, band=None):
        """K[n_maps, ns] in the units of the map (map = sum_j K_j x window overdensity), jackknife
        samples [n_cells, n_maps, ns], and S / (S + N) of the window auto-spectra."""
        res = [self._solve(M, X, Q, maps, shot, bands, band) for M, X, Q in self.samples_q()]
        return res[0][0], np.array([r[0] for r in res[1:]]), res[0][1]

    def projection(self):
        """Regular bins in z (width = the spacing of the windows) and P[ns, nbin], the fraction of
        the selection n(z) G_j(z) of window j inside each bin. K @ P is the kernel integrated
        over the bins. For files with top-hat slices: the slices themselves and the identity."""
        if not self.gauss:
            return self.z_edges, np.eye(self.ns)
        zmin, zmax = self.fine_edges[0], self.fine_edges[-1]
        dzb = float(np.round((self.zc[1] - self.zc[0]) / DZ_FINE) * DZ_FINE)
        edges = zmin + dzb * np.arange(int(round((zmax - zmin) / dzb)) + 1)
        h = DZ_FINE / 10
        zg = np.arange(zmin + h / 2, zmax, h)
        n = np.maximum(self.fine_n, 0.0)[np.minimum(((zg - zmin) / DZ_FINE).astype(int), len(self.fine_n) - 1)]
        P = np.zeros((self.ns, len(edges) - 1))
        for j in range(self.ns):
            w = n * gauss(zg, self.zc[j], self.sigw)
            if w.sum() > 0:
                P[j] = np.histogram(zg, edges, weights=w / w.sum())[0]
        return edges, P

    def slice_cl(self):
        """Shot-subtracted auto-spectrum of every slice per band, C_l units ([ns, nb]), for the
        slice bias: sum over modes / modes, minus the noise, times 4 pi Omega_pix / sum of c^2."""
        import healpy as hp
        M = self._derived(self.G, self.S)
        fs = [self.names.index(f"slice{j}") for j in range(self.ns)]
        auto = np.array([M[:, f, f] for f in fs]) / self.nmodes[None]
        norm = 4 * np.pi * hp.nside2pixarea(N.NSIDE_MAP) / self.X[self.ns]
        return (auto - self.X[:self.ns, None] / (4 * np.pi)) * norm

    def target_pz(self):
        """Target n(z): the weighted redshift distribution times the window, per unit z."""
        zf = 0.5 * (self.fine_edges[1:] + self.fine_edges[:-1])
        return zf, self.fine_nw / (self.fine_nw.sum() * np.diff(self.fine_edges))


NSIG = 5.0       # the windows are cut at this many sigma


def gauss(z, z0, sig):
    x = (z - z0) / sig
    return np.where(np.abs(x) < NSIG, np.exp(-0.5 * x ** 2), 0.0)


def window_centres(zmin, zmax, sigw):
    lo, hi = zmin + 2 * sigw, zmax - 2 * sigw
    return np.linspace(lo, hi, int(round((hi - lo) / (2 * sigw))) + 1)


def jk_err(x):
    n = x.shape[0]
    return np.sqrt((n - 1) / n * ((x - x.mean(0)) ** 2).sum(0))


def fit_all(run_dir, zt, bias_json=None):
    """Kernels of every map for every tracer file in run_dir, all splits, both conventions:
    writes the small kernel_fit_<zt>.npz used by the plots. K and its jackknife samples are in
    the units of each map and integrated over regular bins in z (`Kernel.projection`; for
    Gaussian windows the window coefficients are stored as well, `_Kw`, `_Jw`). `<tracer>_bias`
    is the smooth b(z) of spherexpump.nn.bias at the bin centres (the nearest measured value
    outside its range), if that fit exists."""
    from . import bias as B
    bias_json = bias_json or B.DATA
    out = {}
    for path in sorted(glob.glob(os.path.join(run_dir, f"kernel_{zt}_*.npz"))):
        tr = os.path.basename(path)[len(f"kernel_{zt}_"):-4]
        if tr == "fit":
            continue
        have = np.load(path).files
        for sp in [x for x in SPLITS if x + "_G" in have]:
            k = Kernel(path, sp)
            edges, P = k.projection()
            maps = [n for n in k.names if not n.startswith(("ones", "slice"))]
            for shot in (0, 1):
                K, jk, snr = k.fit(maps, shot=bool(shot))
                out[f"{tr}_{sp}_K{shot}"], out[f"{tr}_{sp}_J{shot}"] = K @ P, (jk @ P).astype(np.float32)
                if k.gauss:
                    out[f"{tr}_{sp}_Kw{shot}"], out[f"{tr}_{sp}_Jw{shot}"] = K, jk.astype(np.float32)
            wsum = np.maximum(P.sum(0), 1e-30)
            out[f"{tr}_{sp}_snr"], out[f"{tr}_{sp}_cells"] = (snr @ P) / wsum, k.cells
            if not k.gauss:
                out[f"{tr}_{sp}_slice_cl"] = k.slice_cl()
            M = k._derived(k.G, k.S).sum(0)                      # rms of each map over the modes (arbitrary common factor)
            out[f"{tr}_{sp}_rms"] = np.sqrt([M[k.names.index(m), k.names.index(m)] for m in maps])
        zf, nz = k.target_pz()
        zb = 0.5 * (edges[1:] + edges[:-1])
        if k.gauss:                                          # per bin, from the fine histograms
            nfb = int(round((edges[1] - edges[0]) / DZ_FINE))
            ngal = k.fine_n.reshape(-1, nfb).sum(1)
            g = k.fine_nw.reshape(-1, nfb).sum(1) / max(k.fine_nw.sum(), 1e-30)
            ok = (k.ok.astype(float) @ P) > 0.5 * wsum
            # a bin beyond the first or last window centre is only partly covered by the windows
            # (sum_j K_j p_j(z) cannot follow the kernel there): not usable
            zu = k.zc[k.ok]
            ok &= (edges[:-1] > zu.min() - 1e-6) & (edges[1:] < zu.max() + 1e-6)
            out.update({f"{tr}_z0w": k.zc, f"{tr}_sigw": k.sigw, f"{tr}_okw": k.ok, f"{tr}_P": P})
        else:
            ngal, g, ok = k.ngal, k.g, k.ok
        out.update({f"{tr}_maps": np.array(maps), f"{tr}_z_edges": edges, f"{tr}_ok": ok, f"{tr}_g": g,
                    f"{tr}_ngal": ngal, f"{tr}_zfine": zf, f"{tr}_target_pz": nz})
        if os.path.exists(bias_json) and tr in json.load(open(bias_json))["tracers"]:
            out[f"{tr}_bias"] = B.bias_of(tr, zb, bias_json, clip=True)
    out.update(nmodes=k.nmodes, edges=k.edges)
    np.savez(os.path.join(run_dir, f"kernel_fit_{zt}.npz"), **out)
    print("wrote", os.path.join(run_dir, f"kernel_fit_{zt}.npz"), "from", len(out), "arrays")


class ModeSums:
    """GPU side: a_lm of masked fields given on a set of NSIDE-2048 pixels, and the sums over
    the modes of each band of the products of all pairs of fields, for a domain and for each of
    its NSIDE-8 cells (see Sums)."""

    def __init__(self, sht, ring, lmin, lmax, dl):
        import torch
        self.torch, self.sht, self.dev = torch, sht, sht.device
        self.edges, bidx, self.nmodes = sht.bands(lmin, lmax, dl)
        self.nb = len(self.nmodes)
        order = torch.argsort(bidx, stable=True)
        self.order = order[bidx[order] < self.nb]                      # modes in the bands, band by band
        cnt = torch.bincount(bidx[self.order], minlength=self.nb).cpu().numpy()
        self.off = np.concatenate([[0], np.cumsum(cnt)])
        self.sq = torch.sqrt(sht.mult[self.order].double())
        self.ring = torch.as_tensor(ring, device=self.dev)
        self.buf = torch.zeros(sht.npix, dtype=torch.float64, device=self.dev)

    def alms(self, F, rows):
        """a_lm of the fields F[nF, n pixels] restricted to `rows`, times sqrt(multiplicity)."""
        torch = self.torch
        out = torch.zeros((F.shape[0], len(self.order)), dtype=torch.complex128, device=self.dev)
        pix = self.ring[rows]
        for k in range(F.shape[0]):
            self.buf[pix] = F[k, rows].double()
            out[k] = self.sht._adj(self.buf)[self.order] * self.sq
        self.buf[pix] = 0.0
        return out

    def gram(self, x, y):
        o = self.off
        return self.torch.stack([x.real[:, o[b]:o[b + 1]] @ y.real[:, o[b]:o[b + 1]].T
                                 + x.imag[:, o[b]:o[b + 1]] @ y.imag[:, o[b]:o[b + 1]].T for b in range(self.nb)]).cpu().numpy()

    def domain(self, F, sel, cell, X, label=""):
        """Sums for the pixels `sel` (bool tensor); cell: NSIDE-8 cell of every pixel (tensor);
        X[nx, n pixels]: further quantities summed over pixels."""
        import time

        from ..parallel import log
        torch, t0 = self.torch, time.time()
        A = self.alms(F, torch.nonzero(sel)[:, 0])
        cells = torch.unique(cell[sel]).cpu().numpy()
        G1, G2, Sc, Xc = [], [], [], []
        for n, c in enumerate(cells):
            rows = torch.nonzero(sel & (cell == int(c)))[:, 0]
            x = self.alms(F, rows)
            G1.append(self.gram(A, x))
            G2.append(self.gram(x, x))
            Sc.append(F[:, rows].sum(1, dtype=torch.float64).cpu().numpy())
            Xc.append(X[:, rows].sum(1, dtype=torch.float64).cpu().numpy())
            if n % 50 == 0:
                log(f"{label}: cell {n + 1}/{len(cells)}, {time.time() - t0:.0f} s")
        Sc, Xc = np.array(Sc), np.array(Xc)
        log(f"{label}: {len(cells)} cells, {F.shape[0]} fields, {time.time() - t0:.0f} s")
        return dict(G=self.gram(A, A), G1=np.array(G1), G2=np.array(G2), S=Sc.sum(0), Sc=Sc, X=Xc.sum(0), Xc=Xc, cells=cells)


# ------------------------------------------------------------------ window maps (CPU)
_BB = None


def _read(args):
    import fitsio
    import healpy as hp
    path, zmin, zmax, is_data = args
    d = fitsio.read(path, columns=["RA", "DEC", "Z", "WEIGHT"])
    p = hp.ang2pix(N.NSIDE_MAP, d["RA"], d["DEC"], nest=True, lonlat=True)
    row = np.minimum(np.searchsorted(_BB, p), len(_BB) - 1)
    keep = (_BB[row] == p) & (d["Z"] >= zmin) & (d["Z"] < zmax)
    o = np.argsort(d["Z"][keep], kind="stable")              # sorted in z: every window is one stretch
    return row[keep][o].astype(np.int32), d["Z"][keep][o].astype(np.float32), d["WEIGHT"][keep][o].astype(np.float32), is_data


def window_maps(bb, tracer, zmin, zmax, sigw, z0, nproc, sigma=N.SIGMA_Z, zc=None):
    """D, sum of squared weights and R of every Gaussian window on the blocks, [ns, NB] float32;
    the fine histograms; and the galaxies (row, z, weight) for the shot noise of pairs of
    windows. zc: the window centres, if not those of `window_centres`."""
    from .. import config as C
    from ..parallel import log, pool_imap
    from .target import window
    global _BB
    _BB = bb
    zc = window_centres(zmin, zmax, sigw) if zc is None else np.asarray(zc, np.float64)
    ns, NB = len(zc), len(bb)
    D, D2, R = (np.zeros((ns, NB), np.float32) for _ in range(3))
    fine = zmin + DZ_FINE * np.arange(int(round((zmax - zmin) / DZ_FINE)) + 1)
    fn, fnw, cat = np.zeros(len(fine) - 1), np.zeros(len(fine) - 1), []
    for cap in ("NGC", "SGC"):
        rans = sorted(glob.glob(os.path.join(C.LSS_DIR, f"{tracer}_{cap}_*_clustering.ran.fits")))
        jobs = [(os.path.join(C.LSS_DIR, f"{tracer}_{cap}_clustering.dat.fits"), zmin, zmax, True)]
        jobs += [(f, zmin, zmax, False) for f in rans]
        rcap, dsum = np.zeros((ns, NB), np.float32), np.zeros(ns)
        for row, z, w, is_data in pool_imap(_read, jobs, min(nproc, len(jobs)), f"windows {tracer} {cap}"):
            z, w = z.astype(np.float64), w.astype(np.float64)
            lo, hi = np.searchsorted(z, zc - NSIG * sigw), np.searchsorted(z, zc + NSIG * sigw)
            if is_data:
                cat.append((row, z, w))
                fn += np.histogram(z, fine, weights=w)[0]
                fnw += np.histogram(z, fine, weights=w * window(z, z0, sigma))[0]
            for j in range(ns):
                r_ = row[lo[j]:hi[j]]
                ww = w[lo[j]:hi[j]] * np.exp(-0.5 * ((z[lo[j]:hi[j]] - zc[j]) / sigw) ** 2)
                if is_data:
                    D[j] += np.bincount(r_, ww, NB)
                    D2[j] += np.bincount(r_, ww ** 2, NB)
                    dsum[j] = ww.sum()
                else:
                    rcap[j] += np.bincount(r_, ww, NB)
        alpha = dsum / np.maximum(rcap.sum(1, dtype=np.float64), 1e-30)
        R += rcap * alpha[:, None].astype(np.float32)
        log(f"{tracer} {cap}: {len(rans)} random files, weighted galaxies per window {np.round(dsum).astype(int).tolist()}")
    cat = tuple(np.concatenate([c[i] for c in cat]) for i in range(3))
    info = dict(z0w=zc, sigw=sigw, fine_edges=fine, fine_n=fn, fine_nw=fnw, g=np.zeros(ns))
    return D, D2, R, info, cat


def shot_pairs(cat, zc, sigw, rbar, base, cell, cells):
    """Shot noise of every pair of windows, per NSIDE-8 cell: Qc[cell, k, j] = sum over the
    galaxies of the cell (in used blocks) of w^2 G_k G_j / (Rbar_k Rbar_j)."""
    row, z, w = cat
    keep = base[row]
    row, z, w = row[keep], z[keep], w[keep]
    c = cell[row]
    o = np.argsort(c, kind="stable")
    c, z, w = c[o], z[o], w[o]
    Qc = np.zeros((len(cells), len(zc), len(zc)))
    lo, hi = np.searchsorted(c, cells), np.searchsorted(c, cells, side="right")
    for n in range(len(cells)):
        g = w[lo[n]:hi[n], None] * gauss(z[lo[n]:hi[n], None], zc[None], sigw) / rbar[None]
        Qc[n] = g.T @ g
    return Qc


# ------------------------------------------------------------------ sums over modes (GPU)
def run(a):
    import healpy as hp
    import torch

    from ..parallel import log
    from .sht import SHT

    root, zt, dev = N.root(a.name), N.ztag(a.z0), "cuda"
    B = np.load(os.path.join(root, "blocks.npz"))
    T = np.load(os.path.join(root, f"target_{zt}.npz"))
    info = json.loads(str(T["info"]))
    set_tracer = json.load(open(os.path.join(root, "target.json")))["tracer"]
    baux_valid = np.load(os.path.join(root, "baux.npy"))[:, 1]
    bb, split, cell = B["b"], B["split"], B["cell"]
    NB = len(bb)

    D, D2, R, sl, cat = window_maps(bb, a.tracer, a.zmin, a.zmax, a.sigw, a.z0, a.nproc, info.get("sigma_z", N.SIGMA_Z))
    ns = D.shape[0]
    rall = R.sum(0, dtype=np.float64)
    cover = rall > 0
    if a.tracer == set_tracer:
        comp = T["comp"].astype(np.float64)                   # the weighting of training and evaluation
    else:
        r512 = np.bincount(bb >> 4, rall, hp.nside2npix(512))[bb >> 4] / 16.0
        comp = r512 / rall[cover].mean()
    base = N.block_valid(root) & cover & (comp > 0)
    ngal = D.sum(1, dtype=np.float64)
    slice_ok = ngal >= a.nmin
    rbar = np.maximum(R[:, cover].mean(1, dtype=np.float64), 1e-30)
    log(f"{a.tracer}: {ns} Gaussian windows of sigma {a.sigw} from {sl['z0w'][0]:.3f} to {sl['z0w'][-1]:.3f}, "
        f"{int(slice_ok.sum())} with >= {a.nmin} weighted galaxies; {int(base.sum())} of {NB} blocks used")

    # raw fields: every one is zero outside `base`; the split or the cell selects rows
    names, ref, rows_f = ["ones"], [-1], [comp]
    for j in range(ns):
        names.append(f"slice{j}")
        ref.append(0)
        rows_f.append(None)                                   # filled on the GPU below
    if a.tracer == set_tracer:
        names.append("target")
        ref.append(0)
        rows_f.append(T["t"].astype(np.float64))
    maps = {}
    for r in [x for x in a.runs.split(",") if x]:
        d = os.path.join(root, "runs", f"{zt}_{r}")
        if not os.path.exists(os.path.join(d, "map.npy")) or len(np.load(os.path.join(d, "rows.npy"))) != NB:
            log(f"run {r}: no map on all blocks, skipped")
            continue
        m = np.load(os.path.join(d, "map.npy")).astype(np.float64)
        seed = json.load(open(os.path.join(d, "config.json"))).get("shuffle", 0)
        ok = None
        if seed:                                              # the blocks that had data in the shuffled run
            _, src = N.shuffle_source(bb & 4095, B["tile_nb"], seed)
            ok = (src >= 0) & (baux_valid[np.maximum(src, 0)] >= 0.5)
        maps[r] = (m, ok)
    fpz = os.path.join(root, f"photoz_{zt}.npy")              # reference map; not every window of a set has one
    if os.path.exists(fpz):
        pz = np.load(fpz)
        maps["photoz_z21"], maps["photoz_z22"] = (pz[:, 0].astype(np.float64), None), (pz[:, 1].astype(np.float64), None)
    for r, (m, ok) in maps.items():
        if ok is None:
            names.append(r)
            ref.append(0)
            rows_f.append(comp * m)
        else:
            names += [f"ones_{r}", r]
            ref += [-1, len(names) - 2]
            rows_f += [comp * ok, comp * ok * m]
    nF = len(names)

    F = torch.zeros((nF, NB), dtype=torch.float32, device=dev)
    for k, v in enumerate(rows_f):
        if v is not None:
            F[k] = torch.as_tensor(np.where(base, v, 0.0).astype(np.float32), device=dev)
    bt = torch.as_tensor(base, device=dev)
    for j in range(ns):
        t = torch.as_tensor((D[j] - R[j]) / rbar[j], device=dev)
        F[1 + j] = torch.where(bt, t, torch.zeros_like(t))
    Qmap = torch.as_tensor(D2 / (rbar[:, None] ** 2).astype(np.float32), device=dev) * bt     # shot-noise variance of t_j
    del D, D2, R

    ms = ModeSums(SHT(N.NSIDE_MAP, info["lmax"], dev), B["ring"], info["lmin"], info["lmax"], N.DELTA_L)
    X = torch.cat([Qmap, (F[0] ** 2)[None]])                      # shot-noise variances, and c^2 for the normalisation
    out = dict(names=np.array(names), ref=np.array(ref), ns=ns, slice_ok=slice_ok, ngal=ngal, rbar=rbar,
               nmodes=ms.nmodes, edges=ms.edges, tracer=a.tracer, lmax=info["lmax"], **sl)
    os.makedirs(os.path.join(root, "runs", a.out), exist_ok=True)
    path = os.path.join(root, "runs", a.out, f"kernel_{zt}_{a.tracer}.npz")
    ct = torch.as_tensor(cell.astype(np.int64), device=dev)
    for sp in a.splits.split(","):
        selt = bt & torch.as_tensor(split == SPLITS.index(sp), device=dev)
        dom = ms.domain(F, selt, ct, X, f"{a.tracer} {sp}")
        Qc = shot_pairs(cat, sl["z0w"], a.sigw, rbar, base, cell.astype(np.int64), dom["cells"])
        dq = np.abs(np.diagonal(Qc.sum(0)) / np.maximum(dom["X"][:ns], 1e-30) - 1)[slice_ok]
        log(f"{a.tracer} {sp}: shot noise of the windows from the catalogue against the pixel sums, largest relative difference {dq.max():.2e}")
        out.update({f"{sp}_{k}": v for k, v in dom.items()})
        out.update({f"{sp}_Q": Qc.sum(0), f"{sp}_Qc": Qc})
        np.savez(path, **out)
        log(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lrg")
    ap.add_argument("--z0", type=float, default=0.5)
    ap.add_argument("--runs", default="cnn")
    ap.add_argument("--tracer", default="LRG")
    ap.add_argument("--zmin", type=float, default=0.4)
    ap.add_argument("--zmax", type=float, default=1.1)
    ap.add_argument("--sigw", type=float, default=0.01, help="sigma of the Gaussian redshift windows; centres are 2 sigma apart")
    ap.add_argument("--nmin", type=float, default=10000, help="windows with fewer (weighted) galaxies are not used")
    ap.add_argument("--splits", default="train,val", help="areas to measure on; test only for the finally chosen model")
    ap.add_argument("--out", default=".", help="subdirectory of runs/ for the output (a second set of runs)")
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--fit", default="", help="only fit: directory with kernel_<ztag>_<tracer>.npz (no GPU needed)")
    ap.add_argument("--bias", default="", help="with --fit: the bias file of spherexpump.nn.bias (default: the one in the package)")
    a = ap.parse_args()
    if a.fit:
        fit_all(a.fit, N.ztag(a.z0), a.bias or None)
    else:
        run(a)


if __name__ == "__main__":
    main()
