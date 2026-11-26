"""Cross-correlation of the network maps with Planck PR4 CMB lensing (one GPU):

    python -m spherexpump.nn.lensing --name lrg --z0 0.5 --runs cnn,cnn_flag

Needs the full-sky maps of spherexpump.nn.sky. As in tomoilc/apply.py of SourceLessPhotoZ, the
cross-spectrum C^{kappa m} is measured on the training area and on the rest of the sky, inside
the lensing mask, and compared with the prediction from the measured redshift kernel,

    C^{kappa m} = sum_j K_j b_j L_cmb(z_j) C^{th,j},

with K from spherexpump.nn.kernel, b_j the slice bias from the slice auto-spectrum, C^{th,j}
the Limber spectrum of the matter in the slice and L_cmb the lensing kernel (`predict`, CAMB).

Domains (pixels with valid fraction >= 0.5 inside the lensing mask):
  train     training cells of the DESI area
  heldout   validation and test cells of the DESI area
  outside   everything outside the DESI LRG area
  rest      heldout + outside
  outside_ls / outside_nols   outside, with / without Legacy Surveys DR11 coverage (NSIDE-128
            cells in which the Legacy Surveys product has Gaia sources / has none)
The masks are binary and the map means are subtracted per domain. The stored sums are those of
kernel.ModeSums; `Lensing` turns them into spectra with delete-one-cell jackknife errors."""
import argparse
import json
import os

import numpy as np

from . import common as N
from .kernel import ModeSums, Sums

DOMAINS = ["train", "heldout", "outside", "rest", "outside_ls", "outside_nols"]
COSMO = dict(H0=67.5, ombh2=0.022, omch2=0.12, ns=0.965, As=2.1e-9)       # as in SourceLessPhotoZ
C_KMS = 299792.458


# ------------------------------------------------------------------ spectra (numpy only)
class Lensing(Sums):
    def __init__(self, path, dom):
        super().__init__(path, dom)
        self.xnames = [str(x) for x in self.d["xnames"]]
        self.fsky = float(self.X[0]) / (12 * N.NSIDE_MAP ** 2)

    def cl(self, a, b, norm="n"):
        """Cross-spectrum per band of two fields and its jackknife samples. norm: the pixel sum
        of the product of the two weights ('n' binary x binary, 'c' binary x completeness)."""
        import healpy as hp
        i, j, x = self.names.index(a), self.names.index(b), self.xnames.index(norm)
        f = 4 * np.pi * hp.nside2pixarea(N.NSIDE_MAP)
        res = [M[:, i, j] / self.nmodes * f / X[x] for M, X in self.samples()]
        return res[0], np.array(res[1:])


def amplitude(meas, pred, err):
    """Best-fit amplitude of pred to meas, inverse-variance weighted over the bands (diagonal)."""
    w = 1.0 / err ** 2
    return np.sum(w * meas * pred, -1) / np.sum(w * pred * pred, -1)


def shells(z_edges, nmodes, edges, cosmo=COSMO, nonlinear=True):
    """Limber spectra of the matter in top-hat redshift slices, averaged over the bands
    (C^th [ns, nb], no RSD), and the CMB-lensing weight of each slice, L_cmb [ns]: the
    convergence per unit matter overdensity of the slice. C^{kappa delta_j} = L_cmb_j C^th_j."""
    import camb
    pars = camb.set_params(H0=cosmo["H0"], ombh2=cosmo["ombh2"], omch2=cosmo["omch2"], ns=cosmo["ns"], As=cosmo["As"])
    bg = camb.get_background(pars)
    pk = camb.get_matter_power_interpolator(pars, zmax=max(3.0, z_edges[-1] + 0.1), kmax=20.0, nonlinear=nonlinear,
                                            hubble_units=False, k_hunit=False)
    h = cosmo["H0"] / 100
    om = (cosmo["ombh2"] + cosmo["omch2"]) / h ** 2
    chi_star = bg.tau0 - bg.tau_maxvis
    ell = np.arange(edges[0], edges[-1])
    ns, nb, nsub = len(z_edges) - 1, len(nmodes), 4
    cth = np.zeros((ns, nb))
    for j in range(ns):
        dz = z_edges[j + 1] - z_edges[j]
        acc = np.zeros(len(ell))
        for z in z_edges[j] + dz * (np.arange(nsub) + 0.5) / nsub:
            chi = bg.comoving_radial_distance(z)
            acc += (dz / nsub) * bg.hubble_parameter(z) / C_KMS / chi ** 2 * pk.P(z, (ell + 0.5) / chi)
        acc /= dz ** 2
        for b in range(nb):
            s = (ell >= edges[b]) & (ell < edges[b + 1])
            cth[j, b] = np.sum((2 * ell[s] + 1) * acc[s]) / np.sum(2 * ell[s] + 1)
    zc = 0.5 * (z_edges[1:] + z_edges[:-1])
    chi = bg.comoving_radial_distance(zc)
    dchi = bg.comoving_radial_distance(z_edges[1:]) - bg.comoving_radial_distance(z_edges[:-1])
    lcmb = 1.5 * om * (cosmo["H0"] / C_KMS) ** 2 * (1 + zc) * chi * (chi_star - chi) / chi_star * dchi
    return cth, lcmb


def predict(z_edges, slice_cl, nmodes, edges, ok, cosmo=COSMO, nonlinear=True):
    """Per band and slice: C^{kappa delta_j} = b_j L_cmb(z_j) C^{th,j} [ns, nb], the slice bias b_j
    and C^{th,j}. b_j^2 = sum_b n_b C^{jj} / sum_b n_b C^{th,j} over the bands, with C^{jj} the
    shot-subtracted slice auto-spectrum."""
    cth, lcmb = shells(z_edges, nmodes, edges, cosmo, nonlinear)
    b2 = np.sum(nmodes * slice_cl, 1) / np.sum(nmodes * cth, 1)
    bias = np.where(ok & (b2 > 0), np.sqrt(np.abs(b2)), 0.0)
    return (bias * lcmb)[:, None] * cth, bias, cth


def limber_nz(p, cth, lcmb):
    """For a map delta_m = b * sum_j p_j delta_j (p: the fraction of n(z) in each slice, sum 1):
    its auto-spectrum per unit b^2, T_b = sum_j p_j^2 C^th_j, and its cross-spectrum with the
    CMB convergence per unit b, X_b = sum_j p_j L_cmb_j C^th_j."""
    return (p ** 2) @ cth, (p * lcmb) @ cth


def fit_auto(c, T, err):
    """Least squares of c = b^2 T + N over the bands (weights 1 / err^2): b^2, N. c may carry
    leading dimensions (jackknife samples)."""
    w = 1.0 / err ** 2
    s1, sT, sTT = w.sum(), (w * T).sum(), (w * T * T).sum()
    sc, scT = (w * c).sum(-1), (w * c * T).sum(-1)
    det = s1 * sTT - sT ** 2
    return (s1 * scT - sT * sc) / det, (sTT * sc - sT * scT) / det


# ------------------------------------------------------------------ sums over modes (GPU)
def run(a):
    import healpy as hp
    import torch

    from ..parallel import log
    from .sht import SHT
    from .sky import sky_dir
    root, sky, zt, dev = N.root(a.name), sky_dir(a.name), N.ztag(a.z0), "cuda"
    B = np.load(os.path.join(root, "blocks.npz"))
    T = np.load(os.path.join(root, f"target_{zt}.npz"))
    info = json.loads(str(T["info"]))
    runs = a.runs.split(",")
    maps = {r: np.load(os.path.join(sky, f"map_{zt}_{r}.npy")) for r in runs}
    valid = np.load(os.path.join(sky, "valid.npy"))
    kmask = np.load(os.path.join(sky, "kmask.npy"))
    base = kmask & (valid >= 0.5)
    for r in runs:
        base &= np.isfinite(maps[r])
    pix = np.flatnonzero(base)                                  # NESTED NSIDE-2048 pixels used
    npix = len(kmask)
    split = np.full(npix, 3, np.int8)                           # 0 train, 1 validation, 2 test, 3 outside the set
    split[B["b"]] = B["split"]
    sp = split[pix]
    inset = np.zeros(npix, bool)
    inset[B["b"]] = True

    def onset(v):                                               # a quantity of the training set on the pixels used
        full = np.zeros(npix, np.float32)
        full[B["b"]] = v
        return full[pix]

    sht = SHT(N.NSIDE_MAP, info["lmax"], dev)
    alm = np.load(os.path.join(sky, "kappa_alm.npy"))
    l, m = hp.Alm.getlm(info["lmax"])
    alm = alm[hp.Alm.getidx(hp.Alm.getlmax(alm.size), l, m)]
    ring = hp.nest2ring(N.NSIDE_MAP, pix)
    kap = sht._syn(torch.as_tensor(alm, device=dev))[torch.as_tensor(ring, device=dev)].float()
    comp = onset(T["comp"])
    pz = np.load(os.path.join(root, f"photoz_{zt}.npy"))[:, 0]
    names = ["ones", "kappa"] + runs + ["photoz_z21", "comp", "target"]
    ref = [-1, 0] + [0] * len(runs) + [0, -1, len(runs) + 3]
    F = torch.zeros((len(names), len(pix)), dtype=torch.float32, device=dev)
    F[0] = 1.0
    F[1] = kap
    for k, r in enumerate(runs):
        F[2 + k] = torch.as_tensor(maps[r][pix], device=dev)
    F[len(runs) + 2] = torch.as_tensor(onset(pz), device=dev)
    F[len(runs) + 3] = torch.as_tensor(comp, device=dev)
    F[len(runs) + 4] = torch.as_tensor(onset(T["t"]), device=dev)
    X = torch.stack([F[0], F[len(runs) + 3], F[len(runs) + 3] ** 2])
    ms = ModeSums(sht, ring, info["lmin"], info["lmax"], N.DELTA_L)
    cell = torch.as_tensor(pix >> N.CELL_SHIFT, device=dev)
    spt = torch.as_tensor(sp.astype(np.int64), device=dev)
    ls = torch.as_tensor(np.load(os.path.join(root, "star_map_nside128.npy"))[pix >> 8] > 0, device=dev)
    doms = {"train": spt == 0, "heldout": (spt == 1) | (spt == 2), "outside": spt == 3, "rest": spt != 0,
            "outside_ls": (spt == 3) & ls, "outside_nols": (spt == 3) & ~ls}
    area = hp.nside2pixarea(N.NSIDE_MAP, degrees=True)
    out = dict(names=np.array(names), ref=np.array(ref), xnames=np.array(["n", "c", "cc"]), nmodes=ms.nmodes, edges=ms.edges,
               lmax=info["lmax"])
    path = os.path.join(root, "runs", f"lensing_{zt}.npz")
    for dname in DOMAINS:
        sel = doms[dname]
        log(f"{dname}: {int(sel.sum())} pixels, {int(sel.sum()) * area:.0f} deg2")
        out.update({f"{dname}_{k}": v for k, v in ms.domain(F, sel, cell, X, dname).items()})
        np.savez(path, **out)
    log(f"wrote {path}; pixels used {len(pix)} ({len(pix) * area:.0f} deg2), of which outside the DESI set {int((~inset[pix]).sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lrg")
    ap.add_argument("--z0", type=float, default=0.5)
    ap.add_argument("--runs", default="cnn,cnn_flag")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
