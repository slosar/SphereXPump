"""CMB lensing convergence for cross-correlation with the network maps: ACT DR6 and Planck PR4 in one form.

    python -m spherexpump.nn.kappa prep --source act_dr6      [--nsim 400] [--nproc 32]      # CPU
    python -m spherexpump.nn.kappa prep --source planck_pr4
    python -m spherexpump.nn.kappa check --name prodw --z0 0.5 --run lam3ft_s0 [--nsim 20]   # CPU, healpy

Sources (public copies on NERSC):
  act_dr6      /global/cfs/cdirs/act/www/dr6_lensing_v1 (release v1, variant `baseline`; Madhavacheril et al.
               2023, Qu et al. 2023): convergence a_lm, 2 <= L <= 3000, equatorial; apodised mask at NSIDE 4096;
               400 reconstructed simulations and their input convergence (Gaussian fields).
  planck_pr4   $CFS/cmb/data/planck2020/PR4_lensing (Carron, Mirmelstein and Lewis 2022): convergence a_lm,
               Galactic; binary mask at NSIDE 2048; 480 reconstructed simulations, whose input lensing
               potential is in the FFP10 files (index + 200).

`prep` writes, in $PSCRATCH/spherex_ls/kappa/<source>/, everything in equatorial coordinates, healpy a_lm
ordering, 2 <= l <= LMAX = 2048:
  kappa_alm.npy       the data, complex128
  mask.npy            float32, NSIDE 2048 NESTED: the released mask on our pixels (ACT: mean of the four NSIDE-4096
                      children; Planck: interpolated at the rotated pixel centres)
  sims/rec_NNNN.npy   reconstructed simulations, complex64
  sims/inp_NNNN.npy   their input convergence, complex64
  nlkk.txt, meta.json

How the maps are meant to be used (README of the ACT release). The ACT mask M was applied to the CMB maps before
the quadratic estimator, so the convergence map carries about M^2. We keep the pixels where M > 0.99 (Planck:
mask > 0.9), use binary masks, and divide the sums over modes by the number of pixels, as everywhere in this
package. What is left (mask-dependent normalisation of the reconstruction, mode coupling) is a transfer function
per band, to be measured for the mask of every analysis from the simulations:

    T_b = < C_b(rec_i, inp_i) > / < C_b(inp_i, inp_i) >,     both fields with the mask of the analysis,

and the measured C^{kappa m} divided by it. `transfer` does this with healpy; `check` runs the whole chain for one
map on the training and validation areas of a set (not the test area): the cross-spectrum of the map with both
convergence maps on their common area, their transfer functions, and the ACT x Planck cross-spectrum against the
spectrum of the simulation inputs."""
import argparse
import glob
import json
import os

import numpy as np

from .. import config as C
from . import common as N

LMAX = 2048
ACT_DIR = "/global/cfs/cdirs/act/www/dr6_lensing_v1"
ACT_VARIANT = "baseline"
PR4_DIR = f"{C.CFS}/cmb/data/planck2020/PR4_lensing"
FFP10_INPUT = f"{C.CFS}/cmb/data/generic/cmb/ffp10/mc/scalar/ffp10_unlensed_scl_cmb_000_tebplm_mc_%04d.fits"
MASK_THR = {"act_dr6": 0.99, "planck_pr4": 0.9}
COORD = {"act_dr6": "C", "planck_pr4": "G"}


def kdir(source):
    return os.path.join(C.OUT_ROOT, "kappa", source)


def _files(source):
    """Data a_lm, mask, noise curve, and the list of (index, reconstruction, input) of the simulations."""
    if source == "act_dr6":
        d = os.path.join(ACT_DIR, "maps", ACT_VARIANT)
        tag = f"act_dr6_lensing_v1_{ACT_VARIANT}"
        sims = [(i, os.path.join(d, "simulations", f"kappa_alm_sim_{tag}_{i:04d}.fits"),
                 os.path.join(ACT_DIR, "sim_inputs", "kappa_alm", f"input_kappa_alm_sim_{i:04d}.fits")) for i in range(1, 401)]
        return (os.path.join(d, f"kappa_alm_data_{tag}.fits"), os.path.join(d, f"mask_act_dr6_lensing_v1_healpix_nside_4096_{ACT_VARIANT}.fits"),
                os.path.join(d, f"N_L_kk_{tag}.txt"), sims)
    if source == "planck_pr4":
        idx = sorted(int(os.path.basename(f)[8:12]) for f in glob.glob(os.path.join(PR4_DIR, "PR4_sims", "klm_sim_*_p.fits")))
        sims = [(i, os.path.join(PR4_DIR, "PR4_sims", f"klm_sim_{i:04d}_p.fits"), FFP10_INPUT % (i + 200)) for i in idx]
        return os.path.join(PR4_DIR, "PR4_klm_dat_p.fits"), os.path.join(PR4_DIR, "mask.fits.gz"), os.path.join(PR4_DIR, "PR4_nlkk_p.dat"), sims
    raise SystemExit(f"unknown source {source}")


def _trunc(alm, source):
    """a_lm cut to 2 <= l <= LMAX, in equatorial coordinates."""
    import healpy as hp
    l, m = hp.Alm.getlm(LMAX)
    lin = hp.Alm.getlmax(alm.size)
    if lin < LMAX:
        raise SystemExit(f"a_lm only to l = {lin}")
    out = np.asarray(alm, np.complex128)[hp.Alm.getidx(lin, l, m)]
    out[~np.isfinite(out)] = 0                               # the PR4 data file has a NaN monopole
    out[l < 2] = 0
    if COORD[source] == "G":
        hp.Rotator(coord=["G", "C"]).rotate_alm(out, lmax=LMAX, inplace=True)
    return out


def _one_sim(args):
    import healpy as hp
    source, i, frec, finp, out = args
    fr, fi = os.path.join(out, f"rec_{i:04d}.npy"), os.path.join(out, f"inp_{i:04d}.npy")
    if os.path.exists(fr) and os.path.exists(fi):
        return i, True
    if not (os.path.exists(frec) and os.path.exists(finp)):
        return i, False
    rec = _trunc(hp.read_alm(frec), source)
    if source == "planck_pr4":                               # the input is the lensing potential, HDU 4 of T, E, B, P
        phi = np.asarray(hp.read_alm(finp, hdu=4), np.complex128)
        l = hp.Alm.getlm(hp.Alm.getlmax(phi.size))[0]
        inp = _trunc(0.5 * l * (l + 1) * phi, source)
    else:
        inp = _trunc(hp.read_alm(finp), source)
    np.save(fi, inp.astype(np.complex64))
    np.save(fr, rec.astype(np.complex64))                    # written last: marks the pair as complete
    return i, True


def prep(source, nsim, nproc):
    import healpy as hp

    from ..parallel import log, pool_imap
    out = kdir(source)
    os.makedirs(os.path.join(out, "sims"), exist_ok=True)
    fdat, fmask, fnl, sims = _files(source)
    npix = hp.nside2npix(N.NSIDE_MAP)
    np.save(os.path.join(out, "kappa_alm.npy"), _trunc(hp.read_alm(fdat), source))
    if source == "act_dr6":
        m, hdr = hp.read_map(fmask, h=True, dtype=np.float32, nest=None)
        hdr = dict(hdr)
        if int(hdr["NSIDE"]) != 4096:
            raise SystemExit(f"ACT mask at NSIDE {hdr['NSIDE']}")
        if not str(hdr.get("ORDERING", "RING")).upper().startswith("NEST"):
            m = hp.reorder(m, r2n=True)
        mask = m.reshape(npix, 4).mean(1).astype(np.float32)             # NESTED: the four children of each pixel
        coord = str(hdr.get("COORDSYS", "not stated in the header"))
    else:
        m = hp.read_map(fmask)
        rot = hp.Rotator(coord=["C", "G"])
        mask = np.zeros(npix, np.float32)
        for lo in range(0, npix, 1 << 22):
            p = np.arange(lo, min(lo + (1 << 22), npix))
            th, ph = rot(*hp.pix2ang(N.NSIDE_MAP, p, nest=True))
            mask[p] = hp.get_interp_val(m, th, ph)
        coord = "G, rotated here"
    np.save(os.path.join(out, "mask.npy"), mask)
    open(os.path.join(out, "nlkk.txt"), "w").write(open(fnl).read())
    log(f"{source}: mask > {MASK_THR[source]} on {(mask > MASK_THR[source]).mean():.4f} of the sky "
        f"({(mask > MASK_THR[source]).mean() * 41252.96:.0f} deg2), mean of mask^2 {np.mean(mask.astype(np.float64) ** 2):.4f}")
    jobs = [(source, i, fr, fi, os.path.join(out, "sims")) for i, fr, fi in sims[:nsim]]
    done = [i for i, ok in pool_imap(_one_sim, jobs, min(nproc, max(len(jobs), 1)), f"simulations {source}") if ok]
    meta = dict(source=source, lmax=LMAX, data=fdat, mask=fmask, mask_coord=coord, mask_threshold=MASK_THR[source],
                fsky=float((mask > MASK_THR[source]).mean()), sims=sorted(done), n_sims_released=len(sims), code=N.code_version())
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    log(f"{source}: {len(done)} of {len(jobs)} simulation pairs in {out}/sims")


# ------------------------------------------------------------------ use
def load(source):
    """Data a_lm (complex128, l <= LMAX, equatorial), the mask on NSIDE 2048 NESTED, the threshold, the meta data."""
    d = kdir(source)
    return np.load(os.path.join(d, "kappa_alm.npy")), np.load(os.path.join(d, "mask.npy")), MASK_THR[source], json.load(open(os.path.join(d, "meta.json")))


def sim(source, i):
    d = os.path.join(kdir(source), "sims")
    return np.load(os.path.join(d, f"rec_{i:04d}.npy")).astype(np.complex128), np.load(os.path.join(d, f"inp_{i:04d}.npy")).astype(np.complex128)


def bands(lmin, lmax, dl=N.DELTA_L):
    e = np.arange(lmin, lmax, dl)
    return np.append(e[:-1] if lmax - e[-1] < dl / 2 and len(e) > 1 else e, lmax + 1)


def _binned(cl, edges):
    l = np.arange(len(cl))
    return np.array([np.sum((2 * l[a:b] + 1) * cl[a:b]) / np.sum(2 * l[a:b] + 1) for a, b in zip(edges[:-1], edges[1:])])


def _cross(x, y, w, lmax, edges):
    """Band means of the cross-spectrum of two RING maps inside the binary mask w, divided by its sky fraction."""
    import healpy as hp
    return _binned(hp.anafast(x * w, y * w, lmax=lmax, iter=0, pol=False), edges) / w.mean()


def transfer(source, w, lmax, edges, nsim=20):
    """T_b of the module text for the binary RING mask w, and its error from the scatter over the simulations."""
    import healpy as hp
    ids = load(source)[3]["sims"][:nsim]
    num, den = [], []
    for i in ids:
        rec, inp = (hp.alm2map(a, N.NSIDE_MAP, lmax=LMAX, pol=False) for a in sim(source, i))
        num.append(_cross(rec, inp, w, lmax, edges))
        den.append(_cross(inp, inp, w, lmax, edges))
    num, den = np.array(num), np.array(den)
    r = num / den
    return num.mean(0) / den.mean(0), r.std(0, ddof=1) / np.sqrt(len(ids)), den.mean(0)


def check(a):
    import healpy as hp

    from ..parallel import log
    root, zt = N.root(a.name), N.ztag(a.z0)
    B = np.load(os.path.join(root, "blocks.npz"))
    info = json.loads(str(np.load(os.path.join(root, f"target_{zt}.npz"))["info"]))
    m = np.load(os.path.join(root, "runs", f"{zt}_{a.run}", "map.npy")).astype(np.float64)
    npix = hp.nside2npix(N.NSIDE_MAP)
    area = hp.nside2pixarea(N.NSIDE_MAP, degrees=True)
    src = {s: load(s) for s in ("act_dr6", "planck_pr4")}
    use = N.block_valid(root) & (B["split"] < 2) & np.isfinite(m)            # training and validation areas only
    log(f"set {a.name}: {use.sum() * area:.0f} deg2 of valid training and validation blocks")
    for s, (_, mask, thr, _) in src.items():
        log(f"  inside the {s} mask: {(use & (mask[B['b']] > thr)).sum() * area:.0f} deg2")
        use = use & (mask[B["b"]] > thr)
    log(f"  inside both: {use.sum() * area:.0f} deg2")
    w = np.zeros(npix)
    w[B["ring"][use]] = 1.0
    mm = np.zeros(npix)
    mm[B["ring"][use]] = m[use] - m[use].mean()
    lmax = info["lmax"]
    edges = bands(info["lmin"], lmax)
    nmode = np.array([np.sum(2 * np.arange(x, y) + 1) for x, y in zip(edges[:-1], edges[1:])]) * w.mean()
    kap = {s: hp.alm2map(v[0], N.NSIDE_MAP, lmax=LMAX, pol=False) for s, v in src.items()}
    cmm = _cross(mm, mm, w, lmax, edges)
    out = dict(name=a.name, z0=a.z0, run=a.run, area_deg2=float(use.sum() * area), edges=edges.tolist(), nsim=a.nsim)
    np.set_printoptions(linewidth=220, precision=3, suppress=True)
    for s in src:
        ckm, ckk = _cross(kap[s], mm, w, lmax, edges), _cross(kap[s], kap[s], w, lmax, edges)
        T, Te, cin = transfer(s, w, lmax, edges, a.nsim)
        err = np.sqrt((ckk * cmm + ckm ** 2) / nmode)
        out[s] = dict(ckm=ckm.tolist(), err=err.tolist(), ckk=ckk.tolist(), transfer=T.tolist(), transfer_err=Te.tolist(), ckk_input=cin.tolist())
        log(f"{s}: transfer function per band {T}\n      +- {Te}\n      C^km / error per band (after the transfer function) {ckm / T / err}")
    x = _cross(kap["act_dr6"], kap["planck_pr4"], w, lmax, edges)
    cin = np.array(out["act_dr6"]["ckk_input"])
    Ta, Tp = np.array(out["act_dr6"]["transfer"]), np.array(out["planck_pr4"]["transfer"])
    xe = np.sqrt((np.array(out["act_dr6"]["ckk"]) * np.array(out["planck_pr4"]["ckk"]) + x ** 2) / nmode)
    log(f"ACT x Planck / spectrum of the ACT simulation inputs, per band (after both transfer functions): {x / Ta / Tp / cin}\n      +- {xe / cin}")
    ca, cp = (np.array(out[s]["ckm"]) / np.array(out[s]["transfer"]) for s in ("act_dr6", "planck_pr4"))
    ea, ep = (np.array(out[s]["err"]) for s in ("act_dr6", "planck_pr4"))
    wa = 1 / ea ** 2
    ratio = np.sum(wa * ca * cp) / np.sum(wa * cp * cp)                     # amplitude of ACT against Planck as template
    log(f"C^km, ACT {ca}\n      Planck {cp}\n      amplitude of ACT with Planck as template {ratio:.3f}; summed signal to noise ACT "
        f"{np.sqrt(np.sum((ca / ea) ** 2)):.1f}, Planck {np.sqrt(np.sum((cp / ep) ** 2)):.1f}")
    out.update(act_x_planck=x.tolist(), act_x_planck_err=xe.tolist(), ratio_act_planck=float(ratio))
    f = os.path.join(kdir("act_dr6"), f"check_{a.name}_{zt}_{a.run}.json")
    json.dump(out, open(f, "w"), indent=1)
    log(f"wrote {f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prep", "check"])
    ap.add_argument("--source", default="act_dr6", choices=list(MASK_THR))
    ap.add_argument("--nsim", type=int, default=400, help="prep: simulation pairs to convert; check: pairs used for the transfer function")
    ap.add_argument("--nproc", type=int, default=32)
    ap.add_argument("--name", default="prodw")
    ap.add_argument("--z0", type=float, default=0.5)
    ap.add_argument("--run", default="lam3ft_s0")
    a = ap.parse_args()
    if a.what == "prep":
        prep(a.source, a.nsim, a.nproc)
    else:
        check(a)


if __name__ == "__main__":
    main()
