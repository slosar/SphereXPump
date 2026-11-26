"""Evaluation of trained maps against the target (one GPU):

    python -m spherexpump.nn.analyze --name lrg --z0 0.5 --runs cnn,linear,null

For every run and for the photo-z reference maps: correlation per band on the three splits, and
delete-one-cell jackknife errors on the test split (NSIDE-8 cells, the units of the split).
Writes runs/analysis_<ztag>.json and low-resolution maps for the plots."""
import argparse
import json
import os

import healpy as hp
import numpy as np
import torch

from . import common as N
from .sht import SHT, Correlator

SPLITS = ["train", "val", "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lrg")
    ap.add_argument("--z0", type=float, default=0.5)
    ap.add_argument("--runs", default="cnn")
    ap.add_argument("--ens", default="", help="averages of runs as further maps: name=run1+run2+run3,name2=... "
                    "(every map divided by its rms over the valid blocks first)")
    ap.add_argument("--tag", default="", help="suffix of the output file; with a tag no low-resolution maps are written")
    a = ap.parse_args()
    root, zt, dev = N.root(a.name), N.ztag(a.z0), "cuda"
    B = np.load(os.path.join(root, "blocks.npz"))
    T = np.load(os.path.join(root, f"target_{zt}.npz"))
    info = json.loads(str(T["info"]))
    bvalid = np.load(os.path.join(root, "baux.npy"))[:, 1] >= 0.5
    split, cell = B["split"], B["cell"]
    f8 = dict(dtype=torch.float64, device=dev)
    comp, t = torch.tensor(T["comp"], **f8), torch.tensor(T["t"], **f8)
    cor = Correlator(SHT(N.NSIDE_MAP, info["lmax"], dev), B["ring"], info["lmin"], info["lmax"], N.DELTA_L)

    maps, valid_of = {}, {}
    baux_valid = np.load(os.path.join(root, "baux.npy"))[:, 1]
    for r in a.runs.split(","):
        d = os.path.join(root, "runs", f"{zt}_{r}")
        rows = np.load(os.path.join(d, "rows.npy"))
        if len(rows) != len(split):
            print(f"run {r}: map on a subset of the blocks, skipped")
            continue
        maps[r] = np.load(os.path.join(d, "map.npy")).astype(np.float64)
        seed = json.load(open(os.path.join(d, "config.json"))).get("shuffle", 0)
        if seed:                                    # the blocks that had data in the shuffled run
            _, src = N.shuffle_source(B["b"] & 4095, B["tile_nb"], seed)
            valid_of[r] = (src >= 0) & (baux_valid[np.maximum(src, 0)] >= 0.5)
            print(f"run {r}: tiles shuffled with seed {seed}, {(src >= 0).mean():.3f} of the blocks have data")
    for spec in [x for x in a.ens.split(",") if x]:
        name, members = spec.split("=")
        members = [m for m in members.split("+") if m in maps]
        tr = bvalid & (split == 0)                  # mean and scatter of each member from the training area only
        maps[name] = np.mean([(maps[m] - maps[m][tr].mean()) / maps[m][tr].std() for m in members], 0)
        print(f"ensemble {name}: mean of {members}")
    fref = os.path.join(root, f"photoz_{zt}.npy")
    if os.path.exists(fref):
        ref = np.load(fref)
        maps["photoz_z21"], maps["photoz_z22"] = ref[:, 0].astype(np.float64), ref[:, 1].astype(np.float64)
    maps["outlier_frac"] = np.load(os.path.join(root, "baux.npy"))[:, 3].astype(np.float64)   # no network at all

    def stats(v, sel):
        s = torch.tensor(sel, **f8)
        ta = cor.alm(t, s, c=comp)
        return cor.r_bands(cor.alm(v, comp * s), ta)

    sel = {s: bvalid & (split == i) for i, s in enumerate(SPLITS)}
    nsum = float((T["nvar"] * sel["train"]).sum())
    wb, snr = cor.band_weights(cor.alm(t, torch.tensor(sel["train"], **f8), c=comp), nsum)
    wb = torch.tensor(wb / wb.sum(), **f8)
    # correlation that a noiseless tracer of the galaxy field would reach, per split: sqrt(S / (S + N))
    ceiling = {}
    for sp in SPLITS:
        _, sn = cor.band_weights(cor.alm(t, torch.tensor(sel[sp], **f8), c=comp), float((T["nvar"] * sel[sp]).sum()))
        ceiling[sp] = np.sqrt(sn).tolist()

    def summary(v, mask):
        r, x, aa, tt = stats(v, mask)
        return np.concatenate([r.cpu().numpy(), [(wb * r).sum().item(), (x.sum() / torch.sqrt(aa.sum() * tt.sum())).item()]])

    out = {"edges": cor.edges.tolist(), "nmodes": cor.nmodes.tolist(), "target_snr": snr.tolist(),
           "band_weight": wb.cpu().numpy().tolist(), "info": info, "maps": {}, "ceiling": ceiling,
           "n_blocks": {s: int(sel[s].sum()) for s in SPLITS}}
    tcells = np.unique(cell[sel["test"]])
    out["n_test_cells"] = int(len(tcells))
    out["test_cells"] = tcells.tolist()
    th, ph = hp.pix2ang(N.NSIDE_CELL, tcells, nest=True)
    out["test_cells_radec"] = np.c_[np.degrees(ph), 90 - np.degrees(th)].tolist()
    out["test_cells_nblocks"] = [int((sel["test"] & (cell == c)).sum()) for c in tcells]
    for name, v in maps.items():
        vt = torch.tensor(v, **f8)
        ok = valid_of.get(name, True)
        res = {}
        for s in SPLITS:
            x = summary(vt, sel[s] & ok)
            res[s] = {"r": x[:-2].tolist(), "score": float(x[-2]), "r_all": float(x[-1])}
        jk = np.array([summary(vt, sel["test"] & ok & (cell != c)) for c in tcells])
        err = np.sqrt((len(tcells) - 1) / len(tcells) * ((jk - jk.mean(0)) ** 2).sum(0))
        res["test"].update(r_err=err[:-2].tolist(), score_err=float(err[-2]), r_all_err=float(err[-1]),
                           jk_score=jk[:, -2].tolist())       # score with each test cell left out
        out["maps"][name] = res
        print(f"{name:12s} test score {res['test']['score']:+.4f} +- {err[-2]:.4f}  all modes {res['test']['r_all']:+.4f} +- {err[-1]:.4f}"
              f"  (train {res['train']['score']:+.4f}, val {res['val']['score']:+.4f})")
    json.dump(out, open(os.path.join(root, "runs", f"analysis_{zt}{a.tag}.json"), "w"), indent=1)
    if a.tag:
        return

    # low-resolution maps for a picture: weighted means on NSIDE 128, NESTED
    lo = B["b"] >> 8
    npl = hp.nside2npix(128)
    w = (T["comp"] * bvalid).astype(np.float64)
    den = np.bincount(lo, w, npl)
    low = {"weight": den.astype(np.float32), "split": np.bincount(lo, w * split, npl) / np.maximum(den, 1e-9),
           "target": (np.bincount(lo, T["t"] * bvalid, npl) / np.maximum(den, 1e-9)).astype(np.float32)}
    for name, v in maps.items():
        low[name] = (np.bincount(lo, w * v, npl) / np.maximum(den, 1e-9)).astype(np.float32)
    np.savez(os.path.join(root, "runs", f"lowres_{zt}.npz"), **low)


if __name__ == "__main__":
    main()
