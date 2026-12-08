"""Measure map x DESI band powers for the direct response fit on the production footprint.

Run once on the full area, then once for each omitted region. Use the same region
index for all maps on an area. The window maps are from xkernel --prep.
"""
import argparse
from pathlib import Path

import numpy as np

from . import common as N
from . import response


def measure(a, collect_fields=None):
    import healpy as hp
    import pymaster as nmt

    root = Path(N.root(a.name))
    B = np.load(root / "blocks.npz")
    bb = B["b"]
    nside = 512
    npix = hp.nside2npix(nside)
    parent = bb // 16
    valid = N.block_valid(root)
    if a.heldout:
        valid &= B["split"] != 0
    rows = np.flatnonzero(valid)
    if not np.all(np.diff(bb[rows]) > 0):
        raise ValueError("the block list must be in NESTED order")
    if a.delete >= 0:
        if a.delete >= a.regions:
            raise ValueError("invalid jackknife region")
        q = len(rows)
        valid[rows[q * a.delete // a.regions:q * (a.delete + 1) // a.regions]] = False

    labels = a.maps.split(",")
    maps = [np.load(root / "runs" / label / "map.npy", mmap_mode="r") for label in labels]
    # At z=0.1 only ell=30..43 are linear. Resolve them without relaxing the cut.
    edges = np.r_[2, np.arange(30, 82, 4), np.arange(90, 201, 10), np.arange(220, 801, 20)]
    bins = nmt.NmtBin.from_edges(edges[:-1], edges[1:])
    lmax = int(edges[-1] - 1)
    beam = hp.pixwin(nside)[:lmax + 1]
    out = dict(maps=labels, edges=edges, regions=a.regions, delete=a.delete, heldout=a.heldout)
    for tr in ("BGS_BRIGHT", "LRG", "QSO"):
        with np.load(Path(a.windows) / f"windows_{tr}.npz") as W:
            D, R, zc = W["D"], W["R"], W["zc"]
            out[f"{tr}_fine_n"] = W["fine_n"]
            out[f"{tr}_fine_edges"] = W["fine_edges"]
            out["sigw"] = float(W["sigw"])
        rall = R.sum(axis=0, dtype=float)
        cover = rall > 0
        # The completeness and mean random counts use the same parent sample as xkernel.
        comp = np.bincount(parent, rall, minlength=npix)[parent] / (16 * rall[cover].mean())
        sel = valid & cover & (comp > 0)
        ring = hp.nest2ring(nside, parent[sel])
        def grid(values):
            return np.bincount(ring, values, minlength=npix) / 16
        mask = grid(comp[sel])
        on = mask > 0
        def field(weighted):
            x = np.divide(weighted, mask, out=np.zeros_like(mask), where=on)
            x[on] -= weighted.sum() / mask.sum()
            return nmt.NmtField(mask, [x], beam=beam, lmax=lmax, n_iter=0, lite=True)
        mf = [field(grid(m[sel] * comp[sel])) for m in maps]
        ws = nmt.NmtWorkspace.from_fields(mf[0], mf[0], bins)
        out[f"{tr}_bpw"] = ws.get_bandpower_windows()[0, :, 0, :]
        use = (D.sum(axis=1, dtype=float) >= 10000)
        if tr == "LRG":
            use &= zc < response.LRG_ZMAX
        cl = []
        slice_fields = []
        for j in np.flatnonzero(use):
            y = (D[j, sel] - R[j, sel]) / R[j, cover].mean(dtype=float)
            f = field(grid(y))
            cl.append([ws.decouple_cell(nmt.compute_coupled_cell(m, f))[0] for m in mf])
            if collect_fields is not None:
                slice_fields.append(f)
        out[f"{tr}_z"] = zc[use]
        out[f"{tr}_cl"] = np.asarray(cl)
        if collect_fields is not None:
            collect_fields(tr, mf, ws, slice_fields)
        print(tr, len(cl), flush=True)
    if collect_fields is not None:
        return out
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / f"bands_{a.delete}.npz"
    np.savez_compressed(path.with_suffix(".tmp.npz"), **out)
    path.with_suffix(".tmp.npz").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--windows", required=True)
    p.add_argument("--maps", required=True, help="comma-separated run directories under NAME/runs")
    p.add_argument("--heldout", action="store_true", help="use validation and test areas together")
    p.add_argument("--regions", type=int, default=32)
    p.add_argument("--delete", type=int, default=-1)
    p.add_argument("--out", required=True)
    measure(p.parse_args())
