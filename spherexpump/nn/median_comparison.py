"""Paired validation comparison of the two preprocessing choices on the same sky cells."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import common as N
from .kernel import ModeSums, Sums
from .response import jk_err


def run(a):
    import healpy as hp
    import torch

    from .sht import SHT

    old, new = (Path(N.root(name)) for name in (a.control, a.brightness))
    zt = N.ztag(a.z0)
    blocks = np.load(old / "blocks.npz")
    bb = blocks["b"]
    target = np.load(old / f"target_{zt}.npz")
    comp = target["comp"]
    info = json.loads(str(target["info"]))
    ok = N.block_valid(old) & (blocks["split"] == 1)
    bnew = np.load(new / "blocks.npz")
    if not (np.array_equal(bb, bnew["b"]) and np.array_equal(ok, N.block_valid(new) & (bnew["split"] == 1))):
        raise ValueError("the two maps require identical block lists and validation masks")
    elat = hp.Rotator(coord=["C", "E"])(*hp.pix2ang(N.NSIDE_MAP, bb, nest=True, lonlat=True), lonlat=True)[1]
    fields = [comp, target["t"], comp / np.maximum(abs(np.sin(np.radians(elat))), .05)]
    names = ["mask", "target", "zodiacal_proxy"]
    for penalty in ("lam0ft_s0", "lam3ft_s0"):
        for name, root in (("contrast", old), ("brightness", new)):
            rd = root / "runs" / f"{zt}_{penalty}"
            if not np.array_equal(np.load(rd / "rows.npy"), np.arange(len(bb))):
                raise ValueError(f"{rd} covers only part of the footprint")
            fields.append(comp * np.load(rd / "map.npy"))
            names.append(f"{name}_{penalty}")
    F = torch.as_tensor(np.asarray(fields), device="cuda", dtype=torch.float64)
    ms = ModeSums(SHT(N.NSIDE_MAP, info["lmax"]), blocks["ring"], info["lmin"], info["lmax"], N.DELTA_L)
    dom = ms.domain(F, torch.as_tensor(ok, device="cuda"), torch.as_tensor(blocks["cell"].astype(int), device="cuda"), F[:1], "validation")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    file = out / f"paired_{zt}.npz"
    np.savez(file, names=names, ref=[-1] + [0]*(len(names)-1), edges=ms.edges, nmodes=ms.nmodes,
             **{"val_"+k: v for k,v in dom.items()})
    ev = json.loads((new / "runs" / f"bandeval_{zt}_prod.json").read_text())
    w = np.array(ev["lmax"][str(info["lmax"])]["band_weight"])
    cs = []
    for M, _ in Sums(file, "val").samples():
        norm = np.sqrt(M.diagonal(axis1=1,axis2=2)[:,1:])
        cs.append(M[:,1:,1:] / (norm[:,:,None]*norm[:,None,:]))
    cs = np.array(cs)
    res = {}
    for i, stage in enumerate(("lam0ft_s0", "lam3ft_s0")):
        ix = 2 + i*2
        score = cs[:,:,0,ix:ix+2]
        weighted = np.einsum("b,sbi->si", w, score)
        diff = weighted[:,1] - weighted[:,0]
        res[stage] = dict(control=weighted[0,0], brightness=weighted[0,1], change=diff[0],
                          paired_error=jk_err(diff[1:]), band_change=(score[0,:,1]-score[0,:,0]).tolist(),
                          mutual_correlation=(w @ cs[0,:,ix,ix+1]),
                          zodiacal_first_band=cs[0,0,1,ix:ix+2].tolist())
        if not np.isclose(weighted[0,1], ev["lmax"][str(info["lmax"])]["maps"][stage]["val"]["score"], atol=1e-5):
            raise ValueError("paired calculation disagrees with the validation evaluator")
    (out / f"comparison_{zt}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control")
    p.add_argument("brightness")
    p.add_argument("z0", type=float)
    p.add_argument("out")
    run(p.parse_args())
