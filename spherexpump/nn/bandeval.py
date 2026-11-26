"""Band correlations of trained maps with the target on the train and validation areas only, for
one or several largest multipoles (one GPU):

    python -m spherexpump.nn.bandeval --name lrg --z0 0.5 --runs wc_nobit_s0,wc_l800_s0 --lmax 0,800 --tag _l800

Used to compare runs trained with different lmax on the same bands: a run's own validation score
(final.json) is defined on the bands it was trained on. --lmax 0 is the lmax of the target file.
The band weights are those of train.py (modes x S / (S + N) of the target on the training area)
for the lmax in question. The test area is not touched. Writes runs/bandeval_<ztag><tag>.json.

--off a,b,...: also the leak into the off-target windows target_<a>.npz, ... as in train.py (band
correlation with the part of the window orthogonal to the target; "leak" is its weighted mean over
the bands, "pen" the weighted sum of squares over bands and windows), and "r_off", the plain
weighted band correlation with each window."""
import argparse
import json
import os

import numpy as np
import torch

from . import common as N
from .sht import SHT, Correlator

SPLITS = ["train", "val"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lrg")
    ap.add_argument("--z0", type=float, default=0.5)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--lmax", default="0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--off", default="", help="off-target windows (target_<name>.npz of the set): leak of every map into them")
    a = ap.parse_args()
    root, zt, dev = N.root(a.name), N.ztag(a.z0), "cuda"
    B = np.load(os.path.join(root, "blocks.npz"))
    T = np.load(os.path.join(root, f"target_{zt}.npz"))
    info = json.loads(str(T["info"]))
    bvalid = np.load(os.path.join(root, "baux.npy"))[:, 1] >= 0.5
    split = B["split"]
    f8 = dict(dtype=torch.float64, device=dev)
    comp, t = torch.tensor(T["comp"], **f8), torch.tensor(T["t"], **f8)
    sel = {s: torch.tensor(bvalid & (split == i), **f8) for i, s in enumerate(SPLITS)}
    nsum = float((T["nvar"] * (bvalid & (split == 0))).sum())

    offs = []
    for nm in [x for x in a.off.split(",") if x]:
        To = np.load(os.path.join(root, f"target_{nm}.npz"))
        offs.append((torch.tensor(To["t"], **f8), torch.tensor(To["comp"], **f8)))

    maps = {}
    for r in a.runs.split(","):
        d = os.path.join(root, "runs", f"{zt}_{r}")
        if not os.path.exists(os.path.join(d, "map.npy")):
            print(f"run {r}: no map, skipped", flush=True)
            continue
        if len(np.load(os.path.join(d, "rows.npy"))) != len(split):
            print(f"run {r}: map on a subset of the blocks, skipped", flush=True)
            continue
        maps[r] = torch.tensor(np.load(os.path.join(d, "map.npy")).astype(np.float64), **f8)

    out = {"info": info, "lmax": {}}
    for lm in [int(x) or info["lmax"] for x in a.lmax.split(",")]:
        cor = Correlator(SHT(N.NSIDE_MAP, lm, dev), B["ring"], info["lmin"], lm, N.DELTA_L)
        ta = {s: cor.alm(t, sel[s], c=comp) for s in SPLITS}
        wb, snr = cor.band_weights(ta["train"], nsum)
        wbt = torch.tensor(wb / wb.sum(), **f8)
        res = {"edges": cor.edges.tolist(), "nmodes": cor.nmodes.tolist(), "target_snr": snr.tolist(),
               "band_weight": (wb / wb.sum()).tolist(), "off": [x for x in a.off.split(",") if x], "maps": {}}
        oa = {s: [] for s in SPLITS}
        for to, co in offs:
            for s in SPLITS:
                o = cor.alm(to, sel[s], c=co)
                _, x_ot, oo, tt_b = cor.r_bands(o, ta[s])
                beta = x_ot / tt_b
                oa[s].append((o, beta, torch.clamp(oo - beta * x_ot, min=1e-300)))
        for name, v in maps.items():
            res["maps"][name] = {}
            for s in SPLITS:
                am = cor.alm(v, comp * sel[s])
                r, x, aa, tt = cor.r_bands(am, ta[s])
                res["maps"][name][s] = {"r": r.cpu().numpy().tolist(), "score": float((wbt * r).sum()),
                                        "r_all": float(x.sum() / torch.sqrt(aa.sum() * tt.sum()))}
                if offs:
                    ro = torch.stack([cor.r_bands(am, o)[0] for o, _, _ in oa[s]])
                    leak = torch.stack([(cor.r_bands(am, o)[1] - beta * x) / torch.sqrt(aa * pw + 1e-300) for o, beta, pw in oa[s]])
                    res["maps"][name][s].update(leak=(wbt * leak).sum(-1).cpu().numpy().tolist(), pen=float((wbt * leak ** 2).sum()),
                                                r_off=(wbt * ro).sum(-1).cpu().numpy().tolist(), leak_bands=leak.cpu().numpy().tolist())
            print(f"lmax {lm} {name:22s} train {res['maps'][name]['train']['score']:+.4f}  val {res['maps'][name]['val']['score']:+.4f}"
                  + "".join(f"\n    {s:5s} penalty {res['maps'][name][s]['pen']:.5f}  leak " + " ".join(f"{q:+.3f}" for q in res['maps'][name][s]['leak'])
                            + "  r_off " + " ".join(f"{q:+.3f}" for q in res['maps'][name][s]['r_off']) for s in SPLITS if offs), flush=True)
        out["lmax"][str(lm)] = res
        del cor
    json.dump(out, open(os.path.join(root, "runs", f"bandeval_{zt}{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
