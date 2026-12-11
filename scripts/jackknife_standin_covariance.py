"""Diagonal stand-in covariance for the first response fit of a set of band powers.

python scripts/jackknife_standin_covariance.py BANDS_DIR OUT_DIR

One file per map with the layout of spherexpump/nn/slice_covariance.py: the fitted bands (l >= 30,
k < spline_response.GAUSS_KMAX) and a diagonal covariance from the delete-one scatter of the band powers. It only
weights the first fit, whose model then gives the spectra of the real covariance.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spherexpump.nn import spline_response as sr
from spherexpump.nn.response import Theory, jk_err


def main(bands, out):
    th = Theory(nonlinear=True)
    with np.load(bands / "bands_-1.npz") as full:
        sels = [sel for _, sel, _, _ in sr.templates(full, th, np.ones((len(th.z), 1)), kmax=sr.GAUSS_KMAX)]
        nodes = np.concatenate([full[f"{tr}_z"] for tr in sr.TRACERS])
        cl = np.concatenate([full[f"{tr}_cl"] for tr in sr.TRACERS])                    # [slice, map, band]
        maps, n, heldout, edges = list(full["maps"]), int(full["regions"]), bool(full["heldout"]), full["edges"]
    jk = np.array([np.concatenate([np.load(bands / f"bands_{j}.npz")[f"{tr}_cl"] for tr in sr.TRACERS]) for j in range(n)])
    fit_slice = np.repeat(np.arange(len(nodes)), [s.sum() for s in sels])
    fit_band = np.concatenate([np.flatnonzero(s) for s in sels])
    out.mkdir(parents=True, exist_ok=True)
    for im, label in enumerate(maps):
        err = jk_err(jk[:, fit_slice, im, fit_band])
        np.savez_compressed(out / f"standin_{str(label)[:5]}.npz", map=label, heldout=heldout, z=nodes, edges=edges, fit_slice=fit_slice,
                            fit_band=fit_band, cov=np.diag(err**2), error=err, observed=cl[fit_slice, im, fit_band],
                            method="diagonal, delete-one jackknife of the band powers")
    print(bands.name, len(maps), "maps,", len(fit_band), "band powers")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
