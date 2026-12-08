"""Does the response model fitted on one footprint describe the band powers of another?

python scripts/response_footprints.py

Narrow maps: model fitted on the whole DESI overlap, data on the validation and held-out sky. Broad maps: model
fitted on the whole overlap (dominated by the training area), data on the validation and held-out sky. The model
is evaluated with the band windows of the data footprint; chi2 uses the model covariance of that footprint. Free
parameters: none, or one factor on the response and one on the white part.
Writes reports/nn_sigma8/data/response_fit/footprints.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spherexpump.nn import spline_response as sr
from spherexpump.nn.response import Theory

RF = ROOT / "reports/nn_sigma8/data/response_fit"


def main():
    th = Theory(nonlinear=False)
    out = {}
    cases = [(z, "noprior", "bands_prod_heldout", "cov_heldout") for z in (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000)]
    cases += [(z, "full", "bands_prodh", "cov") for z in (1500, 2000, 2500)]
    cache = {}
    for z, fits, bands, covs in cases:
        tag = f"z{z:04d}"
        fit = json.loads((RF / fits / f"{tag}.json").read_text())
        pars = np.array(fit["trials"][fit["retained"] - 1]["full"])
        if bands not in cache:
            with np.load(RF / bands / "bands_-1.npz") as f:
                tpl = sr.templates(f, th, literature=True)
                pz = [p * th.dz for tr in sr.TRACERS for _, p in sr.slice_windows(f, th, tr)]
                cache[bands] = (tpl, pz, {k: f[k] for k in f.files})
        tpl, pz, f = cache[bands]
        im = list(f["maps"]).index(fit["map"])
        obs = np.concatenate([cl[im, sel] for tr in sr.TRACERS for cl, sel in
                              zip(f[f"{tr}_cl"], [s for t, s, _, _ in tpl if t == tr], strict=True)])
        win = [f[f"{t[0]}_bpw"][t[1]] for t in tpl]
        shapes = np.exp(-0.5 * ((th.z[:, None] - pars[:, 0]) / pars[:, 1])**2)
        mR = np.concatenate([w @ ((t[2] + t[3]) @ (shapes @ pars[:, 2])) for w, t in zip(win, tpl)])
        mN = np.concatenate([w.sum(1) * (p @ (shapes @ pars[:, 3])) for w, p in zip(win, pz)])
        with np.load(RF / covs / f"modelcov_{tag}.npz") as c:
            np.testing.assert_allclose(c["observed"], obs, rtol=2e-6, atol=1e-15)
            L = np.linalg.cholesky(c["cov"])
        y = solve_triangular(L, obs, lower=True)
        X = solve_triangular(L, np.column_stack((mR, mN)), lower=True)
        r0 = y - X.sum(1)
        F = np.linalg.inv(X.T @ X)
        coef = F @ X.T @ y
        r1 = y - X @ coef
        out[tag] = dict(model_from=fits, data=bands, bands=len(obs), chi2_no_free_parameter=float(r0 @ r0),
                        response_factor=float(coef[0]), response_factor_error=float(np.sqrt(F[0, 0])),
                        white_factor=float(coef[1]), white_factor_error=float(np.sqrt(F[1, 1])), chi2_two_factors=float(r1 @ r1))
        o = out[tag]
        print(f"{tag}: chi2 with nothing free {o['chi2_no_free_parameter']:7.1f} / {o['bands']}; response factor {o['response_factor']:.3f} +- {o['response_factor_error']:.3f}; "
              f"white factor {o['white_factor']:.2f} +- {o['white_factor_error']:.2f}; chi2 with the two factors {o['chi2_two_factors']:7.1f}")
    (RF / "footprints.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
