"""Shared shot noise between the maps and the DESI grid windows, from the band-by-band files of
`python -m spherexpump.nn.xkernel --bands` (training area), locally (CAMB):

    python scripts/selfterm_table.py <directory with xkernel_bands_z*.npz> <directory with xkernel_fit_z*.npz> [run]

Model per map and window: c_b = beta x clustering_b + gamma x Q_b, Q_b the Poisson shot noise of the window. Two
templates for the clustering of the window: its own noise-subtracted auto-spectrum S_b (xkernel.py; noisy for the
quasars, which biases beta low), and a theory shape (Limber, non-linear matter power, the selection of the window)
with its amplitude fitted to S_b. Printed for the windows within 0.15 of the centre of each map: beta in units of
the estimate used so far (sum of c over sum of S at k < 0.15 h/Mpc), i.e. the factor by which the response on that
window changes, and the share of the shared shot noise in c at k < 0.15 h/Mpc, for kmax = 0.2, 0.3, 0.4 h/Mpc.
Errors: jackknife for the S template, least squares with the jackknife errors of c_b for the theory template."""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spherexpump.nn import kernel as K  # noqa: E402
from spherexpump.nn import sigma8 as S8  # noqa: E402


def main():
    db, df = sys.argv[1], sys.argv[2]
    run = sys.argv[3] if len(sys.argv) > 3 else "lam0ft_s0"
    th = S8.Theory()
    jk = lambda x: np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))
    print(f"run {run}. map z0 | window | S template: factor at kmax 0.2, 0.3, 0.4 | theory template: factor (share of shot noise in c at k < 0.15) | chi2 / dof at 0.4")
    for f in sorted(glob.glob(os.path.join(db, "xkernel_bands_z*.npz"))):
        B = np.load(f)
        F = np.load(os.path.join(df, os.path.basename(f).replace("bands", "fit")))
        tr = [str(x) for x in B["tracers"]]
        st, sz, edges, chi, nm, z0 = B["sl_tr"], np.round(B["sl_z"], 2), B["edges"], B["chi"], B["nmodes"], float(B["z0"])
        im = [str(x) for x in B["maps"]].index(run)
        S, Q, c, ce = B["train_S"], B["train_Q"], B["train_c"][im], B["train_c_err"][im]
        for j in np.flatnonzero(np.abs(sz - z0) <= 0.15):
            t = int(st[j])
            if tr[t].startswith("ELG"):
                continue
            n = np.zeros(len(th.z))
            e = F[f"fine_edges_{t}"]
            i0 = int(round(e[0] / th.dz))
            n[i0:i0 + len(e) - 1] = np.maximum(F[f"fine_n_{t}"], 0.0)
            p = n * K.gauss(th.z, sz[j], float(F["sigw"]))
            p /= p.sum() * th.dz
            T = np.array([(p * p * th.wbar(np.arange(edges[b], edges[b + 1]).astype(float))).sum() * th.dz for b in range(len(edges) - 1)])
            lin = edges[1:] <= 0.15 * chi[j] + 1
            lin[0] = True
            old = c[lin, j].sum() / S[lin, j].sum()
            a_, b_, chi2, dof = [], [], np.nan, 0
            for ik, km in enumerate(B["kmaxs"]):
                if km < 0.19:
                    continue
                sel = edges[1:] <= km * chi[j] + 1
                if sel.sum() < 3:
                    a_.append("--"), b_.append("--")
                    continue
                a_.append(f"{B['train_beta'][ik, im, j] / old:.2f}±{jk(B['train_beta_jk'][ik][:, im, j].astype(float)) / abs(old):.2f}")
                ws = np.sqrt(nm[sel]) / (S[sel, j] + Q[sel, j])
                amp = np.sum(ws ** 2 * T[sel] * S[sel, j]) / np.sum(ws ** 2 * T[sel] ** 2)
                w = 1 / ce[sel, j]
                A = np.stack([amp * T[sel] * w, Q[sel, j] * w], 1)
                cov = np.linalg.inv(A.T @ A)
                q = cov @ A.T @ (c[sel, j] * w)
                chi2, dof = ((A @ q - c[sel, j] * w) ** 2).sum(), sel.sum() - 2
                b_.append(f"{q[0] / old:.2f}±{np.sqrt(cov[0, 0]) / abs(old):.2f} ({100 * q[1] * Q[lin, j].sum() / c[lin, j].sum():+.0f}%)")
            print(f"  {z0:.1f} | {tr[t][:3]} {sz[j]:.1f} | {'  '.join(a_)} | {'  '.join(b_)} | {chi2:.0f} / {dof}")


if __name__ == "__main__":
    main()
