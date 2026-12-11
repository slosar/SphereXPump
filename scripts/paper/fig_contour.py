"""Paper figure: sigma_8 and Omega_m from the windows z0 = 0.2 to 1.0 together (penalised maps, whole sky).

    python scripts/paper/fig_contour.py

From reports/nn_sigma8/data/gauss/s8om/s8om_sky.npz and .json, made by
    python -m spherexpump.nn.s8om reports/nn_sigma8/data/spectra_prod_sky.npz reports/nn_sigma8/data/response_fit/noprior \
        reports/nn_sigma8/data/gauss/s8om --gaussian --nreal 300 --om 0.27 0.40 0.005 --s8 0.62 1.02 0.0125 --tag _sky
Contours of the profile chi2 at 2.30 and 6.18 above its minimum (68 and 95% for two parameters), every map
normalised with its own auto-spectrum; the covariance holds the measurement covariance between windows and the
uncertainty of the kernels. Thin dotted line: the measurement covariance alone. The second normalisation (kernel
against DESI) is in the same file and is printed, not drawn (decision of the user, 2026-12-03). Writes contour.pdf."""
import json
import os

import numpy as np

import common as C
from common import plt

RUN = C.RUNS[1][0]


def main():
    A = np.load(os.path.join(C.S8G, "s8om", "s8om_sky.npz"))
    J = json.load(open(os.path.join(C.S8G, "s8om", "s8om_sky.json")))
    om, s8 = A["om"], A["s8"]
    fig, ax = plt.subplots(figsize=(C.WIDTH * 0.62, 3.0), gridspec_kw=dict(left=0.14, right=0.985, top=0.975, bottom=0.14))
    for name, col, lab in (("auto", C.BLUE, "68 and 95%"), ("desi", C.ORANGE, None)):
        r = J["runs"][RUN][name]
        print(name, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in r.items()},
              "dof", J["runs"][RUN][f"ndata_{name}"] - J["runs"][RUN][f"npar_{name}"])
        if lab is None:
            continue
        c2 = A[f"chi2_{name}_{RUN}"]
        ax.contourf(om, s8, (c2 - c2.min()).T, levels=[0, 2.30, 6.18], colors=[col, col], alpha=0.0)
        ax.contourf(om, s8, (c2 - c2.min()).T, levels=[0, 2.30], colors=[col], alpha=0.45)
        ax.contourf(om, s8, (c2 - c2.min()).T, levels=[2.30, 6.18], colors=[col], alpha=0.2)
        ax.contour(om, s8, (c2 - c2.min()).T, levels=[2.30, 6.18], colors=[col], linewidths=0.8)
        d2 = A[f"chi2_{name}_data_{RUN}"]
        ax.contour(om, s8, (d2 - d2.min()).T, levels=[2.30], colors=[col], linewidths=0.6, linestyles=[(0, (1, 1.5))])
        ax.plot([], [], color=col, lw=4, alpha=0.5, label=lab)
        ax.plot([], [], color=col, lw=0.6, ls=(0, (1, 1.5)), label="68%, data covariance only")
    ax.plot([J["omegam_fid"]], [J["sigma8_fid"]], marker="*", ms=8, color=C.INK, mec="white", mew=0.5, lw=0, label="fiducial cosmology")
    ax.set(xlabel=r"$\Omega_m$", ylabel=r"$\sigma_8$", xlim=(0.29, 0.355), ylim=(0.69, 0.95))
    ax.legend(loc="upper right", fontsize=6.3, handlelength=1.5)
    C.save(fig, "contour.pdf")


if __name__ == "__main__":
    main()
