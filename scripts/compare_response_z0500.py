"""Reproduce the z0=0.5 kernel comparison from bands_prod on NERSC and archived fits."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/paper"))
import common as fig
from spherexpump.nn import spline_response as sr
from spherexpump.nn.response import Theory, jk_err


def slice_fits(path, ref, im):
    nodes = ref["nodes"]
    th = Theory(nonlinear=False)
    basis = sr.spline_basis(th.z, nodes)
    # The last column projects unit, constant response across a slice.
    with np.load(path / "bands_-1.npz") as f:
        assert list(f["maps"])[im] == "z0500_lam3ft_s0"
        tpl = sr.templates(f, th, np.column_stack((basis, np.ones_like(th.z))))
    ns = len(nodes)
    systems, measured = [], []
    for j in range(-1, len(ref["alpha_jk"])):
        alpha = ref["alpha"] if j == -1 else ref["alpha_jk"][j]
        with np.load(path / f"bands_{j}.npz") as f:
            blocks, data = [], []
            for tr in sr.TRACERS:
                for cl, (_, sel, den, mag) in zip(f[f"{tr}_cl"], [t for t in tpl if t[0] == tr], strict=True):
                    w = f[f"{tr}_bpw"][sel]
                    b = np.zeros((sel.sum(), 2*ns))
                    b[:, :ns] = alpha * (w @ mag[:, :ns])
                    idx = len(blocks)
                    b[:, idx] += w @ den[:, -1]
                    b[:, ns+idx] = w.sum(1)
                    blocks.append(b)
                    data.append(cl[im, sel])
            systems.append(np.vstack(blocks))
            measured.append(np.concatenate(data))
    err = jk_err(np.asarray(measured[1:]))
    result = []
    for mask in (np.ones(2*ns, bool), np.arange(2*ns) < ns):
        fits = [sr.solve(A / err[:,None], d / err, mask)[0] for A, d in zip(systems, measured)]
        result.append(np.asarray(fits))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bands", type=Path)
    args = parser.parse_args()
    base = ROOT / "reports/nn_sigma8/data"
    new = np.load(base / "spline/fit_prod.npz")
    old = np.load(base / "sigma8_sky.npz")
    run = "lam3ft_s0"
    im = list(new["maps"]).index("z0500_" + run)
    x, nodes = new["z"], new["nodes"]
    free, fixed = slice_fits(args.bands, new, im)
    ns = len(nodes)
    R = free[:, :ns]
    values = sr.spline_basis(x, nodes) @ R[0]
    dz = np.diff(x).mean()
    r = values / (values.sum()*dz)
    oldr = old["r_lam3ft_s0_0.5"]
    np.testing.assert_allclose(x, old["z"])
    np.testing.assert_allclose(np.sum([r, oldr, new["r"][im]], axis=1)*dz, 1)
    points = fig.response("all", "0.5", run)
    control = fig.response("all", "0.5", "lam0ft_s0")
    F = np.load(Path(fig.XKH) / "xkernel_fit_z0500.npz")
    q0 = np.where(F["sl_tr"] == list(F["tracers"]).index("QSO"))[0][0]
    rms = np.sqrt(F["all_all_mm"][list(F["maps"]).index(run), q0])
    unit = fig.height(control) * rms
    # Figure 3 divides map units by the map rms and then by the control's height.
    np.testing.assert_allclose(nodes, points["z"])
    oldpts = points["R"] * rms
    color = ["#344155", "#bc541c", "#047c78"]
    plt = fig.plt
    plot, (ax, ay) = plt.subplots(2, 1, figsize=(9.0,6.6), sharex=True, constrained_layout=True)
    plot.suptitle(r"DESI redshift response of the $z_0=0.5$ penalised map", fontsize=15)
    ax.plot(x, oldr, color=color[0], lw=2.2, label="Old smooth fit")
    ax.plot(x, new["r"][im], color=color[1], lw=1.5, label="Previous direct fit (spline fitted through slices)")
    ax.plot(x, r, color=color[2], lw=1.8, label="Fit slice amplitudes first, then interpolate")
    ax.set_ylabel(r"Unit-integral response $r(z)$", fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    ay.errorbar(nodes-.008, oldpts/unit, yerr=points["err"]*rms/unit, fmt="o", ms=3.6,
                color=color[0], lw=1.1, label="Original Fig. 3 points")
    ay.errorbar(nodes+.008, R[0]/unit, yerr=jk_err(R[1:])/unit, fmt="o", ms=3.6,
                color=color[2], lw=1.1, label=r"Slice-first fit, free $N_j$")
    ay.plot(nodes, fixed[0]/unit, color="#775ba3", marker="x", ms=4, lw=.9, ls="--",
            label=r"Same fit with $N_j=0$ (diagnostic)")
    ay.legend(loc="upper right", fontsize=9)
    ay.set(xlabel="DESI slice redshift", ylabel=r"Slice response $R_j$ (Fig. 3 units)", xlim=(-.015,3.015))
    for bx in (ax, ay):
        bx.axhline(0, color=".45", lw=.65)
        bx.axvline(.5, color=".55", ls=":", lw=.9)
        bx.tick_params(labelsize=9)
    out = ROOT / "reports/nn_sigma8"
    plot.savefig(out / "response_comparison_z0500.png", dpi=180)
    for k in [0,4,22]:
        corr = np.corrcoef(free[1:,k],free[1:,ns+k])[0,1]
        print(nodes[k], "Fig3, free, fixed in Fig3 units", np.array([oldpts[k],R[0,k],fixed[0,k]])/unit,
              "free JK error",jk_err(R[1:,k])/unit,"corr(R,N)",corr)
    for label, curve in zip(["old","deconvolved","slice-first"], [oldr,new["r"][im],r]):
        print(label,"r(.5)",np.interp(.5,x,curve),"rms at QSO nodes z>=1",np.sqrt(np.mean(np.interp(nodes[9:],x,curve)**2)))
    print("QSO tail rms in Fig3 units, old/free/fixed", [np.sqrt(np.mean(y[9:]**2))/unit for y in (oldpts,R[0],fixed[0])])


if __name__ == "__main__":
    main()
