"""Significance of the detection of CMB lensing by the maps: per window, and for the windows together with the
correlations between them.

    python scripts/lensing_significance.py

Per window the amplitude A of the lensing cross-spectrum (ACT, and Planck outside the ACT mask; shape r(z) of the
Gaussian response fit; bands with k < 0.15 h/Mpc) and its error are those of sigma8.Spectra.fit (`p1_km`). With
s_i = A_i / sigma_i and rho the correlation matrix of the A_i, the significance of the windows together is

    S^2 = s^T rho^-1 s = A^T Cov^-1 A ,

which is the sum in quadrature of the s_i when the windows are independent. Covariance of the A_i:

  analytic     Cov_ij = sum over the two lensing areas of w_i^T cov(C^{kappa i}, C^{kappa j}) w_j, with w_i the
               weights of the fit of window i and the blocks `covj_kk_*` of spectra.py (NaMaster, Gaussian). Only
               within a set of maps (z0 <= 1, z0 > 1): the spectra between the two sets were not measured.
  simulations  the same weights on the 200 lensing simulations against the real maps (`cl_km_sims_*`, the same
               simulations for both sets), so all thirteen windows. This has the lensing reconstruction noise and
               the lensing power, not the (small) term from the signal itself. The inverse carries the factor of
               Hartlap et al. (2007).

Also given: the same for one generalised least-squares fit of all windows of a set at once (the amplitudes then use
the neighbouring windows, so the single values differ a little), and chi^2 of the band powers against zero, which
needs no shape.

All scales (`scales` in the JSON, for a list of l_max up to the last band, l <= 1535). Two measures:

  amplitude    the same as above with every band up to l_max: one amplitude per window of the shape that the kernel
               gives with the non-linear (halofit) matter power. A matched filter: valid as a detection whatever the
               true shape, and the less sensitive the worse the shape.
  null         sqrt(chi^2 - n) of the n band powers against zero, no shape. The covariance is that of the analytic
               blocks within a set (all windows and bands). Between the sets it is diagonal in the band, with the
               correlation coefficient of the two windows in the simulations (mean of the two lensing areas,
               smoothed over five bands).

The same chi^2 for the 200 simulations (which have no signal) checks the covariance: its mean should be n, or a
little less, since the analytic covariance has the term from the signal as well.

Writes reports/nn_sigma8/data/lensing_significance.json.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper"))
import common as C

from spherexpump.nn import sigma8 as S8
from effective_density import RUN, SETS, response_numbers

CS = S8.DATASETS["act+planck_noact"]


def sigma_of(chi2, dof):
    """Two-sided Gaussian equivalent of a chi^2 with dof degrees of freedom."""
    return float(stats.norm.isf(stats.chi2.sf(chi2, dof) / 2)) if stats.chi2.sf(chi2, dof) > 0 else float(np.sqrt(chi2 - dof * np.log(chi2 / dof) - dof))


_SP = {}


def one_set(spectra, z0s, th, kmax=0.15, lmax=np.inf):
    """Bands with l <= min(kmax chi(z0), lmax) of every window (at least the first band)."""
    if spectra not in _SP:
        _SP[spectra] = S8.Spectra(os.path.join(C.S8D, spectra), th, 0.15, 1), {}
    SP, rs = _SP[spectra]
    SP.lfit = {z: min(kmax * th.chi_of(z), lmax) for z in SP.z0}
    S, ir = SP.S, SP.runs.index(RUN)
    idx = [SP.z0.index(z) for z in z0s]
    sel = [SP.sel(z) for z in z0s]
    nb = [int(s.sum()) for s in sel]
    x, d, w, A, E, chi1 = {}, {}, {}, [], [], []
    for k, (z0, iz) in enumerate(zip(z0s, idx)):
        if z0 not in rs:
            rs[z0] = response_numbers(z0, th)[2]
        r = rs[z0]
        num = den = c2 = 0.0
        for c in CS:
            x[k, c] = (SP.op_km[c] @ r)[sel[k]]
            d[k, c] = S[f"cl_km_{c}"][ir, iz][sel[k]]
            ck = S[f"cov_km_{c}"][ir, iz][np.ix_(sel[k], sel[k])]
            w[k, c] = np.linalg.solve(ck, x[k, c])
            num, den, c2 = num + w[k, c] @ d[k, c], den + w[k, c] @ x[k, c], c2 + float(d[k, c] @ np.linalg.solve(ck, d[k, c]))
        A.append(num / den), E.append(1 / np.sqrt(den)), chi1.append(c2)
        for c in CS:
            w[k, c] = w[k, c] / den
    A, E, n = np.array(A), np.array(E), len(z0s)
    blk = lambda c, i, j: S[f"covj_kk_{c}"][ir, idx[i], idx[j]][np.ix_(sel[i], sel[j])].astype(float)
    cov = np.array([[sum(w[i, c] @ blk(c, i, j) @ w[j, c] for c in CS) for j in range(n)] for i in range(n)])
    # the 200 simulations against the real maps, with the same weights; ACT and Planck outside it are independent
    sims = sum(np.stack([S[f"cl_km_sims_{c}"][:, ir, idx[k]][:, sel[k]].astype(float) @ w[k, c] for k in range(n)], 1) for c in CS)
    # one fit of all windows together, and chi^2 against zero
    off = np.concatenate([[0], np.cumsum(nb)])
    H, g, chi0 = np.zeros((n, n)), np.zeros(n), 0.0
    for c in CS:
        Cf = np.block([[blk(c, i, j) for j in range(n)] for i in range(n)])
        Cf = 0.5 * (Cf + Cf.T)
        X = np.zeros((off[-1], n))
        for k in range(n):
            X[off[k]:off[k + 1], k] = x[k, c]
        y = np.concatenate([d[k, c] for k in range(n)])
        ic = np.linalg.inv(Cf)
        H, g, chi0 = H + X.T @ ic @ X, g + X.T @ ic @ y, chi0 + float(y @ ic @ y)
    cj = np.linalg.inv(H)
    # for chi^2 against zero of several sets: data and covariance of all windows of the set, per lensing area, with
    # the window and the band of every element, and the simulations of every band
    win, bnd = np.concatenate([np.full(m, k) for k, m in enumerate(nb)]), np.concatenate([np.flatnonzero(s) for s in sel])
    full = {}
    for c in CS:
        Cf = np.block([[blk(c, i, j) for j in range(n)] for i in range(n)])
        sm = np.stack([S[f"cl_km_sims_{c}"][:, ir, iz].astype(float) for iz in idx], 1)                       # [nsim, n, nbands]
        full[c] = dict(C=0.5 * (Cf + Cf.T), y=np.concatenate([d[k, c] for k in range(n)]), sims=sm[:, win, bnd], sims_all=sm)
    return dict(z0=list(z0s), A=A, E=E, cov=cov, sims=sims, A_joint=cj @ g, cov_joint=cj, chi2_null=chi0, bands=2 * int(off[-1]), nb=nb,
                chi2_window=np.array(chi1), full=full, win=win, bnd=bnd, edges=S["edges"])


def smooth(a, n=5):
    """Running mean over n bands along the first axis (shorter at the ends)."""
    return np.array([a[max(0, b - n // 2):b + n // 2 + 1].mean(0) for b in range(len(a))])


def null_all(sets):
    """chi^2 against zero of the band powers of all windows of all sets: (chi2, n, chi2 of the simulations [nsim],
    smallest eigenvalue of the correlation matrix)."""
    off = np.concatenate([[0], np.cumsum([len(q["win"]) for q in sets])])
    woff = np.concatenate([[0], np.cumsum([len(q["z0"]) for q in sets])])
    nbt = sets[0]["full"][CS[0]]["sims_all"].shape[2]
    # correlation between the windows from the simulations per band, mean of the lensing areas, smoothed over bands
    rs = smooth(np.mean([[np.corrcoef(np.concatenate([q["full"][c]["sims_all"][:, :, b] for q in sets], 1).T) for b in range(nbt)] for c in CS], 0))
    chi2, sim, emin = 0.0, 0.0, 1.0
    for c in CS:
        cov = np.zeros((off[-1], off[-1]))
        for a, q in enumerate(sets):
            cov[off[a]:off[a + 1], off[a]:off[a + 1]] = q["full"][c]["C"]
        e = np.sqrt(np.diag(cov))
        for a, q in enumerate(sets):
            for a2, q2 in enumerate(sets):
                if a != a2:
                    same = q["bnd"][:, None] == q2["bnd"][None]
                    rho = rs[q["bnd"][:, None], woff[a] + q["win"][:, None], woff[a2] + q2["win"][None]]
                    cov[off[a]:off[a + 1], off[a2]:off[a2 + 1]] = same * rho * np.outer(e[off[a]:off[a + 1]], e[off[a2]:off[a2 + 1]])
        emin = min(emin, float(np.linalg.eigvalsh(cov / np.outer(e, e)).min()))
        ic = np.linalg.inv(cov)
        y, sm = np.concatenate([q["full"][c]["y"] for q in sets]), np.concatenate([q["full"][c]["sims"] for q in sets], 1)
        chi2, sim = chi2 + float(y @ ic @ y), sim + np.einsum("si,ij,sj->s", sm, ic, sm)
    return chi2, 2 * int(off[-1]), sim, emin


def snr(A, cov, hartlap=1.0):
    return float(np.sqrt(hartlap * A @ np.linalg.solve(cov, A)))


def combined(sets):
    """Significance of the fitted amplitudes of all windows of all sets: analytic correlations within a set,
    those of the simulations between the sets. Also with the sets taken as independent, and per set."""
    A, E = (np.concatenate([q[k] for q in sets]) for k in ("A", "E"))
    s = A / E
    rho, a, per = np.corrcoef(np.concatenate([q["sims"] for q in sets], 1).T), 0, []
    for q in sets:
        m = len(q["A"])
        rho[a:a + m, a:a + m] = q["cov"] / np.sqrt(np.outer(np.diag(q["cov"]), np.diag(q["cov"])))
        per.append(float(np.sqrt(s[a:a + m] @ np.linalg.solve(rho[a:a + m, a:a + m], s[a:a + m]))))
        a += m
    return dict(significance=s.tolist(), total=float(np.sqrt(s @ np.linalg.solve(rho, s))), per_set=per, quadrature_sum=float(np.sqrt(s @ s)),
                smallest_eigenvalue=float(np.linalg.eigvalsh(rho).min()))


def scales(th, kmax, lmax):
    sets = [one_set(s, z, th, kmax, lmax) for _, s, z in SETS]
    o = combined(sets)
    chi2, n, sim, emin = null_all(sets)
    o.update(kmax=None if np.isinf(kmax) else kmax, lmax=None if np.isinf(lmax) else float(lmax),
             window_null=[float(np.sqrt(max(c - 2 * b, 0.0))) for q in sets for c, b in zip(q["chi2_window"], q["nb"])],
             window_chi2=[float(c) for q in sets for c in q["chi2_window"]], window_bands=[2 * b for q in sets for b in q["nb"]],
             null_chi2=chi2, null_bands=n, null=float(np.sqrt(chi2 - n)), null_smallest_eigenvalue=emin,
             null_per_set=[float(np.sqrt(q["chi2_null"] - q["bands"])) for q in sets],
             null_chi2_simulations_mean=float(sim.mean()), null_chi2_simulations_rms=float(sim.std(ddof=1)), null_chi2_simulations_max=float(sim.max()))
    return o


def main():
    th = S8.Theory()
    sets = [one_set(s, z, th) for _, s, z in SETS]
    out = dict(run=RUN, lensing="ACT DR6 and Planck PR4 outside the ACT mask", sets=[])
    for (name, _, _), q in zip(SETS, sets):
        s, n, ns = q["A"] / q["E"], len(q["A"]), len(q["sims"])
        cs = np.cov(q["sims"].T).reshape(n, n)
        rho = q["cov"] / np.sqrt(np.outer(np.diag(q["cov"]), np.diag(q["cov"])))
        o = dict(name=name, z0=q["z0"], bands=q["nb"], amplitude=q["A"].tolist(), error=q["E"].tolist(), significance=s.tolist(),
                 error_analytic_blocks=np.sqrt(np.diag(q["cov"])).tolist(), error_simulations=np.sqrt(np.diag(cs)).tolist(),
                 correlation_analytic=rho.tolist(), correlation_simulations=np.corrcoef(q["sims"].T).reshape(n, n).tolist(),
                 quadrature_sum=float(np.sqrt(s @ s)),
                 total=float(np.sqrt(s @ np.linalg.solve(rho, s))),
                 total_analytic_errors=snr(q["A"], q["cov"]),
                 total_simulations=snr(q["A"], cs, (ns - n - 2) / (ns - 1)),
                 total_joint_fit=snr(q["A_joint"], q["cov_joint"]),
                 significance_joint_fit=(q["A_joint"] / np.sqrt(np.diag(q["cov_joint"]))).tolist(),
                 chi2_null=q["chi2_null"], chi2_null_bands=q["bands"], chi2_null_sigma=sigma_of(q["chi2_null"], q["bands"]))
        out["sets"].append(o)
    # all thirteen windows: analytic within the sets, simulations between them
    A, E = (np.concatenate([q[k] for q in sets]) for k in ("A", "E"))
    sims = np.concatenate([q["sims"] for q in sets], 1)
    ns, n = sims.shape
    s = A / E
    rs = np.corrcoef(sims.T)
    rho, a = rs.copy(), 0
    for q in sets:
        m = len(q["A"])
        rho[a:a + m, a:a + m] = q["cov"] / np.sqrt(np.outer(np.diag(q["cov"]), np.diag(q["cov"])))
        a += m
    out["all"] = dict(z0=sum((q["z0"] for q in sets), []), significance=s.tolist(), quadrature_sum=float(np.sqrt(s @ s)),
                      correlation=rho.tolist(), correlation_simulations=rs.tolist(), smallest_eigenvalue=float(np.linalg.eigvalsh(rho).min()),
                      total=float(np.sqrt(s @ np.linalg.solve(rho, s))),
                      total_simulations=snr(A, np.cov(sims.T), (ns - n - 2) / (ns - 1)),
                      total_sets_independent=float(np.hypot(*(o["total"] for o in out["sets"]))),
                      chi2_null=sum(o["chi2_null"] for o in out["sets"]), chi2_null_bands=sum(o["chi2_null_bands"] for o in out["sets"]))
    edges = sets[0]["edges"]
    out["scales"] = dict(linear=scales(th, 0.15, np.inf), all=scales(th, np.inf, np.inf),
                         lmax=[scales(th, np.inf, e - 1) for e in edges[1:] if e - 1 >= 100],
                         kmax=[scales(th, k, np.inf) for k in (0.1, 0.15, 0.25, 0.4, 0.6, 1.0)])
    json.dump(out, open(os.path.join(C.S8D, "lensing_significance.json"), "w"), indent=1)
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    for o in out["sets"]:
        print(f"\n{o['name']}: bands per area {o['bands']}")
        print(" z0           ", np.array(o["z0"]))
        print(" significance ", np.array(o["significance"]))
        print(" joint fit    ", np.array(o["significance_joint_fit"]))
        print(" error ratio analytic blocks / fit", np.array(o["error_analytic_blocks"]) / np.array(o["error"]))
        print(" error ratio simulations / fit    ", np.array(o["error_simulations"]) / np.array(o["error"]))
        print(" correlation (analytic)\n", np.array(o["correlation_analytic"]))
        print(" correlation (simulations)\n", np.array(o["correlation_simulations"]))
        print(f" quadrature sum {o['quadrature_sum']:.1f}   with correlations {o['total']:.1f}   (analytic errors {o['total_analytic_errors']:.1f}, "
              f"simulations {o['total_simulations']:.1f}, joint fit {o['total_joint_fit']:.1f})")
        print(f" chi2 against zero {o['chi2_null']:.0f} for {o['chi2_null_bands']} band powers ({o['chi2_null_sigma']:.1f} sigma)")
    o = out["all"]
    print("\nall windows: correlation between the sets (simulations)\n", np.array(o["correlation_simulations"])[:10, 10:])
    print(f" quadrature sum {o['quadrature_sum']:.1f}   with correlations {o['total']:.1f}   simulations alone {o['total_simulations']:.1f}   "
          f"sets as independent {o['total_sets_independent']:.1f}   smallest eigenvalue {o['smallest_eigenvalue']:.3f}")
    row = lambda o: (f"amplitude {o['total']:6.1f} (sets {o['per_set'][0]:5.1f} {o['per_set'][1]:5.1f})   null {o['null']:6.1f} (sets {o['null_per_set'][0]:5.1f} "
                     f"{o['null_per_set'][1]:5.1f})   chi2 {o['null_chi2']:7.0f} / {o['null_bands']:3d}   simulations {o['null_chi2_simulations_mean']:6.1f} +- "
                     f"{o['null_chi2_simulations_rms']:4.1f}, max {o['null_chi2_simulations_max']:6.1f}   smallest eigenvalue {o['null_smallest_eigenvalue']:.3f}")
    sc = out["scales"]
    print("\nall thirteen windows, by scale")
    print(f" k < 0.15 h/Mpc  {row(sc['linear'])}")
    print(f" all bands       {row(sc['all'])}")
    for o in sc["lmax"]:
        print(f" l <= {o['lmax']:5.0f}      {row(o)}")
    for o in sc["kmax"]:
        print(f" k < {o['kmax']:4.2f} h/Mpc  {row(o)}")
    for k in ("linear", "all"):
        print(f" {k}: per window, amplitude ", np.array(sc[k]["significance"]), "\n          null     ", np.array(sc[k]["window_null"]))


if __name__ == "__main__":
    main()
