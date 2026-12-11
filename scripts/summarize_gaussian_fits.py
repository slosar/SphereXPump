"""Table of the Gaussian response fits in one or more directories (same maps, different settings).

python scripts/summarize_gaussian_fits.py DIR [DIR ...]
"""
import json
import sys
from pathlib import Path

import numpy as np


def moments(pars, z=np.arange(0.0005, 3.6, 0.001)):
    r = np.exp(-0.5 * ((z[:, None] - pars[:, 0]) / pars[:, 1])**2) @ pars[:, 2]
    r = r / r.sum()
    mean = (z * r).sum()
    return mean, np.sqrt(((z - mean)**2 * r).sum()), r.min() / r.max()


def row(path):
    fit = json.loads(path.read_text())
    t = fit["trials"][fit["retained"] - 1]
    full, jk = np.array(t["full"]), np.array(t["deletions"])
    n = len(jk)
    mj = np.array([moments(p)[:2] for p in jk])
    em = np.sqrt((n - 1) / n * ((mj - mj.mean(0))**2).sum(0))
    mean, rms, low = moments(full)
    frac = np.array(t["matched_powers"])
    frac = frac[:, 0] / frac.sum(1)
    floor = fit["response_fraction_floor"]
    on_floor = int((frac[1:] < 0.5 + 1e-4).sum()) if floor else 0
    from scipy.stats import chi2
    return (f"{fit['map'][:5]} k={fit['retained']} chi2 {t['chi2']:7.1f}/{t['nominal_dof']} of {fit['bands']} p {chi2.sf(t['chi2'], t['nominal_dof']):.2f}  mean z {mean:.4f}+-{em[0]:.4f} rms {rms:.4f}+-{em[1]:.4f}"
            f"  main: c {full[0,0]:.4f}+-{t['jk_error'][0][0]:.4f} w {full[0,1]:.4f}+-{t['jk_error'][0][1]:.4f} a {full[0,2]:+.4f}+-{t['jk_error'][0][2]:.4f}"
            f" white {full[0,3]*1e7:+.3f}+-{t['jk_error'][0][3]*1e7:.3f}e-7  fraction {100*frac[0]:5.1f}%  most negative/peak {low:+.2f}"
            + (f"  deletions on floor {on_floor}/{n}" if floor else ""))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print("==", d)
        for path in sorted(Path(d).glob("z*.json")):
            print("  ", row(path))
