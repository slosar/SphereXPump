"""Magnification coefficients of the DESI DR1 tracers, taken from the literature.

Lensing convergence kappa in front of a sample changes its counts by c x kappa, with c = 5 s - 2 for a
flux-limited sample of count slope s = dlog10 N / dm.

QSO         s = 0.099, 0.185, 0.244 for 0.8 <= z < 2.1, 2.1 <= z < 2.5, 2.5 <= z <= 3.5: photometry of the targets
            moved by +-0.05 mag and the target selection repeated (arXiv:2512.17865, table 1; the same samples as
            arXiv:2506.22416).
BGS_BRIGHT  alpha = 0.94, 1.62, 2.19 for 0.1-0.2, 0.2-0.3, 0.3-0.4
LRG         alpha = 2.54, 2.49, 2.58 for 0.4-0.6, 0.6-0.8, 0.8-1.1
            (arXiv:2506.21677, table of the lens magnification bias; method of Wenzl et al. 2024 with the fibre
            magnitude cuts; alpha = dln f / dmu, so c = 2 (alpha - 1)). The systematic error quoted there for the
            light profile is 0.03, 0.12, 0.48 for the three LRG bins and 0.01 or less for BGS.

The coefficient is constant inside each published bin and continued flat outside the published range. It is
applied at the redshift of every source, inside the integral over the selection of a slice.
"""
import numpy as np

_TABLE = {
    "QSO": ([2.1, 2.5], [5 * 0.099 - 2, 5 * 0.185 - 2, 5 * 0.244 - 2]),
    "BGS_BRIGHT": ([0.2, 0.3], [2 * (0.94 - 1), 2 * (1.62 - 1), 2 * (2.19 - 1)]),
    "LRG": ([0.6, 0.8], [2 * (2.54 - 1), 2 * (2.49 - 1), 2 * (2.58 - 1)]),
}


def coefficient(tracer, z):
    """c = 5 s - 2 of sources of this tracer at redshift z (array or scalar)."""
    edges, values = _TABLE[tracer]
    return np.asarray(values)[np.searchsorted(edges, z, side="right")]
