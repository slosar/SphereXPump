# Matched-slice response fraction prior

All thirteen median-subtracted, penalised production maps use the same maximum comoving wavenumber, 0.15 h/Mpc. The fit keeps complete bands from ℓ = 30 through the last band whose upper included multipole is at or below kmax × χ at the DESI slice center (with consistent distance units). Each map uses its established footprint, full NaMaster covariance and 32 sky deletions.

The prior acts on the last fitted band of the DESI slice centered at the map target. R is the fitted response contribution, including the fixed magnification model for QSOs, and N is the signed white cross-power. Both are projected through the slice and NaMaster band windows. Each full-footprint fit and deletion refit requires a positive total and R/(R+N) ≥ 0.5. Component selection still requires a 2σ jackknife detection of the added response amplitude.

| Target | Matched ℓ band | Gaussians before → after | Response fraction before → after | Selected χ² before → after | Next response significance | JK refits on floor¹ |
|---:|---:|---:|---:|---:|---:|---:|
| [0.1](data/gaussian_selection_frac50/z0100.json) | 38–41 | 1 → 1 | 92.98% → 92.98% | 781.86 → 781.86 | 0.775σ | 0/32 |
| [0.2](data/gaussian_selection_frac50/z0200.json) | 74–77 | 1 → 1 | 70.89% → 70.89% | 812.23 → 812.23 | 0.854σ | 0/32 |
| [0.3](data/gaussian_selection_frac50/z0300.json) | 110–119 | 1 → 1 | 64.70% → 64.70% | 856.89 → 856.89 | 0.053σ | 0/32 |
| [0.4](data/gaussian_selection_frac50/z0400.json) | 150–159 | 1 → 1 | 57.76% → 57.76% | 881.48 → 881.48 | 0.431σ | 0/32 |
| [0.5](data/gaussian_selection_frac50/z0500.json) | 180–189 | 1 → 1 | 55.98% → 55.98% | 906.03 → 906.03 | 0.201σ | 0/32 |
| [0.6](data/gaussian_selection_frac50/z0600.json) | 200–219 | 1 → 1 | 55.04% → 55.04% | 901.24 → 901.24 | 0.312σ | 0/32 |
| [0.7](data/gaussian_selection_frac50/z0700.json) | 240–259 | 1 → 1 | 48.42% → 50.00% | 909.08 → 909.21 | 0.624σ | 32/32 |
| [0.8](data/gaussian_selection_frac50/z0800.json) | 260–279 | 1 → 1 | 55.84% → 55.84% | 921.20 → 921.20 | 0.555σ | 0/32 |
| [0.9](data/gaussian_selection_frac50/z0900.json) | 280–299 | 2 → 2 | 65.36% → 65.36% | 923.09 → 923.09 | 0.073σ | 0/32 |
| [1.0](data/gaussian_selection_frac50/z1000.json) | 320–339 | 2 → 2 | 64.38% → 64.38% | 926.46 → 926.46 | 0.000σ | 0/32 |
| [1.5](data/gaussian_selection_frac50/z1500.json) | 420–439 | 1 → 1 | 19.83% → 50.00% | 963.04 → 995.30 | 0.276σ | 32/32 |
| [2.0](data/gaussian_selection_frac50/z2000.json) | 500–519 | 1 → 2 | 9.08% → 50.00% | 929.71 → 940.08 | 0.103σ | 32/32 |
| [2.5](data/gaussian_selection_frac50/z2500.json) | 580–599 | 1 → 3 | 0.02% → 50.00% | 962.95 → 957.40 | 1.826σ | 32/32 |

¹ Counts refer to the selected model. A full-footprint solution can be above the floor while individual deletions reach it, changing the jackknife errors.

Each fit file records the response and white band powers for the full footprint followed by the 32 deletions, along with Gaussian parameters, parameter covariance, and each component-selection trial.
