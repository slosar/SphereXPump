# Gaussian counts for the median-subtracted production maps

The response and white cross-power share each Gaussian’s center and width and have separate signed amplitudes. The central fits use each map’s NaMaster covariance. Each of the 32 jackknife refits starts at the corresponding undeleted optimum and uses the same covariance and its deletion-specific band windows. The added response must reach 2σ to retain that component. The one-component model is the baseline.

The ten narrow maps use the full DESI overlap (29 tracer slices, 971 fitted band powers per map). The three broad maps use the validation plus held-out sky (33 tracer slices, 1,159 fitted band powers per map). Both use the narrow-map magnification calibration.

| Target redshift | Gaussians retained | Added response significance by trial, from component 2 onward | Selected χ² / nominal dof | Nominal upper-tail p |
|---:|---:|---|---:|---:|
| [0.1](data/gaussian_selection/z0100.json) | 1 | 0.78σ | 781.86 / 967 | 1 − 3.4e-06 |
| [0.2](data/gaussian_selection/z0200.json) | 1 | 0.86σ | 812.23 / 967 | 1 − 0.0001 |
| [0.3](data/gaussian_selection/z0300.json) | 1 | 0.05σ | 856.89 / 967 | 0.995 |
| [0.4](data/gaussian_selection/z0400.json) | 1 | 0.42σ | 881.48 / 967 | 0.977 |
| [0.5](data/gaussian_selection/z0500.json) | 1 | 0.25σ | 906.03 / 967 | 0.919 |
| [0.6](data/gaussian_selection/z0600.json) | 1 | 0.30σ | 901.24 / 967 | 0.935 |
| [0.7](data/gaussian_selection/z0700.json) | 1 | 0.56σ | 909.08 / 967 | 0.908 |
| [0.8](data/gaussian_selection/z0800.json) | 1 | 0.56σ | 921.20 / 967 | 0.852 |
| [0.9](data/gaussian_selection/z0900.json) | 2 | 2.50σ, 0.07σ | 923.09 / 963 | 0.818 |
| [1.0](data/gaussian_selection/z1000.json) | 2 | 4.02σ, <0.01σ | 926.46 / 963 | 0.796 |
| [1.5](data/gaussian_selection/z1500.json) | 1 | 1.42σ | 963.04 / 1155 | 1 − 1.2e-05 |
| [2.0](data/gaussian_selection/z2000.json) | 1 | 0.06σ | 929.71 / 1155 | 1 − 2.6e-07 |
| [2.5](data/gaussian_selection/z2500.json) | 1 | 0.09σ | 962.95 / 1155 | 1 − 1.2e-05 |

At z₀ = 2.5 the mandatory baseline has a response amplitude of 0.000011 ± 0.002431 (0.005σ). The baseline count alone does not establish a clustering response for that map. At z₀ = 0.9 the added component reaches the lower width bound at its fitted center. The two retained shapes can overlap in redshift.

The redshift links contain the full parameter estimates, all 32 deletion fits and the parameter covariance for each trial. The trial sequence ends at the first rejection. The p-values describe absolute goodness of fit under the estimated Gaussian covariance.

NERSC run directory: `$PSCRATCH/spx_median_gauss_oWWPMW`. The per-map NaMaster matrices are in `cov/` and the fit products in `fits/`.
