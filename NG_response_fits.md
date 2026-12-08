# Gaussian fits to the DESI redshift response

**State, 2026-12-08.** The fits were redone with a covariance made from fitted model spectra, literature magnification for all three tracers, and with and without the 50% response-fraction prior. All downstream fits (sigma_8 per window, Omega_m and sigma_8 jointly, the paper figures) were rerun with the new kernels and the paper text was brought in line. The user confirmed the choices on 2026-12-08 ("Yes to all"): the paper is pushed to Overleaf (66ae77e, then 6ef1afd) and this work is on the branch `response-fit-model-covariance`, pushed to GitHub and not merged into main.

## What was wrong on 2026-12-06 and why

- **The fit ran below the points.** `slice_covariance.py` put the measured spectra into the Gaussian covariance, so the covariance of a band held about 2 d dᵀ / modes (d = measured band powers of all slices). A fit with such a covariance is biased low by roughly 1/(1 + 2 N_slices / modes), most in the bands of four multipoles, which moved power from the response to the white part. A Monte Carlo with the real band structure reproduces the old fit of z0 = 0.5 (response 0.225 against 0.224, white 1.63e-7 against 1.59e-7, χ² 898 against 906) and is unbiased with the true spectra (χ² 970). [Simulation](scripts/covariance_bias_simulation.py)
- **Jackknife against NaMaster.** No single bad eigenvector. The delete-one jackknife overestimates band-power variances by 1.6 (bands of 4 multipoles), 1.4 (10) and 1.25 (20) for Gaussian fields on the DESI overlap with the same regions; the data show the same ratios. [Simulation](scripts/jackknife_simulation.py)
- **The 50% prior** was mostly compensating for the bias. It is now inactive for every window up to z0 = 1.0.

## Current estimator

- Band powers as before (`spherexpump/nn/slice_bands.py`): BGS, LRG and QSO slices, complete bands from ℓ = 30 to kmax χ with kmax = 0.15 h/Mpc; 971 band powers for a narrow map, 1,159 for a broad one.
- Model: response and white cross-power as sums of the same Gaussians (shared centre and width, two signed amplitudes), clustering plus magnification. Magnification uses literature coefficients for all tracers, applied at the redshift of each source. [Coefficients](spherexpump/nn/magnification.py)
- Covariance: NaMaster Gaussian covariance with model spectra. Map × slice is the model of a first fit; slice × slice is theory with a fitted amplitude and white level per slice; map × map is a non-negative fit of clustering, a constant and power laws. Made twice (first fit = within-slice covariance, then first fit = fits made with the first covariance); the second pass changes errors by under 1% in the median. [Code](spherexpump/nn/slice_covariance.py)
- Selection: add a Gaussian while its response amplitude is at least **1.8** jackknife errors from zero (`--threshold`, default now 1.8). Changed from 2.0 and confirmed by the user on 2026-12-08: the jackknife overestimates errors by 10 to 25%, and at z0 = 0.9 the second component sat at 1.97 with Δχ² = 44. With 2.0 that map keeps one Gaussian (mean z 0.895, χ² 1077 for 967); with 1.8 it gets three (mean z 0.930, χ² 1017 for 959). The fit with 2.0 is kept in `response_fit/threshold2/`. [Selection code](scripts/select_gaussian_response.py)

## Results (penalised maps, no prior)

| z0 | Gaussians | χ² / dof | mean z | rms width | response fraction, last matched band |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 1 | 896 / 967 | 0.110 ± 0.006 | 0.059 ± 0.007 | 106% |
| 0.2 | 1 | 919 / 967 | 0.189 ± 0.007 | 0.075 ± 0.006 | 103% |
| 0.3 | 1 | 955 / 967 | 0.295 ± 0.005 | 0.087 ± 0.004 | 98% |
| 0.4 | 1 | 961 / 967 | 0.407 ± 0.003 | 0.088 ± 0.003 | 90% |
| 0.5 | 1 | 982 / 967 | 0.495 ± 0.002 | 0.086 ± 0.002 | 86% |
| 0.6 | 1 | 964 / 967 | 0.586 ± 0.002 | 0.098 ± 0.002 | 84% |
| 0.7 | 1 | 947 / 967 | 0.682 ± 0.002 | 0.102 ± 0.002 | 74% |
| 0.8 | 1 | 985 / 967 | 0.784 ± 0.004 | 0.107 ± 0.003 | 83% |
| 0.9 | 3 | 1017 / 959 | 0.930 ± 0.011 | 0.138 ± 0.009 | 120% |
| 1.0 | 2 | 1033 / 963 | 1.029 ± 0.008 | 0.148 ± 0.007 | 98% |
| 1.5 | 1 | 1193 / 1155 | 1.484 ± 0.015 | 0.400 ± 0.013 | 51% |
| 2.0 | 1 | 1121 / 1155 | 1.737 ± 0.018 | 0.428 ± 0.013 | 28% |
| 2.5 | 1 | 1161 / 1155 | 2.413 ± 0.025 | 0.351 ± 0.024 | 12% |

Data over model at the matched slice is 0.98 to 1.04 for z0 = 0.2 to 2.0 (0.89 at 0.1, 1.29 at 2.5, a single high point). The z0 = 0.1 centre sits at the lower limit of the fit (0.1).

- **With the 50% prior:** identical for z0 ≤ 1.0. At 2.0 the mean z moves from 1.737 to 1.754 (χ² +11); at 2.5 a second Gaussian is retained and the mean z moves from 2.413 to 2.442 ± 0.058. Baseline is no prior.
- **Unpenalised maps** (`response_fit/lam0`): wider from z0 = 0.4 up; rms 0.174, 0.216, 0.335 at z0 = 0.7, 0.9, 1.0 against 0.102, 0.138, 0.148 with the penalty.
- **Footprints** (`response_fit/footprints.json`, `scripts/response_footprints.py`): the full-overlap model of the narrow maps, nothing refitted, gives χ² 864 to 962 for 971 band powers on validation + held-out; response factor 0.83 to 1.10 for z0 = 0.3 to 1.0. For the broad maps a full-overlap fit applied to validation + held-out needs a response factor of 1.09 ± 0.08, 1.01 ± 0.10 and 0.53 ± 0.20 (memorisation at z0 = 2.5).
- **Magnification** (`scripts/magnification_check.py`): without it χ² rises by 10 to 86 per map for z0 ≤ 0.9. A free factor on the literature coefficients gives 1.45 ± 0.06 for quasars and 0.70 ± 0.17 for LRGs (errors ignore the correlation between maps); BGS is unconstrained.

## Downstream (whole sky, penalised maps, new kernels)

- sigma_8 per window, statistical error from 32 sky deletions and response error from kernel draws: 0.63 ± 0.23, 0.87 ± 0.08, 0.70 ± 0.05, 0.67 ± 0.04, 0.72 ± 0.04, 0.73 ± 0.03, 0.76 ± 0.02, 0.81 ± 0.02, 0.81 ± 0.04, 0.80 ± 0.02 for z0 = 0.1 to 1.0. Mean over 0.3 to 1.0 with the covariance between windows: **0.773 ± 0.016** (statistical 0.015, response 0.007). Before, with the spline kernels, the response term was 0.3 to 6 per window.
- Joint fit of the eight windows: **sigma_8 = 0.771 ± 0.019, Omega_m = 0.317 ± 0.008**, χ² 256 for 216; the fiducial point is at Δχ² = 6.2 (was inside 68%). With the data covariance alone the sigma_8 error is 0.018.
- The response error is small because the kernel is a few Gaussians. This is a model assumption and is said so in the paper.

## Effective density of sources (2026-12-08)

`scripts/effective_density.py` writes `reports/nn_sigma8/effective_density.png` and `data/effective_density.json`. Definition: n_eff = b² / N for unit bias. N is the white part of the whole-sky auto-spectrum of the map (fit of `sigma8.py` on k < 0.15 h/Mpc). The bias is the amplitude of the CMB lensing cross-spectrum at the fiducial cosmology with the fitted kernel shape (user, 2026-12-08: the bias trusted most). Per arcmin²:

| z0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.5 | 2.0 | 2.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lensing bias | 0.03 | 0.22 | 0.39 | 0.12 | 0.16 | 0.18 | 0.19 | 0.31 | 0.48 | 0.45 | 1.75 | 0.36 | 0.04 |
| error | 0.03 | 0.14 | 0.41 | 0.03 | 0.03 | 0.03 | 0.02 | 0.03 | 0.04 | 0.04 | 0.08 | 0.02 | 0.01 |
| bias from the DESI response | 0.07 | 0.28 | 0.65 | 0.24 | 0.29 | 0.31 | 0.28 | 0.43 | 0.65 | 0.54 | 2.04 | 0.36 | 0.03 |
| bias from the map clustering | 0.05 | 0.19 | 0.51 | 0.18 | 0.20 | 0.23 | 0.22 | 0.32 | 0.47 | 0.47 | 1.98 | 0.69 | 0.72 |

- For z0 ≤ 0.3 the white part is not measured on the linear bands (one to five bands; the value is the prior between zero and the level at ℓ > 900).
- The noise must come from the map auto-spectrum (user, 2026-12-08). The white cross-power with DESI gives only the noise shared with the DESI galaxies, scaled by their bias and weight; that estimate is in the JSON only.
- Totals with the lensing bias, best combination with non-negative weights and white parts correlated as the spectra at ℓ > 900 (neighbours 0.43 to 0.69): z0 ≤ 1: 1.2 (draws 1.1 to 2.0; sum of the windows 2.5; 0.8 if all power at ℓ > 900 is counted as noise). z0 > 1: 1.75, which is the z0 = 1.5 map alone (sum 2.15).
- Effective number on the 25,085 deg² of sky used: 1.1e8 (z0 ≤ 1) + 1.6e8 (z0 > 1) = 2.7e8 unit-bias sources; the sum assumes no white power shared between the two groups (their cross-spectra are not measured).
- Paper: subsection "Effective number of sources" at the end of the lensing section, figure `Paper/figures/neff.pdf` (same script; lensing bias and map-clustering bias only). The slice figure now precedes the kernel figure and shows the broad windows on the whole DESI overlap in grey (`cov_full`). Pushed to Overleaf (6ef1afd).
- Above z = 1 the lensing bias agrees with the DESI response (0.046, 0.025, 0.006 against 0.050, 0.025, 0.006); the clustering of the map spectrum at z0 = 2.0 and 2.5 gives 0.034 and 0.027.

## Where things are

- Local: `reports/nn_sigma8/data/response_fit/` holds `bands_prod`, `bands_prodh` (penalised), `bands_*_lam0`, `bands_prod_heldout`, `bands_prodh_full`, covariances `cov` (final), `cov_pass1`, `cov_lam0`, `cov_heldout`, `cov_full`, and fits `noprior` (baseline), `prior50`, `lam0`, `heldout`, `full`, `threshold2`, `pass1_*`, `first_*`. Bands and covariances are in `.gitignore`.
- sigma_8 products with the new kernels: `reports/nn_sigma8/data/gauss/` (`sigma8_<area>.json/.npz`, `areas.json`, `gaussian_sigma8.npz`, `s8om/`). The older products in `reports/nn_sigma8/data/` are untouched.
- NERSC: `$PSCRATCH/spx_modelcov_k7Qd2m` (isolated copy of the code, band powers, covariances `cov2` = final, job scripts `spx_modelcov.sh`, `spx_modelcov_sets.sh`). Jobs 62868858, 62869203 (covariance, two passes), 62869802 to 62869805 (band powers of the further sets), 62870101, 62870522 (their covariances). All in the CPU debug queue, one to two minutes each.
- Sky-deletion spectra for the sigma_8 jackknife: `/tmp/spx-spectra-jk`, a copy of `$PSCRATCH/spherex_issues_jhzbW6/spectra_jk`.

## Reproduce

```bash
R=reports/nn_sigma8/data/response_fit; D=reports/nn_sigma8/data; G=$D/gauss
python scripts/select_gaussian_response.py $R/bands_prod $R/cov/modelcov_z0500.npz /tmp/z0500.json --no-response-prior --threshold 1.8
python scripts/summarize_gaussian_fits.py $R/noprior $R/prior50
python -m spherexpump.nn.sigma8 $D/spectra_prod_sky.npz $R/noprior $G --gaussian --tag _sky
python -m spherexpump.nn.gaussian_sigma8 $D/spectra_prod_sky.npz $R/noprior /tmp/spx-spectra-jk $G/gaussian_sigma8.npz
python -m spherexpump.nn.s8om $D/spectra_prod_sky.npz $R/noprior $G/s8om --gaussian --nreal 300 --om 0.27 0.40 0.005 --s8 0.62 1.02 0.0125 --tag _sky
python scripts/paper/fig_response.py    # then fig_sigma8.py, fig_lensing.py, fig_spectra.py, fig_rho.py, fig_contour.py
```

## Open

- The quasar slices behind the low-redshift maps are more negative than literature magnification predicts (factor 1.45); not understood.
- `spectra.py` also makes its Gaussian covariances from measured spectra (lensing cross and auto-spectra). With wide bands on the whole sky and few spectra per band the same bias should be about 1 to 2%, but this was estimated, not measured.
- `Paper/figures/kernels.pdf` and `kernels_areas.pdf` are no longer used in the text but are still in the paper repository.
