# Gaussian fits to the DESI redshift response

**State, 2026-12-10 (current).** The fits were redone once more, by the user's decision of 2026-12-10: bands to
k < 0.25 h/Mpc with linear bias times the halofit matter power, all thirteen maps on the whole DESI overlap, the
original selection rule (response amplitude at least 1.8 jackknife errors) with one addition (a Gaussian is also
added when chi^2 of the fit without it is more than 3 sqrt(2 dof) above its degrees of freedom; this acts at
z0 = 1.0 only). sigma_8 per window, the joint Omega_m fit, effective density, lensing significance, figures and the
paper text are redone. **Read the last section, "Final state", first.** The sections in between are the record of
2026-12-08 (kmax = 0.15, kept under `response_fit/k15/`) and of what was tried on 2026-12-09 and 2026-12-10.
Nothing of 2026-12-09/10 is committed or pushed; nothing is running or queued.

**State, 2026-12-08 (superseded).** The fits were redone with a covariance made from fitted model spectra, literature magnification for all three tracers, and with and without the 50% response-fraction prior. All downstream fits were rerun with the new kernels and the paper text was brought in line; committed on the branch `response-fit-model-covariance` and pushed (paper 6ef1afd).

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

## Significance of the lensing detection (2026-12-09)

`scripts/lensing_significance.py` → `reports/nn_sigma8/data/lensing_significance.json` (not committed yet; in the paper, section 5; all scales: see the section of 2026-12-11 below).
Per window s_i = A_i / sigma_i from `p1_km` of `sigma8.Spectra.fit` (ACT and Planck outside ACT, Gaussian-fit shape,
bands with k < 0.15 h/Mpc); together S^2 = s^T rho^-1 s.

| z0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.5 | 2.0 | 2.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s_i | 2.7 | 9.4 | 13.5 | 18.2 | 22.5 | 26.4 | 30.9 | 35.8 | 39.7 | 40.0 | 66.3 | 43.8 | 10.9 |

- Correlation of the amplitudes (NaMaster blocks `covj_kk_*`): neighbours 0.30 to 0.78 for z0 <= 1 (rising with z0),
  second neighbours 0.04 to 0.36; broad maps 0.55 (1.5, 2.0), 0.34 (2.0, 2.5), 0.10. Between the two sets only from
  the 200 lensing simulations against the real maps: 0.45 (1.0 with 1.5), 0.26 (0.9 with 1.5), 0.21 (1.0 with 2.0).
- z0 <= 1: 52 sigma (plain quadrature sum 85; one joint fit of all windows 53.5; simulations alone 56).
- z0 > 1: 67 sigma (quadrature 80; joint fit 68; simulations 76), i.e. no more than z0 = 1.5 alone.
- All thirteen: 79 sigma (quadrature 117; the two sets as independent 85; simulations alone 86).
- Errors from the simulations are 0.84 to 1.03 of the analytic ones (0.87 at z0 = 1.5, 2.6 sigma of the scatter of
  200 simulations); not understood, hence the range 79 to 86.
- Without a shape (chi^2 of the band powers against zero, sqrt(chi^2 - dof)): the same bands give 53.5 and 68; all
  bands to l = 1535 give 83 (z0 <= 1) and 84 (z0 > 1). The two sets cannot be joined there (no blocks between them).

## Limits on the Gaussians and the low-redshift slices (2026-12-09)

Limits in `gaussian_response_z0500.optimize`: width 0.04 (1 + z_c) <= sigma <= 4 (0.044 at z_c = 0.1, a full width at
half maximum of 0.10, one DESI slice); centre between the first and the last slice centre (0.1 to 2.9 or 3.3).

Test (user's question: would low-redshift Gaussians be added without the width floor, or with a centre at or below
zero): one more Gaussian on top of the kept fit, all centres and widths refitted, jackknife errors of the added
amplitudes; scratch scripts, not in the repository. Delta chi^2 of the added Gaussian (4 parameters):

| z0 | current limits | width >= 0.005 (1 + z), centre >= 0 or >= -0.5 | centre in [-0.5, 0] |
|---|---|---|---|
| 0.9 | -14.3 (sigma 1.4, white) | -15.3 | -11.7 |
| 1.0 | -13.7 | -14.0 | -13.3 |
| 1.5 | -8.5 | -17.9 | -16.8 (sigma 0.56) |
| 2.0 | -6.2 | -8.5 | -9.6 (sigma 0.9) |
| 2.5 | -11.6 | -15.9 | -13.2 |

- Without the floor the added Gaussian becomes a spike of width 0.005 to 0.008 (the grid step is 0.005) inside one
  slice at z = 0.08 to 0.25. The response of the added Gaussian is 0.5 to 2.1 jackknife errors and its white part
  0.6 to 2.5; only z0 = 1.0 passes 1.8 (response -0.089 +- 0.043 at z = 0.21, width 0.006; 1.4 with the current floor,
  where chi^2 is 0.3 higher). Windows z0 <= 0.8 gain 2 to 10, or pick a survey-wide white pedestal (0.4 to 0.7).
- A centre below zero is never preferred to a centre inside the first slices.
- The points: the z = 0.1 slice has 3 bands (l = 30 to 41). Plotted means (1e-7): z0 = 1.5: +2.2 +- 1.8; 2.0: +1.3 +- 1.3;
  2.5: +2.1 +- 1.0, then +0.33 +- 0.13 at z = 0.2 and -0.07 +- 0.05 at z = 0.3; z0 = 1.0: +0.48 +- 0.58, +0.13 +- 0.12,
  +0.11 +- 0.05. The asinh axis of the figure (linear within 3% of the largest value of the panel) compresses these
  error bars.

## Negative points below the z0 = 1.0 window, and a weakness of the selection rule (2026-12-10)

- Amplitudes are free in sign (response and white, linear least squares); kept fits already have a negative
  component (z0 = 0.9: -0.057 +- 0.135 at 0.90 next to +0.254 at 0.89).
- z0 = 1.0, LRG slices: z = 0.5: -0.097 +- 0.030 (-3.2 sigma), z = 0.6: -0.056 +- 0.022 (-2.6 sigma), correlation 0.36,
  together chi^2 = 12.5 for 2 (3.1 sigma); the kept model is zero there. BGS at 0.3: +0.108 +- 0.052. z0 = 0.9 has
  -0.08 +- 0.06 at 0.5 and +0.10 +- 0.04 at 0.6, so the neighbour does not repeat the pattern.
- The rejected third trial of the stored fit is this feature: chi^2 1033.0 -> 1008.4 (24.6 for 4 parameters, p about
  6e-5), as two nearly cancelling Gaussians (+0.184 at 0.79, width 0.26; -0.176 at 0.74, width 0.23). The jackknife
  error of one amplitude of such a pair is 696, so the "added response amplitude" is 0.00 errors and the trial is
  rejected. The rule cannot accept a component that is degenerate with another one, whatever chi^2 says.
- With the negative Gaussian kept apart (its centre in [0.3, 0.7], the others above 0.85; both end at these limits):
  delta chi^2 = 23.8, response -0.060 +- 0.013 (4.4 errors).
- Size: lobe of -6% of the peak at z = 0.58, -3% of the integral. sigma_8 of this window 0.801 -> 0.795 (pair) or
  0.790 (bounded), error 0.020; mean redshift 1.028 -> 1.030 or 1.037. Not applied to the results.

## Selection by chi^2 gain: estimate (2026-12-10, user's question; nothing changed in the results)

Rule tried: add a Gaussian (4 parameters) while chi^2 drops by more than a threshold; scratch scripts, not in the repository.

- Noise level: data made of the kept model plus noise of the covariance, one more Gaussian searched as in the real
  fit (180 simulations, z0 = 0.5, 0.8, 1.5; 51 more at z0 = 1.0 agree): gain mean 7.9, median 7.4, 95% at 13.5, 99% at
  17.5. A threshold of 6.25 accepts a Gaussian that is pure noise in 66% of cases.
- Gains found (first added, second added, ...): 0.1: 9.1, 5.4; 0.2: 7.1, 6.0; 0.3: 9.6, 6.6, 8.8, 4.3;
  0.4: 23.4, 8.4, 9.0, 5.0; 0.5: 24.6, 10.0, 6.7, 6.8, 3.8; 0.6: 28.7, 9.3, 6.0; 0.7: 32.0, 8.6, 7.4, 7.5, 4.3;
  0.8: 31.2, 20.0, 7.3, 8.9, 5.8; 0.9: 44.1, 16.0, 14.3, 10.6, 4.4; 1.0: 74.4, 24.7, 9.7, 7.2, 4.6; 1.5: 46.8, 14.2, 4.9;
  2.0: 21.1, 6.9, 3.9; 2.5: 19.2, 12.4, 13.5, 7.8, 10.2, 6.4, 3.5.
- Threshold 6.25: 2 to 5 Gaussians per window, 7 at z0 = 2.5 (now 1, 3 at 0.9, 2 at 1.0). Kernels pick up broad
  components: mean redshift 0.495 -> 0.08 (z0 = 0.5), 0.784 -> 0.02 (0.8); jackknife error of sigma_8 from the kernel
  0.007 to 0.03 -> 0.035 to 0.10 per window; on the mean of the windows about 0.007 -> 0.030 (independent weights), and
  the mean 0.774 -> 0.792.
- Thresholds 13.5 or 17.5: z0 <= 0.3 unchanged, one more Gaussian for 0.4 to 0.7, 1.0, 2.0, two more for 0.8 (and 1.5 at
  13.5). Still bad: the second Gaussian of z0 = 0.4, 0.5, 0.6 is a survey-wide component (width 1.4 to 4, centre at a
  limit) wanted for its white part; its free response amplitude is noise and moves the kernel (z0 = 0.5: mean
  redshift 0.158 +- 0.69, sigma_8 0.724 -> 0.782, kernel error 0.008 -> 0.099). Kernel error on the mean about
  0.007 -> 0.022.
- Which gains need a response (chi^2 lost when the response amplitude of the added Gaussian is removed, shapes
  fixed): 0.4: 0.0 of 23.4; 0.5: 1.2 of 24.6; 0.6: 0.0 of 28.7; 0.7: 2.2 of 32.0; 0.8: 0.2 of 31.2 and 3.6 of 20.0;
  2.0: 0.3 of 21.1; against 0.9: 42.0 of 44.1 and 12.8 of 16.0; 1.0: 47.7 of 74.4 and 69.1 of 24.7; 1.5: 34.3 of 46.8.
- Reading (mine): accept a Gaussian on the 4-parameter gain with a threshold from the noise simulations (about 15),
  and give it a response amplitude only if that one parameter gains more than 6.25; otherwise it is white only.
  Expected: kernels unchanged for z0 <= 0.8 and 2.0, z0 = 0.9 as now, z0 = 1.0 gets the negative lobe
  (sigma_8 0.801 -> 0.795), z0 = 1.5 a second Gaussian (mean redshift 1.484 -> 1.490). Not implemented.

## Two-step chi^2 rule: implemented and tried (2026-12-10; not adopted, baseline untouched)

- `scripts/select_gaussian_response.py --rule gain` (`--gain 15`, `--response-gain 6.25`; `--rule amplitude` is still the
  default and is the rule of every stored result). A Gaussian is added if chi^2 drops by more than 15 for its four
  parameters; it keeps a response amplitude only if chi^2 is more than 6.25 better than with the best Gaussian that
  carries white cross-power only; otherwise that white-only Gaussian is taken if it gains more than 15 itself.
  Components now have a kind (`has_response` in the JSON; `joint_profile` and `MatchedBand.profile` take it).
- The search was too thin: only 1.3% of random starts reach the best third Gaussian of z0 = 0.9, so the 120 starts
  missed it one time in five, and the stored fit (three Gaussians, chi^2 1017.07) does not come back when run with one
  BLAS thread (1018.94, a cancelling pair, rejected). Now `--starts 1000` (default for both rules), and the candidate
  with a response and the white-only one each try the shapes of the other.
- Noise with 1000 starts (119 simulations, z0 = 0.5, 0.8, 1.0): gain mean 8.1, 95% at 14.7, 4% above 15.
- Fits in `response_fit/gain/` (covariances of the baseline, no prior). Gaussians (response + white only):
  0.1 to 0.3: 1 + 0 (unchanged); 0.4 to 0.7: 1 + 1 (survey-wide or distant white component; kernels unchanged, mean z
  within 0.001); 0.8: 1 + 2; 0.9: 2 + 1; 1.0: 3 + 0; 1.5: 2 + 1; 2.0: 1 + 1; 2.5: 1 + 1.
  chi^2: 937, 959, 936, 917 (0.4 to 0.7), 936 (0.8), 1017 (0.9), 1008 (1.0), 1132, 1100, 1142 (broad).
- Kernels that move: z0 = 0.8 mean z 0.784 -> 0.814 +- 0.005 (rms 0.107 -> 0.117): with one Gaussian the white part and
  the response had to share a shape; the white part sits at lower redshift (+0.57 at the main Gaussian, -0.54 at
  0.88, in 1e-7) and had pulled the response down. z0 = 1.0: negative lobe (-6% of the peak at z = 0.58), mean z
  1.030 +- 0.022, rms 0.148 -> 0.197 +- 0.038. z0 = 1.5: mean z 1.484 -> 1.507 +- 0.046, rms 0.40 -> 0.48 (response gain of
  the second Gaussian 6.17, just under 6.25, so white only; the third has a response, 6.6). z0 = 2.0: 1.737 -> 1.720.
  z0 = 2.5: 2.413 -> 2.295 +- 0.061, rms 0.35 -> 0.42 (white-only Gaussian at 2.51). z0 = 0.9: same kernel (0.930), the
  degenerate response pair is now a response and a white-only Gaussian (main amplitude 0.203 +- 0.015, was 0.254 +- 0.127).
- Kernel realisations: `GaussianResponse(..., kernel_draws=True)` and `gaussian_sigma8 --kernel-draws` combine the
  jackknife curves instead of the parameters (same to first order; baseline mean 0.7733 +- 0.0163 against 0.7729 +-
  0.0163). Needed for the cancelling pair of z0 = 1.0: parameter draws give a response error of 0.40 there, curves 0.038.
  `sigma8.py` and `s8om.py` do not have the option yet.
- sigma_8 (`reports/nn_sigma8/data/gauss_gain/gaussian_sigma8.npz`): per window unchanged within 0.007 except
  z0 = 0.8: 0.808 -> 0.770 (statistical 0.019) and z0 = 1.0: 0.801 -> 0.795 (response error 0.016 -> 0.038).
  Mean over 0.3 to 1.0: 0.773 +- 0.016 -> **0.762 +- 0.018** (statistical 0.016, response 0.007).
- Not done: prior-50, unpenalised, held-out and whole-overlap variants, a new covariance pass with the new models,
  the joint Omega_m fit, effective density, figures, paper.

## Selection with a higher kmax (user's idea, 2026-12-10): estimate only

Band powers exist to l = 800 (55 bands); the model covariances cover only the fitted bands (k < 0.15 h/Mpc), so a
real test needs a covariance job on NERSC. Estimate with diagonal jackknife errors, one slice, a response and a white
level (map z0 = 1.0): the error of the response with the white level free falls to 0.5 to 0.6 of its value at
kmax = 0.25 for slices at z >= 0.3 (0.44 at z = 0.2, 0.28 at z = 0.1, where the fitted range is now l = 30 to 41, i.e.
k = 0.10 to 0.14) and to 0.35 to 0.5 at kmax = 0.4 (0.14 at z = 0.1). The two templates stay correlated (0.98 -> 0.95 at
z = 0.1, 0.93 -> 0.88 at z = 0.5), a little more with halofit. Risk: at those scales the bias of the DESI tracers and
of the map is not a constant times the matter spectrum, and with smaller errors that mismatch can itself pass as
Gaussians.

## Refit with kmax = 0.25 and halofit, all windows on the whole overlap (2026-12-10; first report to the user, before the z0 = 1.0 fix)

User decision 2026-12-10: the two-step chi^2 rule is dropped ("doesn't make much physical sense"); original rule
(response amplitude at least 1.8 jackknife errors), bands to k < 0.25 h/Mpc with linear bias times the halofit matter
power (0.4 for the loss, 0.25 for the response fits, 0.15 for sigma_8), all thirteen maps fitted on the whole DESI
overlap, validation + test sky in grey in the slice figure. "Take that as final unless it becomes real bad."

State of the repository (mixed until the user decides):
- Old products moved to `response_fit/k15/` (fits with `git mv`, covariances and the `gain` trial plainly).
- New, top level of `response_fit/`: `first*` (first fits, diagonal jackknife stand-in covariance from
  `scripts/jackknife_standin_covariance.py`), `cov_pass1`, `pass1_noprior`, `cov` (final), `cov_heldout`
  (validation + test, all thirteen), `cov_lam0`, fits `noprior`, `prior50`, `lam0`; `bands_prodh_full_lam0` is new
  (NERSC job 62960529). Covariance jobs 62960601 (pass 1), 62960617 (held-out), 62961276 (pass 2), 62961278 (lam0),
  tables in `$PSCRATCH/spx_modelcov_k7Qd2m/k25/`; the code copy there has the new `slice_covariance.py` and
  `spline_response.py`. The second pass changes errors by under 0.2% in the median.
- Code: `spline_response.GAUSS_KMAX = 0.25`, `templates(..., kmax=)`, `Theory(nonlinear=True)` in the fit, the
  covariance, the figure and footprint scripts; the band of the 50% prior stays the last one below k = 0.15;
  `scripts/run_response_fits.sh`; `--starts 1000`. The band powers stop at l = 800, so slices beyond z = 1.65 end at
  k = 0.24 (z = 1.7) to 0.18 (z = 3.3). 1,292 band powers for a narrow map, 1,508 for a broad one.
- NOT redone: `gauss/` sigma_8 products, s8om, effective density, lensing significance, report figures, paper
  figures and text (all still kmax = 0.15). `fig_response.py` and `response_footprints.py` are already changed.

Fits (no prior): Gaussians, chi^2 / band powers, mean z (was):
0.1: 1, 1173/1292, 0.118 (0.110) | 0.2: 2, 1249, 0.098 +- 0.086 (0.189) | 0.3: 1, 1275, 0.299 | 0.4: 1, 1241, 0.409 |
0.5: 1, 1278, 0.496 | 0.6: 2, 1275, 0.485 +- 0.043 (0.586) | 0.7: 3, 1253, 0.585 +- 0.027 (0.682) |
0.8: 3, 1250, 0.459 +- 0.270 (0.784) | 0.9: 3, 1343, 0.928 | 1.0: 1, 1494, 1.011 (1.028) |
1.5: 4, 1540/1508, 1.552 +- 0.033 (1.484) | 2.0: 2, 1560, 1.837 (1.737) | 2.5: 1, 1535, 2.431 (2.413).

- New components are negative Gaussians behind the window: 0.2: -0.016 at z = 0.87 (2.5 errors); 0.6: -0.039 at 1.23
  (2.3); 0.7: -0.046 at 1.37 (3.6) and -0.078 at 0.54 (2.1); 0.8: -0.063 at 0.89 (3.9) and -0.005 at 2.0, width 0.72
  (2.6); 2.0: -0.007 at 0.79 (5.5). Negative part of the kernel integral: -14%, -15%, -13%, -26% (0.2, 0.6, 0.7, 0.8).
  The dips of the quasar slices at z = 1.2 to 1.4 are also in the validation + test points. For 0.6 and 0.7 the
  negative Gaussian sits at (1 + z) = 1.41 (1 + z0) both times (my note: [SIII] 9069/9532 over H-alpha is 1.38/1.45).
- Defects: z0 = 1.0 keeps one Gaussian with chi^2 1494 for 1292; the second gains 120 but is a cancelling pair at
  1.06 errors. z0 = 1.5 holds an exactly degenerate pair (same centre and width, amplitudes +-238), a wiggle at
  z = 0.66 in the kernel. Matched slice: data over model 1.09 (z0 = 2.0, pull +3.6) and 1.24 (z0 = 2.5, +7.8).
- 50% prior: same for z0 <= 1.0 except 0.2 (three Gaussians); 1.5: two; 2.0: three; 2.5: two, much narrower (rms 0.29).
- Whole-overlap model on validation + test (`footprints.json`): chi^2 1167 to 1301 for 1292 with nothing free;
  response factor 0.87 to 1.05 for z0 = 0.1 to 1.5, 0.87 +- 0.09 at 2.0 and **0.29 +- 0.17 at 2.5**: the whole-overlap
  fit of z0 = 2.5 is mostly memorisation of the training sky.
- sigma_8 with these kernels (scratch run, curve draws): per window 0.59, 0.94, 0.72, 0.67, 0.73, 0.81, 0.81, 0.88,
  0.80, 0.80 (was 0.63, 0.87, 0.70, 0.67, 0.72, 0.73, 0.76, 0.81, 0.82, 0.80); kernel errors 0.059 (0.2), 0.025, 0.021,
  0.044 (0.6 to 0.8), others 0.004 to 0.018. Mean 0.3 to 1.0: **0.776 +- 0.016** (was 0.773 +- 0.016); chi^2 of the
  windows about the mean 17.9 for 7 (was 26.5).

## Final state (2026-12-10): kmax = 0.25, halofit, whole overlap, bad-fit condition; propagated

User, 2026-12-10, after seeing the two figures: "those plots actually look pretty good"; one fix: do not stop at a fit
that is bad in absolute terms ("which I think is going to affect only z=1; the rest are perfectly fine").
Implemented as `--bad-chi2 3` in `scripts/select_gaussian_response.py` (rule `amplitude`): the next Gaussian is added
when (chi^2 - dof) / sqrt(2 dof) of the fit without it exceeds 3, up to `--max-gaussians 8`. It acts at z0 = 1.0
(excess 4.0 with one Gaussian) and, in the unpenalised set, at z0 = 2.5. The covariance of z0 = 1.0 was remade with
the new first-pass model (NERSC job 62963845).

Fits (`response_fit/noprior`, 1,292 / 1,508 band powers): Gaussians, chi^2, mean z:
0.1: 1, 1173, 0.118 +- 0.006 | 0.2: 2, 1249, 0.098 +- 0.086 | 0.3: 1, 1275, 0.299 | 0.4: 1, 1241, 0.409 | 0.5: 1, 1278, 0.496 |
0.6: 2, 1275, 0.485 +- 0.042 | 0.7: 3, 1253, 0.585 +- 0.027 | 0.8: 3, 1250, 0.459 +- 0.270 | 0.9: 3, 1343, 0.928 +- 0.007 |
1.0: 3, 1315, 1.037 +- 0.015 | 1.5: 4, 1540, 1.551 +- 0.033 | 2.0: 2, 1560, 1.837 +- 0.009 | 2.5: 1, 1535, 2.431 +- 0.009.
Peaks within 0.035 of z0; half-maximum widths 0.074 to 0.124 (z0 = 0.2 to 1.0). Negative part of the integral: -14%
(0.2), -15% (0.6), -13% (0.7), -26% (0.8), -4% (1.0). Response fraction in the last linear band of the matched slice:
104, 100, 96, 92, 88, 85, 79, 79, 94, 81% (z0 <= 1), 48, 28, 16% (broad).

- Whole-overlap model on validation + test (`footprints.json`): chi^2 1167 to 1301 for 1292; response factor 0.89 to
  1.05 for z0 = 0.2 to 1.0 (errors 0.05 to 0.08), 0.87 +- 0.17 at 0.1; 0.99 +- 0.05, 0.87 +- 0.09, **0.29 +- 0.17** at
  z0 = 1.5, 2.0, 2.5 (memorisation; said in the paper).
- 50% prior: same for z0 <= 1.0 except 0.2 (a further cancelling pair, an accident of the selection); broad: chi^2
  +64, +82, +107, mean z 1.548, 1.848, 2.463, rms of z0 = 2.5 0.29 (0.36 without).
- Unpenalised (`lam0`, broad ones now also on the whole overlap, `bands_prodh_full_lam0`): rms of the positive part
  0.150, 0.167, 0.202, 0.357 at z0 = 0.7 to 1.0 (0.108, 0.112, 0.140, 0.203 with the penalty).
- Magnification check: without it chi^2 +3 to +112 per map (z0 <= 0.9); factor on the literature coefficients
  1.28 +- 0.05 (quasars), 0.75 +- 0.11 (LRG).
- Kernel realisations are now combinations of the jackknife curves (`gaussian_kernels.py`, default; `--parameter-draws`
  in `gaussian_sigma8.py` gives the old ones).

Downstream (`reports/nn_sigma8/data/gauss/`, overwritten; the 2026-12-08 versions are in git):
- sigma_8 per window (statistical, kernel): 0.59 (0.21, 0.03), 0.94 (0.08, 0.06), 0.72 (0.05, 0.01), 0.67 (0.04, 0.00),
  0.73 (0.04, 0.01), 0.81 (0.03, 0.02), 0.81 (0.02, 0.02), 0.88 (0.02, 0.04), 0.80 (0.02, 0.02), 0.79 (0.02, 0.02).
  Mean over 0.3 to 1.0: **0.763 +- 0.018** (statistical 0.015, kernels 0.010); was 0.773 +- 0.016.
- Joint fit: **sigma_8 = 0.771 +- 0.017, Omega_m = 0.321 +- 0.006**, chi^2 262.5 for 216; fiducial point at
  Delta chi^2 = 5.4; at fiducial Omega_m 0.782 +- 0.016. With the data covariance alone chi^2 is 351 and the best fit
  0.764 / 0.330: the kernel uncertainty now matters for the quality of the fit.
- Areas (lensing and clustering amplitudes against the training area): unchanged (0.88, 1.02, 0.98, 0.95).
- Effective density: z0 <= 1: 0.03, 0.19, 0.41, 0.12, 0.16, 0.17, 0.18, 0.26, 0.47, 0.46; broad 1.80, 0.40, 0.04; totals
  1.2 and 1.8 per arcmin^2, 1.1e8 + 1.6e8 = 2.7e8 sources. Lensing significance unchanged (79 sigma, 79 to 86).
- Figures: all of `scripts/paper/fig_*.py` rerun into `Paper/figures/`; the slice figure shows the whole overlap in
  black and validation + test in grey for all thirteen windows; report figures `response_crosspower_*.png`.
- Paper (`Paper/main.tex`, pulled at 6649878, edited locally, builds to 29 pages, **not committed, not pushed**):
  section 3.3 (non-linear P, k < 0.25, whole overlap, bad-fit condition, numbers), magnification paragraph, section
  3.5 (curve realisations), both captions, results (kernels, a new paragraph on the negative responses, penalty,
  generalisation, spectra between maps, above z = 1), sigma_8 paragraphs, effective number, conclusions, abstract
  and introduction ("between two and three standard deviations"), appendix. Two new `\acheck` flags: the
  (1 + z) = 1.41 (1 + z0) position of the negative Gaussians at z0 = 0.6 and 0.7, and the z0 = 0.2 difference of the
  prior fit. Copy of the text before the edits: scratch `k25/main_before_k25.tex`.

Reproduce (replaces the block above):

```bash
R=$PWD/reports/nn_sigma8/data/response_fit; D=reports/nn_sigma8/data; G=$D/gauss
python scripts/jackknife_standin_covariance.py $R/bands_prod /tmp/standin_bands_prod        # first fits only
scripts/run_response_fits.sh $R/bands_prod $R/cov modelcov $R/noprior "z0100 ... z1000" --no-response-prior
scripts/run_response_fits.sh $R/bands_prodh_full $R/cov modelcov $R/noprior "z1500 z2000 z2500" --no-response-prior
# covariances: NERSC, $PSCRATCH/spx_modelcov_k7Qd2m, TABLE=k25/table_pass2.txt sbatch --export=ALL spx_modelcov_sets.sh
python scripts/response_footprints.py; python scripts/magnification_check.py
for a in sky all skyout train test; do python -m spherexpump.nn.sigma8 $D/spectra_prod_$a.npz $R/noprior $G --gaussian --tag _$a; done
python scripts/compare_areas.py $G /tmp train,test,skyout,sky,all
python -m spherexpump.nn.gaussian_sigma8 $D/spectra_prod_sky.npz $R/noprior /tmp/spx-spectra-jk $G/gaussian_sigma8.npz
python -m spherexpump.nn.s8om $D/spectra_prod_sky.npz $R/noprior $G/s8om --gaussian --nreal 300 --om 0.27 0.40 0.005 --s8 0.62 1.02 0.0125 --tag _sky
python scripts/effective_density.py; python scripts/lensing_significance.py
(cd scripts/paper && for f in fig_response fig_sigma8 fig_lensing fig_spectra fig_rho fig_contour; do python $f.py; done)
```

Open: the exactly degenerate pair in the z0 = 1.5 fit (a wiggle at z = 0.66); the negative responses (real, also on
validation + test; origin not understood); the band powers end at l = 800 (slices beyond z = 1.65 stop at k = 0.24 to
0.18); old products under `response_fit/k15/` and the trial outputs `k15/gain`, `data/gauss_gain` can be deleted
once the user is content.

## Paper changes after the final refit (2026-12-10)

- Table 1 (Gaussians, band powers, dof, chi^2, p per window) and the outcome of the selection moved from section
  3.3 to the start of section 4 (committed by the user as 856ee66).
- New figure 9, `figures/spectra_broad.pdf` (`scripts/plot_broad_spectra.py`, fits in `data/gauss_prodh/`): auto- and
  cross-spectra of the three broad maps, with one pointer sentence; pushed as e1abf65.
- The 50% response-fraction prior is out of the paper (user, 2026-12-10: "it adds more noise than signal"): no orange
  line in the kernel figure, no sentence in its caption, the appendix paragraph "Response fraction" and its
  `\acheck` removed. The fits stay in `response_fit/prior50` and `--response-prior` stays in the code; they are not
  to be shown again. Local only, not pushed.

## z0 = 0.2 in the cosmology fits; paper pass of 2026-12-10 (pushed as 72805b2)

User, 2026-12-10: use the z0 = 0.2 window in the sigma_8 mean and in the sigma_8-Omega_m fit (was 0.3 to 1.0).

- Defaults changed: `s8om.py --zmin 0.2`, `gaussian_sigma8.py --zmin-comb 0.2` (new; `--recombine` redoes the mean
  from the stored covariances without refitting), `compare_areas.py` `ZMIN = 0.2` (also writes `mean_err_corr`, the
  error of the mean with windows correlated as sigma_8 is on the whole sky). `sigma8.py --zmin-comb` still 0.3; its
  `combined` block is not used in the paper.
- Mean over 0.2 to 1.0: 0.768 +- 0.018 (stat 0.015, kernels 0.010); chi^2 of the nine windows about the mean 28.6
  for 8 (p = 4e-4; with 0.3 to 1.0 it was 18.7 for 7, p = 0.009). The windows are NOT consistent within errors.
- Per-window fits (dof = data - 3): chi^2 6.3/6, 18.5/12, 23.3/18, 15.0/21, 26.1/24, 38.0/30 for z0 = 0.2 to 0.7;
  63.1/33, 63.6/36, 58.7/36 at 0.8, 0.9, 1.0.
- Joint fit, nine windows, 243 data, 20 parameters: sigma_8 = 0.770 +- 0.018, Omega_m = 0.321 +- 0.006,
  chi^2 274.6 / 223; fiducial point Delta chi^2 = 5.4; at fiducial Omega_m 0.782 +- 0.016; data covariance alone
  chi^2 362.2, 0.763 +- 0.017, 0.330 +- 0.008. (Eight windows: 0.771 +- 0.017, 0.321 +- 0.006, 262.5 / 216.)
- Areas against the training area, 0.2 to 1.0: lensing 0.88 +- 0.08 (held-out), 1.02 +- 0.05 (outside DESI);
  auto-spectrum 0.98 +- 0.05, 0.95 +- 0.03.
- Paper: figures now numbered in the order of first citation (floats sit before the paragraph that cites them
  first; generalisation is figure 13, sigma_8 per window 14); `\acite` (Dalal et al. 2008, arXiv:0710.4560) and the
  user's `\awrite` on the chi^2 of the sigma_8 fits done; text shortened; numbers in the user's conclusions made
  consistent with the sections (lensing about 80 sigma = 79; 270 million sources, not 400; 8 x 8 pixels per output
  pixel, not 64 x 64). One sentence on the broad windows' footprint factors (0.99, 0.87, 0.29: memorisation at
  z0 = 2.5) kept in the generalisation paragraph after the user had commented out the paragraph "Above z = 1".
  One `\acheck` left: name and reference of the SPHEREx cube product (section 2.1).

## Lensing significance on all scales (2026-12-11; paper pushed as 9ac92f5)

User, 2026-12-11: measure the lensing significance on all scales, non-linear ones included, with the correlations,
for the abstract and section 5. `scripts/lensing_significance.py` now also writes `scales` in
`lensing_significance.json` (k < 0.15 h/Mpc, all bands, a series of l_max and of k_max). Two measures, which agree:

- amplitude: one amplitude per window of the kernel shape with the halofit matter power (a matched filter), every
  band; correlations analytic (`covj_kk_*`) within a set, from the 200 lensing simulations between the sets.
- null: sqrt(chi^2 - n) of all band powers against zero; covariance analytic within a set (all windows and bands),
  between the sets diagonal in the band with the correlation coefficient of the simulations.

| | amplitude | null | z0 <= 1 | z0 > 1 |
|---|---|---|---|---|
| k < 0.15 h/Mpc | 79.3 | 78.3 | 52.2 | 66.9 |
| all bands, 30 <= l <= 1535 | 109.8 | 110.1 | 80.9 | 83.8 |

- All bands: chi^2 = 12990 for 858 band powers; the 200 simulations give 851 +- 41 (largest 973), so the
  covariance is right. Per window (null): 14, 25, 35, 38, 40, 44, 47, 52, 56, 53 and 84, 50, 13.
- Growth with l_max: 40 (l <= 109), 66 (209), 80 (309), 90 (509), 99 (759), 106 (1009), 110 (1535). By k_max:
  66 (0.10), 79 (0.15), 95 (0.25), 105 (0.40), 108 (0.60), 110 (1.0 h/Mpc).
- A band-by-band version that ignores the correlation between bands is 7% low (neighbouring bands are correlated
  at -0.1 to -0.03, which helps a smooth signal); not used.
- Paper: abstract "110 sigma over l <= 1535 (79 sigma over linear scales)", a paragraph in section 5, one clause in
  the introduction and the conclusions. Not caveated in the paper: above l of about 800 the lensing reconstructions
  are outside the range ACT and Planck use for their own spectra (extragalactic foregrounds).

## Consistency of the nine sigma_8 values: noise of the covariance (2026-12-11)

chi^2 about the mean, 28.6 for 8, uses the full 9 x 9 covariance (sky deletions + kernel draws; neighbours are
correlated at up to 0.8 statistically, 0.4 to 0.8 in total). With the diagonal alone it is 20.3 (p = 0.009).
The quoted p = 4e-4 takes the covariance as known, but its statistical part comes from 32 sky deletions. Null
distribution by simulation (statistical part Wishart with 31 degrees of freedom, kernel part fixed, 40,000 draws):
mean 8.8 instead of 8, p(> 28.6) = 0.003. With the statistical part alone it would be 0.026 (Hotelling). Error of
the mean with estimated weights 0.019 (quoted 0.018). Corrected in the paper (pushed as 183386c): p = 3e-3, and the sentence
now says that the full covariance between windows is used.
