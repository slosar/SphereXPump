# sigma_8 from the maps below z = 1: spectra, fits, and the maps against each other

2026-12-01, extended 2026-12-02. First implementation of `docs/SIGMA8_PLAN.md`. Maps: `reports/nn_prod/report.md`. State and jobs:
`NN_TODO.md`, `docs/NN_STATE.md`.

The maps are the ten narrow windows z0 = 0.1 to 1.0, each without (`lam0ft_s0`) and with (`lam3ft_s0`) the
off-window penalty, as they are: 300 + 120 training steps, one seed (300 further steps were tried later and
change σ_8 by under 0.01: paragraph "Refined maps"). The first version (2026-12-01, from "Summary of
the first version" on) used the training and validation areas of the DESI footprint (9,086 deg²) and the response
measured on the training area. **On 2026-12-02 the user released the held-out area**; the next section has the
response from the full overlap with DESI, the comparison of the areas, and the whole sky.

## Whole sky, held-out area, response from the full overlap (2026-12-02)

Decisions of the user: apply the maps to the whole sky; measure the response again on training + validation +
held-out area together; if map × κ and the map auto-spectra agree between the training area, the held-out area
and the whole sky, this stage is done. The error is then dominated by the response, which is accepted.

**What was made** (all in the debug queues, 35 minutes in total):

- *Whole-sky maps.* The networks of all ten windows, both maps, applied in one pass to the 8,813 SPHEREx tiles
  that touch the ACT DR6 or the Planck PR4 lensing mask (jobs 62408414, 62408415; `spherexpump/nn/sky.py`,
  `scripts/nn_sky_prep.sh`, `scripts/nn_sky.sh`). On the blocks of the training set they reproduce the maps of
  the training to seven digits. For the spectra the sky is cut to the stellar density and the dust reddening
  found in the training set (log10 density ≤ 4.19, E(B−V) ≤ 0.157: the 99.9th percentiles): 25,640 deg² remain,
  14,441 deg² of them outside the DESI footprint; 8,691 deg² lie in the ACT mask (5,035 outside DESI). The list of
  anomalous patches exists only inside the DESI footprint; outside nothing is masked.
- *Response on every area* (job 62408416, `xkernel.py --splits train,val,test,all`).
- *Spectra per area* (`spectra.py --area`): training (8,014 deg²), held-out (2,185 deg²), all three (11,272 deg²),
  whole sky, sky outside DESI.

**The magnification coefficient settles.** α per area: training −1.61 ± 0.14, validation −0.73 ± 0.28, held-out
−1.52 ± 0.30. The held-out area agrees with the training area; the validation area is the odd one (χ² = 7.9 for
2 degrees of freedom). On all areas together **α = −1.52 ± 0.12**, which is used below in place of −1.43 ± 0.36.

**Do the areas agree?** All areas fitted with the same response (the one of the full overlap). Amplitude of the
lensing cross-spectrum and of the signal in the auto-spectrum in units of the training area, mean over z0 = 0.3
to 1.0 with the correlation between windows taken into account (maps without penalty; with penalty the same
within 0.01):

| area | map × κ | map auto-spectrum |
|---|---|---|
| held-out (independent of training) | 0.88 ± 0.07 | 0.99 ± 0.04 |
| sky outside the DESI footprint (independent) | 1.04 ± 0.04 | 0.96 ± 0.03 |
| whole sky (contains the training area) | 1.03 ± 0.04 | 0.97 ± 0.03 |

![areas](figures_sky_nocut/s8_10_areas.png)

- **Auto-spectra agree** between the three independent areas within 1 to 4% (at most 1.4σ).
- **Map × κ agrees between the training area and the sky outside DESI** (+4 ± 4%). On the held-out area it is
  12% lower, 1.8σ; the low values are at z0 = 0.3 and 0.6 to 0.8. With the far larger independent sky outside
  DESI on the side of the training area, this reads as a fluctuation of the smallest area and not as a sign that
  the networks behave differently on sky they were not trained on.
- The errors of the two ratios use the correlation of σ_8 between windows from the spectra as a stand-in for the
  correlation of the amplitudes; they are good to perhaps 20%.
- Per window the scatter is larger than these means suggest (figure): map × κ outside DESI is 1.1 to 1.2 at
  z0 = 0.4 to 0.6 and 0.8 at 0.3.

**σ_8 per window** (ACT and Planck outside ACT, k < 0.15 h/Mpc, broad component of the response free). Errors:
fit, then response where given.

| z0 | training | held-out | DESI footprint, all | sky outside DESI | whole sky | whole sky, penalty | S/N of C^κm on the whole sky: ACT, Planck | χ² / data, whole sky |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.67 ± 0.49 | 0.45 ± 0.96 | 0.35 ± 0.38 ± 0.05 | 0.91 ± 0.31 | 0.74 ± 0.24 ± 0.10 | 0.71 ± 0.23 ± 0.10 | 2, 3 | 0 / 3 |
| 0.2 | 0.77 ± 0.15 | 0.69 ± 0.30 | 0.83 ± 0.13 ± 0.05 | 0.69 ± 0.11 | 0.77 ± 0.08 ± 0.04 | 0.77 ± 0.08 ± 0.04 | 6, 9 | 5 / 9 |
| 0.3 | 0.77 ± 0.09 | 0.56 ± 0.17 | 0.73 ± 0.08 ± 0.03 | 0.62 ± 0.07 | 0.69 ± 0.05 ± 0.03 | 0.68 ± 0.05 ± 0.03 | 9, 13 | 17 / 15 |
| 0.4 | 0.62 ± 0.06 | 0.53 ± 0.11 | 0.64 ± 0.05 ± 0.03 | 0.72 ± 0.05 | 0.70 ± 0.03 ± 0.03 | 0.68 ± 0.04 ± 0.03 | 14, 19 | 23 / 21 |
| 0.5 | 0.65 ± 0.05 | 0.58 ± 0.09 | 0.65 ± 0.04 ± 0.03 | 0.81 ± 0.04 | 0.76 ± 0.03 ± 0.04 | 0.77 ± 0.03 ± 0.04 | 17, 24 | 15 / 24 |
| 0.6 | 0.72 ± 0.05 | 0.55 ± 0.07 | 0.72 ± 0.04 ± 0.04 | 0.83 ± 0.04 | 0.81 ± 0.03 ± 0.04 | 0.83 ± 0.03 ± 0.05 | 20, 28 | 19 / 27 |
| 0.7 | 0.80 ± 0.04 | 0.64 ± 0.07 | 0.79 ± 0.03 ± 0.03 | 0.85 ± 0.03 | 0.83 ± 0.02 ± 0.04 | 0.85 ± 0.03 ± 0.05 | 26, 34 | 39 / 33 |
| 0.8 | 0.79 ± 0.03 | 0.63 ± 0.06 | 0.77 ± 0.03 ± 0.03 | 0.83 ± 0.02 | 0.81 ± 0.02 ± 0.03 | 0.84 ± 0.02 ± 0.04 | 31, 39 | 62 / 36 |
| 0.9 | 0.77 ± 0.03 | 0.71 ± 0.05 | 0.76 ± 0.02 ± 0.02 | 0.79 ± 0.02 | 0.78 ± 0.02 ± 0.02 | 0.82 ± 0.02 ± 0.04 | 35, 45 | 63 / 39 |
| 1.0 | 0.74 ± 0.03 | 0.72 ± 0.05 | 0.73 ± 0.02 ± 0.02 | 0.76 ± 0.02 | 0.75 ± 0.01 ± 0.02 | 0.74 ± 0.02 ± 0.03 | 37, 48 | 69 / 39 |

**The windows together** (z0 = 0.3 to 1.0, covariance between windows from 400 joint realisations; columns as in
the table of the first version further down: simple weights, then least squares with its parts and χ²):

| | no penalty, simple weights | no penalty, least squares | penalty, simple weights | penalty, least squares |
|---|---|---|---|---|
| DESI footprint, all three areas (11,272 deg²) | 0.737 ± 0.028 | 0.712 ± 0.025 (0.018, 0.017); 11.9 | 0.743 ± 0.036 | 0.720 ± 0.033 (0.022, 0.025); 11.9 |
| the same, response zero beyond z0 + 1 | 0.748 ± 0.025 | 0.734 ± 0.023 (0.018, 0.013); 19.2 | 0.746 ± 0.030 | 0.730 ± 0.029 (0.022, 0.018); 17.0 |
| whole sky (25,640 deg²) | 0.771 ± 0.024 | 0.753 ± 0.021 (0.014, 0.018); 8.0 | 0.775 ± 0.031 | 0.741 ± 0.029 (0.015, 0.025); 14.8 |
| the same, response zero beyond z0 + 1 | 0.785 ± 0.019 | 0.775 ± 0.018 (0.014, 0.013); 10.1 | 0.781 ± 0.024 | 0.760 ± 0.023 (0.015, 0.017); 13.8 |
| sky outside the DESI footprint (14,441 deg²) | 0.786 ± 0.026 | 0.755 ± 0.023 (0.017, 0.018); 10.7 | 0.790 ± 0.036 | 0.748 ± 0.033 (0.022, 0.026); 17.0 |

- **Whole sky: σ_8 = 0.77 ± 0.02 (0.785 ± 0.019 with the response zero beyond z0 + 1)**, against 0.814 of the
  fiducial cosmology. The part of the error from the spectra is 0.014, the part from the response 0.013 to 0.018:
  the response is the limit, as expected.
- **DESI footprint 0.74 ± 0.03, sky outside 0.79 ± 0.03**: 1.3σ apart with the full errors, about 1.7σ if the
  response, which is common to both, is left out of the error of the difference.
- Against the first version on the DESI footprint (0.773 ± 0.044): the response from the full overlap and the new
  α lower the mean by 0.03 to 0.04 and its error from the response from 0.027 to 0.017.
- **Fits on the whole sky are poor at z0 = 0.8 to 1.0**: χ² of 62 to 69 for 36 to 39 data. With lensing detected
  at 31 to 49σ in these windows the model (one response, one amplitude, white noise, Gaussian errors) no longer
  describes the spectra within the errors. The quoted errors of these three windows are too small by about 1.3 if
  scaled by the square root of χ² per degree of freedom. Not yet looked into.
- Lensing is detected on the whole sky in every window from z0 = 0.2 (6σ and 9σ) up to 37σ (ACT) and 48σ
  (Planck) at z0 = 1.0, on the linear bands alone.
- Budget of the response error per window on the whole sky: noise of the response measurement 0.014 to 0.030, α
  0.008 to 0.015, scale of the LRG and BGS windows 0.002 to 0.019. The noise of the measurement now dominates,
  not α.

All spectra with their fits for the whole sky: `figures_sky/` (same file names as in `figures/`, e.g.
`figures_sky/s8_02_auto_lam3ft_s0.png`, `s8_03_lensing_...`, `s8_04_cross_...`, `s8_05_sigma8.png`).

![sigma8 sky](figures_sky_nocut/s8_05_sigma8.png)

**With the deep fields cut out** (decision of the user, 2026-12-02: they stay in the training, not in the spectra
for σ_8; from here on the standard, `spectra.py --nhits-max 18`). The cut: blocks with a mean of 18 or more SPHEREx
exposures. It was chosen from the mean of every map against the number of exposures (pixels of NSIDE 256, in
units of the pixel rms of the bulk of the sky):

| exposures | largest shift of the mean over the ten windows | sky in the bin |
|---|---|---|
| below 16 | 0.10 | 24,672 deg² |
| 16 to 18 | 0.13 | 422 deg² |
| 18 to 20 | 0.26 (z0 = 1.0) | 214 deg² |
| 20 to 25 | 0.6 | 191 deg² |
| 25 and more | 1.75 (z0 = 1.0); 0.3 to 0.7 for z0 = 0.6 to 0.9 | 138 deg² |

Below 18 the dependence is small and smooth, which the linear deprojection of the exposure map takes out; above
it rises steeply. 18 is the 98.5th percentile of the training set. Removed: 554 deg² of the whole sky (2.2%), 126
deg² of the DESI footprint (1.1%). Below 9 exposures the maps are noisier (rms up by 3 to 25%) but not shifted;
left in. The response is still measured with these blocks.

| mean over z0 = 0.3 to 1.0, with the cut | no penalty, simple weights | no penalty, least squares | penalty, simple weights | penalty, least squares |
|---|---|---|---|---|
| DESI footprint, all three areas (11,146 deg²) | 0.740 ± 0.029 | 0.721 ± 0.026 (0.019, 0.018); 10.9 | 0.746 ± 0.036 | 0.721 ± 0.033 (0.021, 0.026); 10.7 |
| the same, response zero beyond z0 + 1 | 0.752 ± 0.025 | 0.741 ± 0.023 (0.019, 0.013); 19.1 | 0.748 ± 0.030 | 0.729 ± 0.028 (0.020, 0.018); 15.4 |
| whole sky (25,085 deg²) | 0.772 ± 0.024 | 0.748 ± 0.021 (0.014, 0.018); 9.8 | 0.775 ± 0.032 | 0.739 ± 0.029 (0.017, 0.025); 14.9 |
| the same, response zero beyond z0 + 1 | 0.786 ± 0.019 | 0.775 ± 0.018 (0.014, 0.013); 11.4 | 0.781 ± 0.024 | 0.761 ± 0.023 (0.016, 0.017); 14.0 |
| sky outside the DESI footprint (14,013 deg²) | 0.788 ± 0.028 | 0.763 ± 0.025 (0.017, 0.019); 10.3 | 0.791 ± 0.035 | 0.759 ± 0.033 (0.022, 0.026); 14.6 |

- **The cut changes almost nothing.** The means move by at most 0.004 (simple weights), single windows by at most
  0.015 (z0 = 0.3) and +0.007 to +0.011 at z0 = 1.0, where the signal of the auto-spectrum falls by 1.3%. The
  comparison of the areas is unchanged (map × κ: held-out 0.89 ± 0.07, sky outside DESI 1.03 ± 0.04; auto-spectrum
  0.99 ± 0.04 and 0.96 ± 0.03, in units of the training area).
- **The poor fits on the whole sky at z0 = 0.8 to 1.0 are not from the deep fields**: χ² stays at 63, 64 and 59 for
  36 to 39 data.
- The tables and figures above this paragraph are from before the cut; they are kept in `data/nocut/` and
  `figures_sky_nocut/`. `data/sigma8_<area>.json`, `figures/s8_10_areas.png` and `figures_sky/s8_*.png` are with the
  cut.

**Refined maps: 300 further training steps change nothing that matters** (user, 2026-12-01: "let's try a bit
harder"; runs `lam0ft2_s0` and `lam3ft2_s0`, job 62405272). The whole chain was repeated with them: whole-sky pass
(62415801), response on all areas (62415802), spectra per area with the deep-field cut (62417291, 62417297,
62417962, 62417963, 62418571), fits. Magnification coefficient from the refined penalised maps, all three areas:
α = −1.44 ± 0.12 (before −1.52 ± 0.12).

| mean over z0 = 0.3 to 1.0, refined maps | no penalty, simple weights | no penalty, least squares | penalty, simple weights | penalty, least squares |
|---|---|---|---|---|
| DESI footprint, all three areas | 0.749 ± 0.031 | 0.734 ± 0.027 (0.023, 0.019); 13.5 | 0.752 ± 0.035 | 0.732 ± 0.033 (0.022, 0.025); 10.7 |
| the same, response zero beyond z0 + 1 | 0.756 ± 0.026 | 0.752 ± 0.024 (0.023, 0.014); 21.5 | 0.751 ± 0.029 | 0.732 ± 0.028 (0.021, 0.017); 14.3 |
| whole sky | 0.779 ± 0.025 | 0.760 ± 0.023 (0.015, 0.019); 8.7 | 0.780 ± 0.030 | 0.764 ± 0.029 (0.015, 0.025); 11.7 |
| the same, response zero beyond z0 + 1 | 0.787 ± 0.020 | 0.780 ± 0.018 (0.014, 0.014); 12.8 | 0.780 ± 0.024 | 0.771 ± 0.023 (0.015, 0.017); 11.7 |
| sky outside the DESI footprint | 0.792 ± 0.028 | 0.773 ± 0.025 (0.018, 0.020); 8.7 | 0.792 ± 0.033 | 0.776 ± 0.032 (0.021, 0.026); 16.5 |

- **Means.** With simple weights they move by −0.001 to +0.009 against the table above (whole sky, no penalty:
  0.772 → 0.779), a third of the error at most. The errors agree within 0.002. The least-squares means rise by 0.003 to
  0.025; they depend more on single windows.
- **Single windows** (whole sky, z0 = 0.3 to 1.0): changes of 0.002 to 0.013 in size without penalty, up to 0.033
  with it (z0 = 0.6: 0.833 → 0.800), against errors of 0.024 to 0.062. The largest common change is at z0 = 1.0: +0.013 and +0.020.
- **No gain in signal to noise.** S/N of the lensing cross-spectrum per window, whole sky: 13.8 to 53.1 before,
  13.9 to 52.0 after (no penalty). Fit errors per window unchanged within 0.0015.
- **Areas against each other**: as before. Map × κ relative to the training area: held-out 0.887 (before 0.886),
  sky outside DESI 1.033 (1.030), whole sky 1.023 (1.021); auto-spectrum 0.991, 0.976, 0.983 (0.988, 0.957, 0.972).
- **The poor fits at z0 = 0.8 to 1.0 on the whole sky stay**: χ² 61, 61, 53 for 36 to 39 data (before 63, 64, 59).
- This agrees with the validation scores, which rose by 0.000 to 0.006 (z0 = 0.2 to 1.0). **The maps were converged
  for this purpose**; the first maps (`lam0ft_s0`, `lam3ft_s0`) stay the reference, and the refined ones are a check
  of how much a different stopping point moves σ_8: under 0.01 in the mean.

Files: `data/ft2/sigma8_<area>.json`, `data/ft2/areas.json`, `data/xkern_ft2/response_<area>.json`,
`figures_ft2/` (all spectra with fits on the whole sky, `s8_10_areas.png`). Spectra and `xkernel_fit` files:
`$PROJ_DIR/SphereXPump_data/nn_prod/spectra/spectra_prod_<area>_ft2.npz` and `.../xkern_ft2/`. Commands as at the end
of this section with `--anchor lam3ft2_s0` for `response`, `xkern_ft2` and `spectra_prod_<area>_ft2.npz`.

![sigma8 refined](figures_ft2/s8_05_sigma8.png)

**Pictures of the maps** (`scripts/sky_lowres.py` on NERSC, `scripts/make_sky_maps.py` locally): every window smoothed
to 1.5° FWHM in `figures_sky/sky_01_maps_lam0ft_s0.png` and `..._lam3ft_s0.png`; areas, exposures, stars and dust in
`figures_sky/sky_02_areas.png`.

![maps](figures_sky/sky_01_maps_lam0ft_s0.png)

![areas](figures_sky/sky_02_areas.png)

- **The SPHEREx deep fields at the two ecliptic poles show as rings in the maps**, strongest at z0 = 0.7 to 1.0
  (the north pole at RA 270°, Dec +66° lies inside the DESI footprint). There the mean number of exposures is far
  above the rest of the sky (median 10.5, 99th percentile 21; 138 deg² of the used sky are above 25, 69 deg² of
  them inside the DESI footprint). These pixels were in all spectra of the first pass, where the number of
  exposures is only projected out linearly; they are cut now (paragraph above).
- The maps of z0 = 0.1 and 0.2 show structure on scales of tens of degrees; whether it is nearby large-scale
  structure or a systematic is not established.

**Unchanged caveat.** These are the numbers of the route the user trusts (lensing cross and map auto-spectrum).
The open question of the normalisation against DESI (sections below) is not touched by any of this: if the
auto-spectra hold power that does not follow matter, all values here are low by the same factor.

Files: `data/sigma8_<area>.json` and `.npz` for `train`, `test`, `all`, `all_cut`, `sky`, `sky_cut`, `skyout`;
`data/areas.json`; `data/xkern_all/response_<area>.json`. The spectra files `spectra_prod_<area>.npz` (12 MB each)
and the `xkernel_fit` files of all areas are not in git: `$PROJ_DIR/SphereXPump_data/nn_prod/spectra/` and
`.../xkern_all/` on NERSC, to be copied to `data/` and `data/xkern_all/`. Commands:

    D=reports/nn_sigma8/data
    python -m spherexpump.nn.response $D/xkern_all --splits train,val,test; python -m spherexpump.nn.response $D/xkern_all --splits all
    for A in all sky skyout; do python -m spherexpump.nn.sigma8 $D/spectra_prod_$A.npz $D/xkern_all $D --split all --tag _$A; done
    for A in all sky; do python -m spherexpump.nn.sigma8 $D/spectra_prod_$A.npz $D/xkern_all $D --split all --cut 1 --tag _${A}_cut; done
    for A in train test; do python -m spherexpump.nn.sigma8 $D/spectra_prod_$A.npz $D/xkern_all $D --split all --nreal 40 --tag _$A; done
    python scripts/compare_areas.py $D reports/nn_sigma8/figures train,test,skyout,sky,all
    python scripts/make_sigma8_plots.py $D/spectra_prod_sky.npz $D reports/nn_sigma8/figures_sky _sky _sky_cut

## Summary of the first version (training and validation areas, 2026-12-01)


- **σ_8 per window.** From z0 = 0.3 to 1.0 the eight windows give σ_8 between 0.65 and 0.89 with total errors of
  0.04 to 0.10 each (fiducial cosmology: 0.814). The windows 0.1 and 0.2 have one and three linear bands and say
  little.
- **σ_8 of neighbouring windows is strongly correlated**: 0.5 to 0.85 from the spectra alone, 0.2 to 0.5 two
  windows apart. With the covariance between windows carried through, the mean of the eight windows is
  **0.77 ± 0.04** for the maps without penalty with the simple weights (one over the variance of each window), and
  0.74 ± 0.04 with the generalised least squares weights, which are partly negative. With the response set to
  zero beyond about z0 + 1: 0.78 ± 0.03 and 0.76 ± 0.03. The first version of this report quoted
  0.773 ± 0.013 ± 0.035 with independent windows; the error of the spectra was too small by a factor of two.
- **The windows agree within their errors** (χ² of one common value 10.4 and 10.6 for 8 windows, with their
  covariance), but not at
  random: 0.4 and 0.5 are low (0.65 to 0.68), 0.7 and 0.8 high (0.84 to 0.89).
- **The response is as large an error as the spectra.** From z0 = 0.6 the uncertainty of the response is equal to
  or larger than the error of the fit in a window, and in the mean the two parts are equal (0.025 and 0.027).
  From z0 = 0.4 its largest part is α. If the response is set to zero beyond about z0 + 1, the response part of
  the mean falls to 0.016 and the mean moves by less than 0.01 with the simple weights.
- **Lensing is detected in every window from 0.3**, at 5 to 21σ with ACT and 8 to 27σ with Planck on the linear
  bands alone (maps without penalty; 3σ and 6σ at z0 = 0.2). ACT and Planck agree.
- **The maps against each other.** Neighbouring windows have the cross-spectrum predicted from their auto-spectra
  and responses within 0 to 11%, once the white part of the auto-spectra is given the same overlap. That white
  part is therefore not instrument noise: it is correlated between neighbouring maps as strongly as the signal.
  Windows 0.5 or more apart are uncorrelated (|r| ≤ 0.07 at ℓ < 200), so there is no common additive systematic
  above a few per cent of the power. The penalised maps 0.3 to 0.4 apart are less correlated than their
  responses predict, and anti-correlated at high ℓ.
- **An open inconsistency in the normalisation.** The signal in the auto-spectrum is 1.2 to 1.5 times the square
  of the response measured against DESI with the LRG and BGS scale f = 0.85 (0.87 to 1.06 times for f = 1; z0 from
  0.3), and 1.3 to 1.4 times at z0 = 0.9 and 1.0, where the normalisation comes from quasars and no f applies. σ_8 from the
  lensing cross-spectrum with the DESI normalisation is correspondingly 10 to 20% higher than the numbers above.
- **Systematics templates.** The noise level of the block (`rms`) is the template the maps follow most
  (correlation 0.03 to 0.12); the deprojection removes 0.02 to 2.9% of the variance of a map, changes the
  auto-spectra by at most 8% (z0 = 0.1; under 3% from z0 = 0.4) and the lensing cross-spectra by less than half
  an error bar per band.
- **Convergence of the maps used** (asked by the user). At 300 steps they are within about 0.5% of their score
  (1.4% at z0 = 0.1) but not converged: the 120 further steps added 0.002 to 0.007 (0.013 at 0.1, nothing at 1.0)
  and seven of the ten unpenalised continuations had their best step at the last step. Not rerun.

## Results

### σ_8 per window

![sigma8](figures/s8_05_sigma8.png)

Data set: ACT and, outside the ACT mask, Planck. Errors: fit, then response. "Zero beyond z0 + 1": the second
variant of the response. Last two columns: maps without penalty, total errors.

| z0 | bands to ℓ | S/N of C^κm, ACT, Planck | no penalty | penalty λ = 3 | no penalty, zero beyond z0 + 1 | penalty, zero beyond z0 + 1 | ACT alone | Planck alone |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 45 | 0.4, 1.6 | 0.68 ± 0.43 ± 0.12 | 0.74 ± 0.43 ± 0.12 | 0.72 ± 0.45 ± 0.12 | 0.76 ± 0.45 ± 0.12 | 0.31 ± 0.74 | 0.71 ± 0.45 |
| 0.2 | 77 | 3.1, 6.1 | 0.82 ± 0.14 ± 0.06 | 0.83 ± 0.14 ± 0.06 | 0.86 ± 0.15 ± 0.06 | 0.86 ± 0.15 ± 0.06 | 0.69 ± 0.23 | 0.96 ± 0.17 |
| 0.3 | 109 | 5.1, 8.3 | 0.77 ± 0.09 ± 0.05 | 0.77 ± 0.09 ± 0.05 | 0.77 ± 0.09 ± 0.04 | 0.77 ± 0.09 ± 0.04 | 0.70 ± 0.15 | 0.80 ± 0.11 |
| 0.4 | 159 | 7.2, 10.6 | 0.67 ± 0.06 ± 0.05 | 0.65 ± 0.06 ± 0.05 | 0.67 ± 0.06 ± 0.03 | 0.64 ± 0.06 ± 0.03 | 0.64 ± 0.10 | 0.71 ± 0.08 |
| 0.5 | 184 | 7.6, 12.6 | 0.68 ± 0.05 ± 0.04 | 0.66 ± 0.06 ± 0.05 | 0.66 ± 0.05 ± 0.02 | 0.64 ± 0.06 ± 0.03 | 0.57 ± 0.08 | 0.70 ± 0.07 |
| 0.6 | 209 | 9.8, 15.7 | 0.75 ± 0.04 ± 0.05 | 0.76 ± 0.05 ± 0.06 | 0.75 ± 0.04 ± 0.03 | 0.75 ± 0.05 ± 0.04 | 0.66 ± 0.08 | 0.78 ± 0.07 |
| 0.7 | 259 | 14.9, 19.5 | 0.86 ± 0.04 ± 0.06 | 0.89 ± 0.05 ± 0.07 | 0.84 ± 0.04 ± 0.03 | 0.86 ± 0.05 ± 0.04 | 0.86 ± 0.08 | 0.86 ± 0.07 |
| 0.8 | 284 | 18.0, 22.1 | 0.84 ± 0.03 ± 0.05 | 0.88 ± 0.04 ± 0.06 | 0.82 ± 0.03 ± 0.03 | 0.84 ± 0.04 ± 0.04 | 0.89 ± 0.07 | 0.84 ± 0.06 |
| 0.9 | 309 | 20.3, 25.7 | 0.80 ± 0.03 ± 0.04 | 0.83 ± 0.04 ± 0.05 | 0.81 ± 0.03 ± 0.02 | 0.82 ± 0.04 ± 0.03 | 0.85 ± 0.06 | 0.82 ± 0.05 |
| 1.0 | 309 | 21.5, 27.4 | 0.76 ± 0.02 ± 0.03 | 0.77 ± 0.03 ± 0.04 | 0.78 ± 0.02 ± 0.02 | 0.78 ± 0.03 ± 0.03 | 0.80 ± 0.05 | 0.77 ± 0.04 |

**The windows together, with their covariance** (added 2026-12-01 on the user's request). The spectra file now
holds the Gaussian covariance between different windows (auto with auto, lensing cross with lensing cross,
lensing cross with auto). Every realisation draws the spectra of all windows together from it, and the responses
of all maps together as before, and refits every window; the covariance matrix of σ_8 comes from 400 such
realisations (200 for the last two rows). Checks: the scatter per window from the spectra alone reproduces the
analytic error of the fit, and the total scatter reproduces the quadrature sum, in every window.

![corr](figures/s8_09_corr.png)

- Correlation of σ_8 between neighbouring windows: 0.47 to 0.84 from the spectra alone (0.39 to 0.81 with
  penalty), 0.62 to 0.87 with the response. Two windows apart: 0.2 to 0.5 and 0.4 to 0.65. Three apart: 0.05 to
  0.3 and 0.4 to 0.5. The response adds a common part (α moves all windows together).
- χ² of one common value with the full matrix: 10.4 (no penalty) and 10.6 (penalty) for 8 windows.

Mean over z0 = 0.3 to 1.0, ACT and Planck outside ACT. "Simple weights": one over the total variance of each
window, with the error from the full matrix. "Least squares": weights from the inverse matrix; in brackets the
parts from the spectra and from the response, then χ².

| | no penalty, simple weights | no penalty, least squares | penalty, simple weights | penalty, least squares |
|---|---|---|---|---|
| broad component free | 0.773 ± 0.044 | 0.739 ± 0.036 (0.025, 0.027); 10.4 | 0.778 ± 0.053 | 0.761 ± 0.048 (0.027, 0.037); 10.6 |
| zero beyond z0 + 1 | 0.778 ± 0.031 | 0.760 ± 0.028 (0.023, 0.016); 12.0 | 0.772 ± 0.038 | 0.765 ± 0.036 (0.026, 0.022); 11.8 |
| k_max = 0.25 h/Mpc | 0.795 ± 0.051 | 0.741 ± 0.037 (0.019, 0.032); 8.1 | 0.807 ± 0.060 | 0.723 ± 0.046 (0.026, 0.044); 10.1 |
| N free | 0.773 ± 0.046 | 0.727 ± 0.037 (0.026, 0.029); 8.8 | 0.779 ± 0.055 | 0.751 ± 0.049 (0.028, 0.039); 8.9 |

- The least squares mean is 0.02 to 0.03 below the simple one because its weights are partly negative (for the
  maps without penalty: +1.15 on z0 = 1.0, −0.52 on 0.9, +0.46 on 0.8, −0.33 on 0.7). This is what a least
  squares mean does with strongly correlated values, and it leans on the off-diagonal elements of a matrix
  estimated from 400 realisations: between two nearly identical fits (N bounded and N free, whose simple
  means agree to 0.001) it differs by 0.012. The simple weights are the safer number; its error is right because it uses the full matrix.
- Against the first version: the error of the mean from the spectra alone doubles (0.013 → 0.025), as it must
  with these correlations.

Details of the fits, maps without penalty (the penalised maps differ little; all numbers in `data/sigma8*.json`):

| z0 | χ² / data | response error: noise, α, scale | the same, zero beyond z0 + 1 | σ_8, k_max = 0.25 | σ_8, N free | N / auto-spectrum at ℓ > 900 | n_eff at b = 1, per deg² (no penalty, penalty) | auto signal / DESI normalisation | σ_8, second route |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0 / 3 | 0.105, 0.024, 0.009 | 0.115, 0.003, 0.005 | 0.63 ± 0.32 | — | 0.50 | 233, 207 | 1.88 | 0.93 ± 0.92 |
| 0.2 | 6 / 9 | 0.056, 0.034, 0.009 | 0.051, 0.007, 0.007 | 0.87 ± 0.13 | 0.77 ± 0.15 | 0.48 | 819, 789 | 1.55 | 1.04 ± 0.23 |
| 0.3 | 13 / 15 | 0.042, 0.038, 0.011 | 0.036, 0.013, 0.005 | 0.75 ± 0.09 | 0.72 ± 0.10 | 0.39 | 1488, 1402 | 1.33 | 0.91 ± 0.17 |
| 0.4 | 22 / 21 | 0.026, 0.040, 0.019 | 0.026, 0.015, 0.017 | 0.70 ± 0.07 | 0.69 ± 0.08 | 0.69 | 1032, 835 | 1.21 | 0.74 ± 0.11 |
| 0.5 | 24 / 24 | 0.024, 0.038, 0.015 | 0.018, 0.015, 0.010 | 0.74 ± 0.07 | 0.68 ± 0.07 | 0.48 | 1583, 1005 | 1.39 | 0.80 ± 0.11 |
| 0.6 | 23 / 27 | 0.032, 0.042, 0.017 | 0.028, 0.016, 0.007 | 0.81 ± 0.07 | 0.76 ± 0.06 | 0.55 | 1492, 920 | 1.41 | 0.90 ± 0.13 |
| 0.7 | 39 / 33 | 0.034, 0.048, 0.019 | 0.026, 0.019, 0.007 | 0.87 ± 0.07 | 0.86 ± 0.07 | 0.67 | 1185, 564 | 1.45 | 1.03 ± 0.15 |
| 0.8 | 37 / 36 | 0.031, 0.042, 0.005 | 0.024, 0.017, 0.007 | 0.85 ± 0.06 | 0.85 ± 0.06 | 0.72 | 1693, 658 | 1.45 | 1.02 ± 0.12 |
| 0.9 | 29 / 39 | 0.026, 0.033, 0.003 | 0.020, 0.013, 0.007 | 0.82 ± 0.05 | 0.80 ± 0.05 | 0.63 | 3829, 1435 | 1.40 | 0.95 ± 0.09 |
| 1.0 | 34 / 39 | 0.018, 0.024, 0.005 | 0.015, 0.009, 0.004 | 0.77 ± 0.04 | 0.76 ± 0.04 | 0.64 | 6146, 2019 | 1.32 | 0.88 ± 0.06 |

- **The fits are acceptable**: χ² is at most 41 for 39 data, except at z0 = 0.7 (39 for 33).
- **ACT against Planck.** The two agree in every window; ACT is lower at z0 = 0.4 to 0.6 (0.57 to 0.67 against
  0.70 to 0.78) and higher at 0.8 to 0.9. The χ² of one common value over the windows is 16 for ACT alone and 4.5
  for Planck alone (8 windows). The errors of the lensing cross-spectra from the simulations are 0.97 of the
  Gaussian ones on average.
- **Transfer function of the lensing maps** at ℓ < 320: 1.006 for ACT, 0.955 for Planck on its whole overlap,
  0.979 for Planck outside ACT (errors 0.004 to 0.007 per band).
- **Scales.** With k_max = 0.25 h/Mpc the mean rises by 0.02 to 0.03 and the windows 0.5 and 0.6 by 0.06 to
  0.08. The non-linear matter power is scaled with σ_8² there, which is not right, so this is a check of
  stability and not a better number.
- **Noise.** With N free the values move by less than 0.01 from z0 = 0.5, by +0.01 at 0.4 and by −0.05 at 0.2
  and 0.3, where the free fit puts N below zero. The fitted N is 0.4 to 0.75 of the auto-spectrum at ℓ > 900.
  As a density at b = 1 this is 800 to 6,100 objects per deg² without penalty and 560 to 2,000 with it
  (z0 from 0.2).
- **Budget of the response error.** α dominates (0.02 to 0.05), then the noise of the grid measurement (0.02 to
  0.04), then the scale of the LRG and BGS windows (below 0.02 without penalty, up to 0.04 with it at 0.6 to
  0.7). Without a far tail the part of α halves.

### Spectra and fits

![auto](figures/s8_02_auto_lam3ft_s0.png)

Penalised maps; `figures/s8_02_auto_lam0ft_s0.png` for the others. The signal model, fitted on the grey bands
only, falls below the measurement at high ℓ in every window: the flat part is not all white noise, or the
non-linear model is too low (most likely both; see the cross-spectra below).

![lensing](figures/s8_03_lensing_lam3ft_s0.png)

Penalised maps; `figures/s8_03_lensing_lam0ft_s0.png` for the others. The fits made on the grey bands describe
the cross-spectra out to ℓ = 600.

![response](figures/s8_01_response_lam3ft_s0.png)

The response model through the grid of DESI windows (`figures/s8_01_response_lam0ft_s0.png` for the maps without
penalty). χ² is 9 to 40 for 21 or 22 degrees of freedom; the largest are z0 = 0.7, 0.9 and 1.0.

### The maps against each other

![cross](figures/s8_04_cross_lam3ft_s0.png)

All 45 pairs of the penalised maps (`figures/s8_04_cross_lam0ft_s0.png` for the others). Blue: the prediction
√(p2_i p2_j) ∫ r_i r_j w_ℓ from the two auto-spectrum fits and the two responses. Orange: with
O_ij √(N_i N_j) added, O_ij the overlap of the two responses.

![crossamp](figures/s8_06_crossamp.png)

Amplitude of the measurement in units of the prediction on the linear bands of the lower window.

- **How to read the two lines** (user, 2026-12-01): blue has the white parts of the two auto-spectra
  uncorrelated, orange fully shared with the overlap of the responses. Instrument noise belongs to the first,
  shot noise of common galaxies to the second, so the truth lies between, and so do the measurements. The
  comparison therefore supports the overlaps of the responses.
- **Neighbours (0.1 apart).** Signal only: 0.91 to 1.08 up to the pair 0.6 × 0.7, 1.16 to 1.25 above. With the white parts
  at the same overlap: 0.89 to 1.05 everywhere, and the orange line follows the measurement to ℓ = 1100. So
  the flat part of the auto-spectra behaves like the shot noise of galaxies that both maps see, not like noise of
  the instrument, which would not know about redshift.
- **The same in correlation coefficients:** neighbouring penalised maps correlate at 0.58 to 0.79 at ℓ < 200 and
  at 0.47 to 0.69 at ℓ > 800 (without penalty: 0.60 to 0.88 and 0.48 to 0.79).
- **0.2 to 0.4 apart, without penalty:** 0.7 to 1.1 of the prediction where it can be tested, rising with
  redshift (0.72 ± 0.06 for 0.3 × 0.5, 0.97 ± 0.03 for 0.5 × 0.7, 1.17 ± 0.02 for 0.7 × 0.9).
- **0.2 to 0.4 apart, with penalty:** lower, 0.5 to 0.9 of the prediction for pairs 0.3 apart
  (0.56 ± 0.11 for 0.5 × 0.8), and the cross-spectra of pairs such as 0.6 × 0.9 and 0.7 × 1.0 turn negative
  above ℓ = 300. The penalty decorrelates the maps beyond what their responses on linear scales say.
- **Far pairs** are consistent with zero and with the small predictions. No pair 0.5 or more apart has a
  correlation above 0.07 at ℓ < 200.
- The two maps of a window correlate at 0.94 to 1.00 with each other at ℓ < 200.

### The two normalisations of the response

![routes](figures/s8_08_routes.png)

The grid data give the response in the units of the map, R = √A b r, because the DESI biases behind them were
fitted in the fiducial cosmology. So p2 = b² A is known without the auto-spectrum, and σ_8 follows from the
lensing cross-spectrum alone (open squares, last column of the second table). This route needs no N, but it
scales as 1 / f.

- With f = 0.85 the auto-spectrum holds 1.2 to 1.5 times the signal that the response against DESI implies, and
  the second route gives σ_8 = 0.74 to 1.03 (z0 = 0.3 to 1.0), on average 0.90.
- With f = 1 the two normalisations agree at z0 = 0.3 to 0.8 (ratio 0.87 to 1.05) and the two routes give the
  same σ_8.
- At z0 = 0.9 and 1.0 the peak of the response is measured with quasars, f does not enter, and the ratio is still
  1.3 to 1.4.
- Two readings, which these data do not separate: (a) the LRG and BGS windows are not overestimates (f = 1) and
  the quasar windows give a response about 15% too low; (b) f is about 0.85 and the auto-spectra hold 40% more
  large-scale power than the maps' response to matter explains, in which case the σ_8 of the first route is
  about 18% too low. Reading (a) leaves σ_8 near 0.78; reading (b) puts it near 0.90.

### Checks on the normalisation (added 2026-12-01 after discussion with the user)

The comparison above does not involve σ_8. With R_est = √A R_true (the DESI biases are fiducial), ∫ R_est² w_fid is
the clustering part of the map's auto-spectrum whatever A is: the test is C^mm(signal) = (C^mg)² / C^gg(signal),
that is, whether the map without its white noise and the galaxies without their shot noise are fully correlated.
The estimator of the response assumes C^mg = b_m b_g P with no noise term; a shot noise shared by the map and the
galaxies (the map sees the galaxies themselves) adds to C^mg and raises the response. The factor f stood for
that.

**Correction.** At z0 = 0.9 the peak of the response sits on LRG windows (0.7, 0.8) and quasar windows (0.9, 1.0),
so f does enter there, contrary to the text above. Auto signal over (response against DESI)², recomputed with
f = 1, without / with penalty: 0.96 / 0.96 (z0 = 0.3), 0.87 / 0.89, 1.00 / 1.02, 1.02 / 1.05, 1.05 / 1.06, 1.09 / 1.09
(0.8), 1.15 / 1.19 (0.9), 1.23 / 1.39 (1.0). The ratio grows as quasars take over the normalisation.

**Where the LRG excess is.** The response on the grid windows at z = 0.9 and 1.0, where LRGs and quasars both
exist (training area, k < 0.15 h/Mpc, maps without penalty, in units of the quasar estimate with its own
noise-subtracted auto-spectrum):

| estimate | z = 0.9 | z = 1.0 |
|---|---|---|
| quasars through the LRG × quasar cross-spectrum (no shot noise anywhere; the same for every map) | 1.03 ± 0.08 | 1.07 ± 0.07 |
| LRG, own auto-spectrum: map z0 = 1.0 | 1.06 ± 0.08 | 1.25 ± 0.09 |
| LRG, own auto-spectrum: map z0 = 0.9 | 1.19 ± 0.09 | 1.47 ± 0.11 |
| LRG, own auto-spectrum: map z0 = 0.8 | 1.27 ± 0.11 | 1.81 ± 0.22 |
| LRG through the LRG × quasar cross-spectrum: map z0 = 0.9 | 1.14 ± 0.09 | 1.46 ± 0.12 |

- The quasar normalisation does not depend on the shot-noise subtraction of the quasars (3 to 7% ± 8%).
- The LRG excess is in the cross-spectrum of the map with the LRGs, not in the LRG auto-spectrum: it is the same
  whether the LRG auto-spectrum or the LRG × quasar cross-spectrum is the denominator.
- It depends on the map and is largest where the response of the map is small (the wing of the z0 = 0.8 map),
  and larger at z = 1.0, where the LRG shot noise is larger: an additive term, as a shared shot noise would give.

**How much of the auto-spectrum could be white noise.** If N is set to the whole plateau at ℓ > 900 (its upper
limit), p2 falls by 3 to 11% and σ_8 rises by 0.01 to 0.03 per window. At z0 = 1.0 the auto signal is then still
1.1 to 1.24 times the quasar-normalised response squared.

**Reading.** The quasar normalisation holds, the LRG (and presumably BGS) windows are raised by a noise term
shared with the map, and the auto-spectra then hold more large-scale power than the response to matter explains
(by 10 to 40% at z0 = 1.0; below z = 0.9 the size is not known because only LRG and BGS windows exist). If so, σ_8
from the first route is low by half that. Not done: the white term of C^mg measured from its dependence on ℓ in
place of f (the band-resolved sums are in the `xkernel_<ztag>.npz` files on scratch).

### Shared shot noise measured band by band (added 2026-12-01)

In place of the factor f: per map and grid window the cross-spectrum is fitted over the bands as clustering plus
the shot noise of the window, c_b = β × clustering_b + γ Q_b (`python -m spherexpump.nn.xkernel --bands`,
`scripts/selfterm_table.py`; files and full tables in `data/bands/`). Two templates for the clustering of the
window: its own noise-subtracted auto-spectrum, and a theory shape (Limber, non-linear matter power) with the
amplitude fitted to that auto-spectrum. The first is too noisy for the quasars (their shot noise is 5 times
their clustering at k < 0.15 h/Mpc), which biases β low; the second does not describe the LRG auto-spectra well
at high k. Below: the factor by which the response on a window changes against the estimate used so far, and in
brackets the share of the shared shot noise in the cross-spectrum at k < 0.15 h/Mpc. Maps without penalty,
windows at the peak, k_max = 0.2 → 0.4 h/Mpc.

| window | own auto-spectrum as template | theory shape as template |
|---|---|---|
| BGS, z = 0.3 (map 0.3) | 0.95 → 0.96 ± 0.02 | 1.01 → 1.03 ± 0.05 (+1 to +2%) |
| LRG, z = 0.5 (map 0.5) | 0.93 → 0.91 ± 0.03 | 0.89 → 0.82 ± 0.05 (+10%) |
| LRG, z = 0.7 (map 0.7) | 0.90 → 0.92 ± 0.02 | 0.80 → 0.85 ± 0.03 (+16 → +11%) |
| LRG, z = 0.8 (map 0.8) | 0.87 → 0.94 ± 0.02 | 0.78 → 0.88 ± 0.03 (+18 → +11%) |
| LRG, z = 1.0 (map 1.0) | 0.86 → 0.90 ± 0.03 | 0.81 → 0.82 ± 0.03 (+18 → +14%) |
| quasars, z = 0.9 (map 0.9) | (0.70 → 0.83 ± 0.12, biased) | 1.02 → 1.03 ± 0.06 (+5%) |
| quasars, z = 1.0 (map 1.0) | (0.78 → 0.77 ± 0.08, biased) | 0.85 → 0.94 ± 0.05 (+15 → +10%) |
| quasars, z = 1.1 (map 1.0) | (0.83 → 0.80 ± 0.11, biased) | 0.83 → 0.89 ± 0.06 (+17 → +11%) |

- **LRG windows:** the shared shot noise is 10 to 20% of the cross-spectrum on linear scales, and the response on
  them is 0.8 to 0.94 of the earlier estimate, depending on the template and on k_max. The assumed f = 0.85
  (0.7 to 1.0) was in the right range. BGS: 0.92 to 1.03.
- **Quasar windows:** not zero either (user: SPHEREx sees quasars). With the theory template the shared part is
  +3 to +17% of the cross-spectrum (single errors 5 to 8%) and the response 0.85 to 1.05 of the earlier estimate.
- **LRG against quasars at the same redshift:** with these factors the LRG excess of the table above shrinks
  from 1.06 to 1.47 to about 1.0 to 1.25 (errors 0.1): most of the difference is shared shot noise.
- **The factors drift with k_max** (LRG at z = 0.8: 0.78 at 0.2, 0.88 at 0.4 h/Mpc), so the map does not follow
  the scale dependence of either template exactly. They are good to about 0.05.
- **Consequence for the auto-spectra.** The response against DESI goes down on all tracers, so the signal of the
  auto-spectra is now 1.2 to 1.6 times its square in every window from z0 = 0.3, not only at z0 = 1.0: the maps,
  without their white part, correlate with the DESI tracers at about 0.8 to 0.9 in amplitude. What the rest is,
  is open (large-scale noise of the SPHEREx data passed through networks of neighbouring windows would have the
  same overlap as the signal and would not show between far windows).

### Systematics templates

![templates](figures/s8_07_templates.png)

- Correlation of the maps with the templates before deprojection, rms over the bands with ℓ < 320: `rms` 0.03 to
  0.12 (largest at low redshift), `nhits` and `valid` up to 0.08 to 0.09 at z0 = 1.0, the others below 0.06.
- Variance removed from a map: 2.9% at z0 = 0.1, 0.9% at 0.4, 0.02 to 0.4% from 0.5.
- Auto-spectrum without / with deprojection at ℓ < 320: up to 1.08 at z0 = 0.1, up to 1.03 from 0.4, 1.00 at
  0.9. The bias of the deprojection is below 0.2%.
- Lensing cross-spectra: rms change of 0.03 to 0.45 error bars per band.

## Limits

- Training and validation areas only (9,086 deg²; ACT overlap 3,019 deg²). Not the whole sky, not the test area.
- The response is measured on the training area with DESI and applied to the training and validation areas.
- Gaussian covariances, also between windows; the covariance of σ_8 between windows is estimated from 400 realisations.
- The amplitude is fitted as σ_8² times the fiducial non-linear power. At k < 0.15 h/Mpc this is close; at 0.25
  it is not.
- N is held between zero and the high-ℓ plateau; the cross-spectra show that the plateau is largely correlated
  between maps, so "white noise" is a description and not an identification.
- z0 = 0.1 and 0.2 have 1 and 3 bands below k = 0.15 h/Mpc; Limber and the linear regime both fail first there.
- The magnification of a map's own sources is part of r(z) by construction; the magnification of the quasars is
  taken out with one α.
- One seed per map; maps not fully converged (see the summary).

## What was done

**Spectra** (`spherexpump/nn/spectra.py`, `scripts/nn_spectra.sh`, job 62363840, one CPU node, 15 minutes). NaMaster
3.0 on the maps averaged to NSIDE 1024, band-limited to ℓ ≤ 1535, 33 bands from ℓ = 30 (width 16 below ℓ = 110,
25 to ℓ = 310, 50 to ℓ = 1110). The mask of a map is the fraction of valid training and validation blocks in
the pixel, without apodisation. Measured:

- the auto-spectrum of every map and the cross-spectrum of every pair of maps of a run (45 pairs per run);
- the cross-spectrum of every map with the lensing convergence of ACT DR6 (3,019 deg² inside its mask), of Planck
  PR4 (8,670 deg²), and of Planck outside the ACT mask (5,812 deg², independent of the ACT measurement);
- for each lensing configuration the transfer function of the reconstruction from 200 simulation pairs with the
  mask of the analysis; the cross-spectra are divided by it;
- Gaussian covariances from NaMaster with the measured spectra: auto-spectra, cross-spectra of pairs, lensing
  cross-spectra, and lensing cross against auto.

**Templates projected out of every map** (NaMaster deprojection, each template standardised inside the mask): the
mean number of SPHEREx exposures (`nhits`), the rms of the noise-scaled spectra of the block (`rms`), the fraction
of channel-pixels with data (`valid`), log stellar density from Gaia (`stars`), SFD E(B−V) (`ebv`), and
1 / |sin(ecliptic latitude)| as a proxy for zodiacal light (`zodi`). The fraction of flagged pixels is zero
everywhere in this set (the cache was made without the pipeline flags) and was left out. The bias of the
deprojection is removed for the auto-spectra and the lensing cross-spectra, not for the cross-spectra of pairs.

**Response model** (`spherexpump/nn/sigma8.py`). Per map, r(z) = a Gaussian core with free centre and width plus
broad Gaussians of width 0.25 centred 0.5 below and 0.4, 0.8, 1.3 and 2.0 above z0, with free amplitudes of
either sign. It is fitted through the grid of DESI windows (BGS to z = 0.4, LRG 0.5 to 0.8, quasars from 0.9;
training area, k < 0.15 h/Mpc), so the averaging over the windows and the magnification of the quasars
(α = −1.43 ± 0.36) are part of the fit. The LRG and BGS windows are upper limits; the true response is taken to
be f times the measured one, f = 0.85 centrally.

**Fit per map.** Limber, non-linear matter power of the fiducial cosmology (σ_8 = 0.8138):

    C^{κm}_ℓ = p1 ∫ dz r W_cmb w_ℓ        C^{mm}_ℓ = p2 ∫ dz r² w_ℓ + N        ∫ r dz = 1

with p1 = b A, p2 = b² A and A = (σ_8 / 0.8138)². The three numbers enter linearly; the fit is a generalised least
squares over the bands with ℓ ≤ k_max χ(z0), k_max = 0.15 h/Mpc, through the band-power windows, with the
covariance between the lensing cross-spectra and the auto-spectrum. σ_8 = 0.8138 p1 / √p2.

**Uncertainty of the response.** 200 joint realisations of all maps: the grid data moved by their jackknife
covariance (the same combination of cells for all maps), α drawn from −1.43 ± 0.36, and the scale f of the LRG
and of the BGS windows drawn uniformly from 0.7 to 1.0. Each is fitted again; the scatter of σ_8 is σ_nz and
σ_total² = σ_fit² + σ_nz². One ingredient at a time gives the budget.

**Choices I made where the plan left a question open** (all can be switched):

1. *Noise of the auto-spectrum.* The plan has N free. With 1 to 8 linear bands it is not determined (z0 = 0.3:
   N = −5 ± 3 × 10⁻⁹ against 2.4 × 10⁻⁹ of total power at ℓ = 1000). N is therefore kept between zero and the
   measured auto-spectrum at ℓ > 900, where the spectrum is flat (as a Gaussian prior with the mean and rms of
   that range). `--nprior 0` gives the free fit.
2. *Far tail of the response* (question 1 of the plan). Both variants are run: the broad component free at all
   redshifts, and no broad component beyond about z0 + 1 (`--cut 1`).
3. *Scale of the LRG and BGS windows* (question 2): 0.7 to 1.0, as proposed in the plan.
4. *Which map per window* (question 3): both are carried through.

## Where things are

| what | where |
|---|---|
| spectra, windows, covariances | `data/spectra_prodw.npz` (from `$PSCRATCH/spherex_ls/nn/prodw/runs/spectra/`) |
| fits | `data/sigma8.json`, `sigma8.npz` (broad component free), `sigma8_cut.*` (zero beyond z0 + 1), `sigma8_k25*` (k_max = 0.25 h/Mpc), `sigma8_nfree.*` (N free) |
| response grid | `reports/nn_prod/data/xkern/` |
| code | `spherexpump/nn/spectra.py`, `spherexpump/nn/sigma8.py`, `scripts/nn_spectra.sh`, `scripts/make_sigma8_plots.py` |

To remake everything locally from the spectra file:

    D=reports/nn_sigma8/data; X=reports/nn_prod/data/xkern
    python -m spherexpump.nn.sigma8 $D/spectra_prodw.npz $X $D
    python -m spherexpump.nn.sigma8 $D/spectra_prodw.npz $X $D --cut 1 --tag _cut
    python -m spherexpump.nn.sigma8 $D/spectra_prodw.npz $X $D --kmax 0.25 --tag _k25
    python -m spherexpump.nn.sigma8 $D/spectra_prodw.npz $X $D --nprior 0 --tag _nfree
    python scripts/make_sigma8_plots.py $D/spectra_prodw.npz $D reports/nn_sigma8/figures "" _cut

## For the paper (2026-12-03): two parameters, the broad windows, the maps against their targets

Penalised maps (`lam3ft_s0`) unless said otherwise. Figures: `Paper/figures/` (scripts in `scripts/paper/`).

**Omega_m and sigma_8 from the windows 0.3 to 1.0 together** (`spherexpump/nn/s8om.py`; whole sky, ACT + Planck
outside ACT, k < 0.15 h/Mpc, b and N free per window, measurement covariance between windows, kernel uncertainty
from 300 joint realisations added as a covariance of the model; Omega_m through omega_c at fixed h, omega_b, n_s):

    python -m spherexpump.nn.s8om reports/nn_sigma8/data/spectra_prod_sky.npz reports/nn_sigma8/data/xkern_all \
        reports/nn_sigma8/data/s8om --nreal 300 --om 0.27 0.40 0.005 --s8 0.62 1.02 0.0125 --tag _sky

| normalisation | covariance | sigma_8 | Omega_m | chi2 / dof |
|---|---|---|---|---|
| auto-spectrum | measurement only | 0.762 (0.746 to 0.780) | 0.321 (0.313 to 0.329) | 292.4 / 216 |
| auto-spectrum | with the kernel | 0.781 (0.752 to 0.819) | 0.321 (0.314 to 0.328) | 261.6 / 216 |
| kernel against DESI | measurement only | 0.899 (0.879 to 0.918) | 0.325 (0.312 to 0.338) | 205.5 / 154 |
| kernel against DESI | with the kernel | 0.841 (0.791 to 0.892) | 0.331 (0.314 to 0.349) | 167.6 / 154 |

Intervals: profile chi2 + 1. The fiducial point (0.313, 0.814) is 1.5 and 1.4 above the minimum of the two fits
with the kernel. The Omega_m constraint is the shape of the auto-spectra at fixed h, omega_b and n_s; given the
excess of large-scale power below it carries no weight. Without penalty: 0.760 and 0.791 with the kernel.

**The three broad windows against lensing** (`spectra_prodh_sky.npz`, `spectra_prodh_skyout.npz`;
`scripts/paper/fig_lensing.py`): sqrt(chi2 of zero - bands) on the bands with l <= 0.15 h/Mpc x chi(z0), ACT +
Planck outside ACT: 66.4, 43.8, 10.9 for z0 = 1.5, 2.0, 2.5 (ACT alone 46.3, 30.3, 7.3; Planck alone 58.1, 39.7,
9.7); outside the DESI footprint 48.3, 31.9, 5.3. For the ten narrow windows: 2.4, 9.3, 13.5, 18.2, 22.4, 26.5,
31.0, 36.0, 39.9, 40.1. No fit is made for the broad windows (decision of the user).

**The maps against their own DESI targets** (`spectra.py --area all --target 1`, job 62490958, 50 simulations;
`scripts/paper/fig_rho.py`). Weighted means over the bands with k < 0.15 h/Mpc, DESI overlap:

| z0 | kernel overlap O | C_mt / (O sqrt((C_mm - N) C_tt)), N fitted (N = 0, N = plateau) | C_tt / unit-bias prediction | target x lensing / unit-bias prediction | sigma_8 from the target alone |
|---|---|---|---|---|---|
| 0.1 | 0.924 | 0.999 (0.988, 1.011) | 1.59 +- 0.14 | 1.32 +- 0.92 | 0.85 +- 0.59 |
| 0.2 | 0.999 | 0.996 (0.986, 1.009) | 1.34 +- 0.06 | 1.60 +- 0.27 | 1.13 +- 0.19 |
| 0.3 | 0.999 | 1.000 (0.989, 1.024) | 1.19 +- 0.04 | 1.21 +- 0.15 | 0.90 +- 0.11 |
| 0.4 | 0.999 | 1.026 (0.991, 1.045) | 1.33 +- 0.03 | 1.05 +- 0.13 | 0.74 +- 0.09 |
| 0.5 | 0.997 | 1.033 (1.002, 1.088) | 1.35 +- 0.03 | 1.01 +- 0.11 | 0.71 +- 0.08 |
| 0.6 | 0.996 | 1.055 (1.011, 1.103) | 1.25 +- 0.02 | 0.97 +- 0.07 | 0.71 +- 0.05 |
| 0.7 | 0.993 | 1.074 (1.005, 1.112) | 1.22 +- 0.01 | 1.03 +- 0.06 | 0.76 +- 0.04 |
| 0.8 | 0.998 | 1.062 (0.987, 1.104) | 1.14 +- 0.01 | 1.04 +- 0.05 | 0.79 +- 0.04 |
| 0.9 | 0.998 | 1.047 (0.969, 1.117) | 1.06 +- 0.01 | 1.02 +- 0.05 | 0.81 +- 0.04 |
| 1.0 | 0.984 | 1.022 (0.910, 1.099) | 1.01 +- 0.01 | 0.98 +- 0.05 | 0.80 +- 0.04 |

Reading: (1) on large scales the map is its target up to a constant, there is no loss of cross-correlation;
(2) the auto-spectrum of the target, which by construction has unit bias with the biases of `desi_bias.json`, has
20 to 35% more power than predicted at z0 = 0.3 to 0.7 (1.4 to 1.7 times in the lowest band, l = 30 to 45, in
every window), while its lensing cross-spectrum agrees with unit bias; (3) so the targets alone, without SPHEREx,
give the low sigma_8 of the auto-spectrum route. The cause is not known. Not checked: the estimator of `bias.py`
(mode sums with the noisy random map as mask) against NaMaster on the same narrow slice; large-scale systematics of
the DESI density; the terms between slices in a wide window. Errors here are Gaussian and diagonal in the bands.


### Second pass on the paper figures (2026-12-03, after the user's reading)

**The white part of the target auto-spectrum** (question of the user: the auto-spectrum of the target has a white
part that is not known, so can C_tt / prediction be plotted at all?). `cl_tt` is the raw auto-spectrum minus the
Poisson shot noise of the galaxies, `nvar` = sum of (w u)^2 / R2bar^2 of `target_multi.py`. That is not the whole
white part: the Poisson level is 0.70 to 0.96 of the plateau of the raw target auto-spectrum at l > 900 (the rest
is non-linear clustering or noise above Poisson). Upper bound on what a white term can do: subtract the whole
plateau (`scripts/paper/fig_rho.py`; printed, and no longer drawn: the user had the target auto-spectrum taken out
of the figure on the third pass). Weighted means over the bands with k < 0.15 h/Mpc:

| z0 | Poisson / plateau | Poisson / signal, first and last band | C_tt / prediction, Poisson subtracted | the same, plateau subtracted | sigma_8 from the target alone: Poisson, plateau |
|---|---|---|---|---|---|
| 0.3 | 0.78 | 0.03, 0.12 | 1.19 | 1.16 | 0.90, 0.92 |
| 0.4 | 0.70 | 0.05, 0.22 | 1.33 | 1.23 | 0.74, 0.77 |
| 0.5 | 0.73 | 0.06, 0.35 | 1.35 | 1.21 | 0.71, 0.75 |
| 0.6 | 0.83 | 0.08, 0.44 | 1.25 | 1.15 | 0.71, 0.74 |
| 0.7 | 0.84 | 0.08, 0.49 | 1.22 | 1.11 | 0.76, 0.80 |
| 0.8 | 0.84 | 0.08, 0.57 | 1.14 | 1.04 | 0.79, 0.83 |
| 0.9 | 0.90 | 0.09, 0.78 | 1.06 | 0.97 | 0.81, 0.84 |
| 1.0 | 0.96 | 0.14, 1.23 | 1.01 | 0.93 | 0.80, 0.83 |

So the user's point holds for z0 >= 0.8, where the excess of the target auto-spectrum is within the uncertainty of
its white part. It does not remove the excess at z0 <= 0.7 (1.11 to 1.23 with the largest possible white term), and
the lowest band (l = 30 to 45), 1.4 to 1.7 times the prediction in every window, moves by 0.03 at most.

**A line through the lensing cross-spectra of the three broad windows** (request of the user; a guide, no fit of
sigma_8): the shape int R W_cmb w_l of the measured kernel R (`xkern_h/response_all.json`, linear between the
slices), one free amplitude on the bands with k < 0.15 h/Mpc, ACT + Planck outside ACT: chi2 = 37.0 / 29, 31.6 / 33,
36.1 / 35 for z0 = 1.5, 2.0, 2.5. The amplitude has no meaning (R of `response.py` is not in the units of the map).

**Figure of sigma_8 per window**: only the auto-spectrum normalisation is drawn (decision of the user); the DESI
normalisation stays in the text and in the Omega_m, sigma_8 figure.

**The maps with the templates projected out before the smoothing** (request of the user, to see whether the
gradients of the maps above z = 1 go away). `spectra.py --area sky --clean-maps 256` (jobs 62495448, 62495457): the
least squares of NaMaster on the whole sky used, at NSIDE 1024, six templates (nhits, rms, valid, stars, E(B-V),
zodi); the coefficients agree with those stored by the spectra runs to rounding. Files `clean_256_prod.npz`,
`clean_256_prodh.npz`; figure `Paper/figures/maps_deproj.pdf` (`scripts/paper/fig_maps.py`). Penalised maps:

| z0 | rms at 20 deg FWHM / rms at 1.5 deg: as made, templates out | variance at 1.5 deg taken out |
|---|---|---|
| 0.1 | 0.27, 0.33 | -49% (added) |
| 0.2 to 0.9 | 0.15 to 0.22, 0.15 to 0.22 | -0.3 to +3% |
| 1.0 | 0.24, 0.19 | +4% |
| 1.5 | 0.32, 0.28 | -17% (added) |
| 2.0 | 0.33, 0.33 | -3% (added) |
| 2.5 | 0.34, 0.26 | +7% |

The gradients do not go away. At z0 = 2.5 the bright edge near RA = 300 to 330 deg and the low region at the top of
the northern cap are gone, at z0 = 1.0 and 1.5 the low rim at the top of the northern cap is weaker, and at z0 = 2.0
nothing changes; structure on tens of degrees remains in all three broad windows (the north against the south at
z0 = 1.5 and 2.0). At z0 = 0.1 and 1.5 the projection adds variance on these scales: the coefficients are fixed by
the pixel-level correlation at NSIDE 1024 (6% of the pixel variance at z0 = 0.1) and the templates carry more
large-scale structure than the map. In the paper the maps as made and the maps with the templates projected out
are two figures, one after the other (third pass; rms of the smoothed map after / before the projection: 1.22 at
z0 = 0.1, 1.08 at 1.5, 0.97 at 2.5, 0.98 to 1.01 elsewhere).

**Correlation of the maps with the templates, whole sky, all thirteen windows** (third pass, request of the user:
one average coefficient per window and template; `scripts/paper/fig_templates.py`, figure
`Paper/figures/templates.pdf`). From `template_corr` of `spectra_prod_sky.npz` and `spectra_prodh_sky.npz`:
C^{mT} / sqrt(C^{mm} C^{TT}) per band, pseudo-spectra on the mask of the whole sky used, map as made. Mean over the
thirteen bands with 30 <= l < 310, penalised maps (scatter of this mean for uncorrelated Gaussian fields: 0.006):

| z0 | nhits | rms | valid | stars | ebv | zodi | pixel variance taken out |
|---|---|---|---|---|---|---|---|
| 0.1 | -0.001 | -0.023 | +0.074 | +0.005 | +0.011 | +0.006 | 6.3% |
| 0.2 | +0.006 | +0.154 | -0.044 | +0.013 | +0.025 | +0.001 | 1.3% |
| 0.3 | +0.001 | +0.159 | -0.036 | +0.002 | +0.010 | -0.001 | 2.0% |
| 0.4 | -0.009 | +0.103 | -0.044 | -0.031 | -0.002 | +0.010 | 1.7% |
| 0.5 | -0.004 | +0.092 | -0.046 | -0.015 | +0.014 | +0.007 | 0.4% |
| 0.6 | -0.018 | +0.080 | -0.057 | -0.028 | +0.018 | +0.013 | 0.4% |
| 0.7 | -0.012 | +0.081 | -0.052 | -0.002 | +0.026 | +0.007 | 0.3% |
| 0.8 | -0.002 | +0.031 | -0.003 | +0.011 | +0.015 | +0.002 | 0.05% |
| 0.9 | -0.003 | +0.061 | -0.012 | +0.006 | +0.001 | -0.002 | 0.08% |
| 1.0 | -0.041 | -0.000 | -0.009 | -0.024 | -0.018 | +0.005 | 0.1% |
| 1.5 | +0.014 | -0.017 | +0.046 | +0.011 | +0.009 | +0.008 | 1.0% |
| 2.0 | +0.049 | +0.010 | +0.029 | +0.038 | +0.017 | +0.010 | 0.5% |
| 2.5 | -0.016 | +0.182 | -0.052 | +0.055 | +0.031 | -0.009 | 0.6% |

- Errors (fourth pass): delete-one jackknife over 40 regions of equal area (411 to 901 deg2, k-means of the pixel
  directions) of the same mean coefficient computed from the NSIDE 256 maps and templates (`clean_256_*.npz`,
  healpy pseudo-spectra, map and templates centred again in every jackknife mask); kept in
  `data/template_corr_jk.npz`. The NSIDE 256 coefficients agree with the stored ones to 0.005 rms (largest
  difference 0.02). Errors: 0.005 to 0.037, median 0.008; `nhits`, `stars`, `ebv` 0.005 to 0.011, `rms` 0.008
  to 0.037 (largest at z0 = 2.5), `valid` 0.006 to 0.030, `zodi` 0.006 to 0.020. So the scatter is close to the
  Gaussian 0.006 for the smooth-spectrum templates and several times larger for `rms` and `valid`.
- Significant (mean / error): `rms` 11, 16, 12, 10, 6, 6 at z0 = 0.2 to 0.7, 5 at 0.9 and at 2.5; `valid` 3.4 at
  0.1 and 3.5 to 5.4 at 0.3 to 0.7; `nhits` -5.4 at 1.0 and +5.5 at 2.0; `stars` -4.7 at 0.4, -4.3 at 0.6, +5.8
  at 2.5 and +3.8 at 2.0; `ebv` +4.8 at 0.7. `zodi` is within 1.5 errors of zero everywhere.
- The noise level of the block (`rms`) is the template the maps follow most: 0.08 to 0.16 at z0 = 0.2 to 0.7 and
  0.18 at z0 = 2.5. `valid` is next (0.07 at 0.1; -0.04 to -0.06 at 0.2 to 0.7 and at 2.5). Everything else is
  below 0.06; `zodi` is compatible with zero.
- A mean over bands hides structure in l. Largest single band: `nhits` at z0 = 1.0, -0.22 at l = 110 to 134 (-0.16
  in the band below, -0.09 and -0.10 in the same two bands at z0 = 0.9; the mean over the thirteen bands is
  -0.04). `stars` at z0 = 2.5: +0.18 in the lowest band, l = 30 to 45.
- Over all bands to l = 1535 the mean coefficient of `valid` at z0 = 0.1 is 0.21 (0.07 at l < 310): the
  correlation that fixes the projection coefficient is on small scales, which is why the projection adds
  large-scale structure to that map.

### Fifth pass: the maps against their targets with a white part removed from each spectrum (2026-12-03)

Argument of the user: the auto-spectrum of the map, the auto-spectrum of the target and their cross-spectrum each
have a white part, and the three are independent (noise and shot noise of the map's sources; shot noise of the
galaxies; sources common to both). With these removed the cross-spectrum must equal the geometric mean of the
autos on linear scales, where the bias is linear; beyond, map and galaxies trace structure differently.
`scripts/paper/fig_rho.py` now takes each white part from its own spectrum (lowest band power at l > 900).
Penalised maps, DESI overlap, weighted means over the bands with k < 0.15 h/Mpc:

| z0 | bands, to l | cross / (O x geometric mean), white parts removed | nothing removed | earlier choice (N of the map fitted, Poisson for the target, cross as measured) | ratio at l = 600 | white of the cross / geometric mean of the white of the autos | plateau of the target / Poisson |
|---|---|---|---|---|---|---|---|
| 0.1 | 1, 38 | 0.998 +- 0.013 | 0.980 | 0.999 | 1.30 | 0.45 | 1.41 |
| 0.2 | 3, 70 | 0.983 +- 0.002 | 0.971 | 0.996 | 1.06 | 0.71 | 1.36 |
| 0.3 | 5, 102 | 0.981 +- 0.001 | 0.958 | 1.000 | 1.18 | 0.67 | 1.29 |
| 0.4 | 7, 147 | 0.996 +- 0.001 | 0.932 | 1.026 | 1.25 | 0.63 | 1.42 |
| 0.5 | 8, 172 | 1.005 +- 0.001 | 0.922 | 1.033 | 1.24 | 0.60 | 1.37 |
| 0.6 | 9, 197 | 1.005 +- 0.001 | 0.908 | 1.055 | 1.21 | 0.57 | 1.20 |
| 0.7 | 11, 247 | 1.008 +- 0.001 | 0.894 | 1.074 | 1.32 | 0.55 | 1.19 |
| 0.8 | 12, 272 | 1.003 +- 0.002 | 0.881 | 1.062 | 1.40 | 0.49 | 1.19 |
| 0.9 | 13, 297 | 1.010 +- 0.002 | 0.855 | 1.047 | 1.42 | 0.37 | 1.12 |
| 1.0 | 13, 297 | 1.003 +- 0.004 | 0.756 | 1.022 | 1.48 | 0.22 | 1.05 |

- With a white part removed from all three the ratio is 0.98 to 1.01 on linear scales and stays within a few per
  cent of one to l of 300 to 400; it then rises above one. A ratio above one is not decorrelation: the cross-
  spectrum at l > 900 still falls by 10 to 30% across the bands, so its lowest band power under-subtracts at
  l of 500.
- The white part is 2 to 12% of each spectrum in the first band and up to 50% (map), 61% (target) and 26%
  (cross) in the last linear band, so the result depends on the levels at the few per cent level (column of the
  earlier choice).
- The errors are those of the Gaussian covariance of the three spectra; the white levels are taken as exact.
- In the paper this replaces section 5.1 (removed by the user: no problem is seen in the normalisation). The
  figure sits at the end of section 4. The statements of the removed section on the target auto-spectrum (table
  of the second pass above) are a record here and are not in the paper.
