# Network architecture tests

**Status 2026-11-23: all six items were run (nine runs). Results: `reports/nn_z0500/report.md`,
section "Architecture tests", and at the end of this file. The list below is the plan as written.**

Proposed on 2026-11-23 for the local network of `spherexpump/nn/` (docs/NN.md), target DESI LRG
z0 = 0.5. None of these has been run. Baseline: run `cnn_flag` (29,489 parameters, OUTLIER bit
on, 300 steps), validation score 0.737, test 0.713 ± 0.023.

In order of how much each is expected to teach:

1. **Seeds (not architecture).** Every run so far is one seed, so the run-to-run scatter is
   unknown. Two more seeds of the baseline (`--seed 1`, `--seed 2`) give the yardstick for all
   the tests below.
2. **Longer training.** The validation score was still rising at step 300 and the gap between
   train and validation is only 0.03. A 600-step run tells whether the network is under-trained
   or limited by capacity, which decides whether width matters at all. Needs two debug jobs or
   the regular queue.
3. **Pixel context before pooling.** The change expected to matter most. The block network uses
   non-overlapping 2 x 2 convolutions (8 -> 4 -> 2 -> 1), so a source that straddles a 2 x 2
   boundary is seen differently from one centred in it. Replacement: 3 x 3 convolutions on the
   per-pixel features, then a sum over the 64 pixels. That is translation-equivariant and matches
   a map that counts detected galaxies. About an hour of coding in `model.py` (`BlockNet`).
4. **Spectral capacity.** Features per pixel 16 -> 32 (`--nfeat 32`) and the convolution widths
   doubled (`--width 32,64,64,64`). The redshift information is in this part, and the measured
   kernel is wider than the target, so this tests whether the kernel width is a capacity limit.
5. **Drop the stellar density input.** The spectra-zeroed ablation suggests the block-level
   inputs carry almost nothing. If the score does not move, removing it makes the network
   cleaner to apply outside the training area, where the star density differs most. Needs an
   option in `model.py` / `train.py`.
6. **Input scaling.** The flux enters as asinh(flux / 3 sigma). A scale of 1 sigma or 10 sigma
   changes how bright sources are compressed. Cheap; little is expected.

Not worth varying: the depth of the block MLP, the convolution kernel sizes along wavelength,
and pooling over wavelength (the last layer already sees all channels).

Rules for the comparison:

- All runs use the OUTLIER bit (`--outlier 1`, the default).
- Models are compared on the validation score only. The test area is evaluated once, for the
  model that is chosen.
- For a model that changes the inputs, rerun the shuffled-tiles null (`--shuffle 1`).

Cost: one run is 8 GPU nodes for about 25 minutes (`scripts/nn_train.sh`). Items 1 to 5 are six
runs, about 20 GPU node-hours.

## Outcome (2026-11-23)

Validation scores; baseline over three seeds 0.7232 ± 0.0130 (0.7370, 0.7213, 0.7112).

1. Seeds: scatter 0.013; the same seed twice agrees to 0.0003.
2. 600 steps: validation peaks at step 249 (0.7391), then falls to 0.718. Not under-trained.
3. 3 x 3 pixel context (`--block conv3`): 0.7381, smallest train − validation gap (0.012).
4. Wider spectral CNN (`--nfeat 32 --width 32,64,64,64`): 0.7461, best run, +1.8 scatters;
   the redshift kernel is not narrower. 7.6 s per step.
5. No stellar density (`--stars 0`): 0.7356 against 0.7370. Can be dropped.
6. Flux scale (`--fscale`): 0.7231 at 1σ, 0.7313 at 10σ. No gain.

## Decision (2026-11-23, 31 further runs)

Three seeds of each configuration on three targets (report, "Architecture decision on three
targets"; `reports/nn_z0500/nn_09_configs.png`). Validation, mean over seeds:

| configuration | LRG z = 0.5 | LRG z = 0.8 ± 0.06 | BGS Bright z = 0.3 |
|---|---|---|---|
| baseline | 0.7232 | 0.6727 | 0.8806 |
| `--block conv3` | 0.7386 | 0.6868 | 0.8907 |
| `--nfeat 32 --width 32,64,64,64` | 0.7415 | 0.6877 | 0.8669 (one failed seed; 0.891 without) |
| both | **0.7550** | **0.7007** | **0.8978** |

Chosen: both changes together, without the stellar density input
(`--block conv3 --nfeat 32 --width 32,64,64,64 --stars 0`, 90,401 parameters, 7.7 s per step).
Averaging the maps of three seeds adds 0.006 to 0.010.

Still open:

- Apply the mask of anomalous patches in training and evaluation. The list exists
  (`spherexpump/nn/patches.py`, report "List of anomalous patches over the whole sky"): 267
  NSIDE-64 pixels over the sky, 224 deg2 (0.54%); 41.9 deg2 (0.52%) of the training set. It is
  not applied yet. The two anomalous test patches are IRC+10216 (cell 68) and Jupiter in
  October 2025 (cell 74); cell 74 moves the z = 0.5 test score of two of the three seeds of the
  chosen configuration (0.707, 0.745, 0.596; all 0.74 without that cell).
- OUTLIER bit: withdrawn as an input (user, 2026-11-23: SOURCE is made from a reference
  catalogue that includes the Legacy Surveys, and OUTLIER is only computed where SOURCE is not
  set). `--outlier 0` is the default now. In the chosen configuration the bit is worth 0.0055
  on validation (0.7550 against 0.7495 ± 0.0009 without). Own flags from the cube
  (`--own 2,3,5`, the user's proposal) give 0.7458 ± 0.0065: no gain. The per-pixel chi2 inputs
  (`--chi2 3,10,30,100`, the user's second proposal) give 0.655 ± 0.110: worse, because the
  training is much slower with them; whether the statistic helps when fed after the
  convolutions is not tested. Report, "Own flags from the cube".
- The cache background and `sigma.npz` still leave out the OUTLIER pixels. Rebuild without
  that, then redo kernel, whole-sky maps and lensing with the network without flags (the
  existing ones were made with the bit).
- Make the chosen configuration the default of `train.py`.
- Shuffled-tiles null, redshift kernel and lensing for the chosen configuration and for the
  two new targets.

## Median comparison and response refit (2026-12-05)

The pilot compared median subtraction with retaining the local median at z0=0.6 and 1.5. Both inputs use
the production sigma.npz, mask, seed, architecture, split and targets. Only the 64×64
median subtraction changes. Controls are the existing prod and prodh maps. The new
scratch sets are medianoff_jhzbW6 and medianoffh_jhzbW6. No other window is being retrained.

The isolated NERSC code, logs, band powers and fits for this experiment are in
`$SCRATCH/spherex_issues_jhzbW6`. The no-median cache completed in job 62715109.
The jobs below have afterok dependencies from left to right within each analysis branch.

| window | initial training | fine-tuning, both penalties | leakage evaluation | paired validation comparison | slice bands and spline fit |
|---|---:|---:|---:|---:|---:|
| 0.6 | 62715110 | 62715122 | 62715123 | 62715260 | 62715151, 62715227 |
| 1.5 | 62715111 | 62715124 | 62715126 | 62715261 | 62715153, 62715228 |

The paired scores and their delete-one errors go to `comparisons/comparison_z0600.json`
and `comparisons/comparison_z1500.json`. The per-band validation scores, off-window
correlations and penalties go to each set's `runs/bandeval_<ztag>_prod.json`. The
filtered controls use the same evaluation (locally in `reports/nn_prod/data/bandeval{,_h}`).
The training jobs must finish all three scheduled stages for a matched comparison.

The new band-power fit uses `nn.slice_bands` followed by `nn.spline_response`. On the
existing penalised narrow maps, 32 sky deletions give a shared magnification coefficient
of -1.359 ± 0.250. `reports/nn_sigma8/data/spline/fit_prod.npz` contains the signed
nodes, white levels, normalised curves, delete-one samples and full node covariance.
The broad-map fit is conditional on the narrow-map magnification calibration. The
whole-sky statistical jackknife (62715170) feeds the separate fixed-area response
refits (62715229), with output `spline_sigma8.npz` in the isolated directory.
These are per-window fits at fixed Omega_m. The earlier joint Omega_m contour and all
figures using the earlier kernels must be revisited after the production-map decision.

The fixed-area component is available locally in
`reports/nn_sigma8/data/spline/sigma8_response_only.npz` (1,000 draws, seed 1).
For z0=0.6 the central fit is 0.696, the scatter 0.502 and the 16th/84th
percentiles 0.721 and 1.228. For z0=0.3 the corresponding values are 1.107,
4.361, 0.848 and 6.096. Several windows have long response tails. The precision
of the older joint contour cannot be carried over to this calibration.
The paired test report and plot are produced by job 62715363, after both
evaluations and both direct response fits complete.

### No-median pilot status (2026-12-06)

- At `z0=0.6`, training, both fine-tunes, paired validation and the pilot spline fit completed. Retaining the local median lowered the penalised map's validation correlation from 0.7859 to 0.7515 (paired change −0.0344 ± 0.0055). The unpenalised change was −0.0250 ± 0.0037. Both use seed 0. The comparison and fit are in `reports/nn_sigma8/data/spline/median_comparison/`.
- At `z0=1.5`, initial training completed and saved the map and weights. Fine-tuning job 62715124 logged a non-finite gradient during the unpenalised stage and reached its time limit. That stage saved only its configuration. The penalised stage did not run. Slurm cancelled the dependent evaluation, paired comparison, slice measurement, response fit and combined report. The production decision on 2026-12-06 was to keep local median subtraction and the common per-wavelength scale for all target maps.

### Adopted Gaussian response fit and selection (2026-12-06)

1. For each map, fit the full-footprint map × DESI slice band powers jointly with the full NaMaster Gaussian covariance in the fitted bins, including cross-slice and cross-band terms. Start with one Gaussian. Each component shares a center and width between the response and correlated white cross-power, with a separate signed peak amplitude for each. Keep the existing magnification calibration and Gaussian width bounds, $0.04(1+z_c) ≤ σ_z ≤ 4$.
   Apply the 50% response-fraction prior in the last fitted multipole band of the DESI slice matched to the target redshift. Project the summed response (including the QSO magnification term) and the correlated white cross-power through the actual band window. Require a positive model total and a response fraction of at least one half in the undeleted fit and all 32 deletion fits. All tracer slices retain the common comoving cutoff of 0.15 h/Mpc.
2. Obtain parameter errors by refitting all 32 delete-one-region spectra. Use the same full-footprint covariance for every deletion and each deletion's own band-power windows. Initialize each refit at the full-footprint solution for that component count. Match component labels to that solution so component 1 follows the main peak. Quote the full-footprint estimates and the delete-one jackknife errors.
3. Add a second Gaussian, jointly refit all components and repeat the jackknife. Retain the added component only when its full-footprint response amplitude satisfies `abs(A_response) >= 2 * SE_JK(A_response)`. If it passes, try a third, and continue by the same rule. At the first failure, keep the previous model. Record χ² and its improvement as diagnostics. Model selection uses the response-amplitude test.

For the production `z0=0.5` map the second response amplitude is −0.00276 ± 0.01091 (0.25σ), so adopt one Gaussian, centered at 0.4916 ± 0.0025 with width 0.0911 ± 0.0028. The two-component χ² improvement was 35.35. The per-deletion fits and parameter covariances are in `reports/nn_sigma8/data/jackknife_shared_gaussian_namaster_z0500.json`.

Before imposing the matched-band fraction prior, the [13-map selection report](reports/nn_sigma8/gaussian_selection.md) records the median-subtracted production refits. Two Gaussians pass at z0=0.9 and 1.0. The other eleven maps retain the one-Gaussian baseline. At z0=2.5 the baseline response is consistent with zero.

With the 50% prior, the [constrained 13-map report](reports/nn_sigma8/gaussian_selection_frac50.md) supersedes those counts. The retained order rises to two at z0=2.0 and three at z0=2.5. The selected fits at z0=0.7, 1.5, 2.0 and 2.5 reach the prior boundary in all 32 jackknives.

Recovery notes for the original production sets are in `docs/NN_STATE.md`, section 0.

### Response fits redone with kmax = 0.25, halofit, whole overlap (2026-12-10, done, not committed)

User decisions of 2026-12-10: original selection rule plus "do not stop at a bad fit", bands to k < 0.25 h/Mpc with
halofit, all thirteen maps fitted on the whole DESI overlap, validation + test in grey in the slice figure. Fits,
covariances (NERSC), sigma_8, Omega_m, effective density, lensing significance, figures and the paper text are
redone: mean sigma_8 0.763 +- 0.018, joint fit 0.771 +- 0.017 and Omega_m 0.321 +- 0.006. **Nothing is running or
queued. Not committed and not pushed (repository and paper): waiting for the user's word.** Record:
`NG_response_fits.md`, section "Final state". The section below is the state of 2026-12-08 that this replaces.

### Response fits redone with a model-spectra covariance (2026-12-08, done)

Decisions of the user, 2026-12-08: covariance from fitted theory spectra, literature magnification for BGS, LRG
and quasars, results with and without the 50% prior side by side, all downstream fits rerun, paper brought in
line. All of it is done; **nothing is running or queued**, the paper is pushed to Overleaf and the repository work is committed on the branch
`response-fit-model-covariance` (pushed to GitHub, not merged into main). Numbers, locations, job numbers, commands and open items: `NG_response_fits.md`.

Paper (`Paper/main.tex`, 27 pages): section 3.3 and the appendix rewritten (Gaussian sums, joint fit, model
covariance, selection, magnification); section 3.5, results, lensing section, abstract, introduction and
conclusions updated; figures `response_kernels.pdf` and `response_slices.pdf` (`scripts/paper/fig_response.py`)
replace `kernels.pdf` and `kernels_areas.pdf`; references 2512.17865, 2506.21677, 2109.07071,
1994NIMPA.346..306D added with adstex.

**Paper, sixth pass, 2026-12-03:** second normalisation (kernel amplitude from DESI) removed from the text of the
paper at the user's decision; pushed to Overleaf (749522a). Text only, no figure or code change.

**Paper, fifth pass, 2026-12-03:** section 5.1 removed at the user's decision ("I don't believe we actually have a
problem"); the maps against their targets at the end of section 4 with a white part removed from each of the
three spectra (`fig_rho.py`); joint fit into section 5; pushed to Overleaf (c0fc715). No jobs.

**Paper, fourth pass, 2026-12-03:** one figure of the maps (templates projected out), jackknife errors on the
map-template correlations, range of the sigma_8 figure, one contour in the Omega_m, sigma_8 figure; pushed to
Overleaf (3728f89). No jobs.

**Paper, third pass, 2026-12-03:** two figures added (maps with the templates projected out; correlation of the
maps with the templates, `scripts/paper/fig_templates.py`), target auto-spectrum out of the figure of the maps
against their targets; pushed to Overleaf (a157ed1). No jobs.

**Paper, second pass, 2026-12-03:** figure changes asked by the user after reading the draft (jobs 62495448 and
62495457, `spectra.py --clean-maps 256` for `prod` and `prodh`, finished). Details: section 0 of
`docs/NN_STATE.md` and the last section of `reports/nn_sigma8/report.md`.

**Paper, 2026-12-03 (user: "Go ahead and do new work and implement the paper"):** done and pushed to Overleaf
(e0a79a2). Jobs of the day, all finished: 62489859 (whole-sky maps of `prodh`), 62489860 / 62489861 (spectra of
`prodh`, sky and skyout), 62489915 and 62490958 (`spectra.py --area all --target 1`: the DESI targets as fields,
the second with the targets against lensing and 50 simulations for the transfer function). Local: `s8om.py` on a
fine grid. Open items are in section 0 of `docs/NN_STATE.md`; the first is the excess of large-scale power in the
auto-spectra of the DESI targets (1.2 to 1.35 times the unit-bias prediction at z0 = 0.3 to 0.7).

**Third round, 2026-12-01 (user, after the report on the wide windows):**

- **State 2026-12-02, 10:00 PST: all jobs of this round are done and reported; nothing is queued.**
  - Deep-field cut (18 or more exposures): the sigma_8 means move by at most 0.004. With the cut, no penalty, z0 =
    0.3 to 1.0, simple weights: DESI footprint 0.740 +- 0.029, whole sky 0.772 +- 0.024 (0.786 +- 0.019 with the
    tail cut), sky outside DESI 0.788 +- 0.028. Poor chi2 at z0 = 0.8 to 1.0 on the whole sky is not from the deep
    fields.
  - Refined maps (`lam0ft2_s0`, `lam3ft2_s0`; whole-sky pass 62415801, response 62415802, spectra 62417291,
    62417297, 62417962, 62417963, 62418571): alpha -1.44 +- 0.12; means +0.001 to +0.009 against the first maps
    (whole sky 0.779 +- 0.025), no gain in signal to noise, area comparison unchanged. The first maps stay the
    reference. `reports/nn_sigma8/report.md`, paragraph "Refined maps".
  - New windows z0 = 1.5, 2.0, 2.5 (evaluation 62417197, response 62417199 with the quasar grid to z = 3.3):
    validation scores 0.451 / 0.451, 0.283 / 0.278, 0.164 / 0.150 (no penalty / penalty); mean redshift of the
    response 1.66, 1.93, 2.45 (penalised, all areas). At z0 = 2.5, and at 2.0 on the held-out area, the response
    outside the training area is 0.71 to 0.82 of the one on it and 0.13 lower in redshift (overfitting; training
    score above validation by 0.035 and 0.054): the response of these windows has to come from validation +
    held-out. A single high point at z = 2.5 in the z0 = 2.5 maps is not understood. `reports/nn_prod/report.md`,
    section "Three windows above z = 1".
  - `response.py`: the magnification matrix now uses only the quasar windows that were fitted (the window at z =
    3.4 of the extended grid has too few quasars and made the script stop).
  - Open, not asked for yet: whole-sky maps and sigma_8 of the three new windows; chi2 at z0 = 0.8 to 1.0; patch
    mask outside DESI; the user's verdict on the comparison of the areas.

- Decisions of the user: everything is heavily correlated past z = 1. Keep the narrow window at z0 = 1.0 and use three
  windows beyond it, **z0 = 1.5, 2.0, 2.5 with sigma_z = 0.375** (the same width for all three), to mop up the response
  past z = 2. Train for more than 300 steps, since the runs had not converged at 300. The four windows of `prodw`
  (1.2 to 1.8) stay as a record.
- Set `prodh` (`$PSCRATCH/spherex_ls/nn/prodh`): targets from job 62363505 (`NAME=prodh BASE=prod Z0=1.5,2.0,2.5
  SIGMA_ABS=0.375 ZMAX=3.6 scripts/nn_targets.sh`; `--sigma-abs` is new); lmax 1211, 1436, 1614; N_eff 2.08, 0.88,
  0.44 million. Cache, narrow targets 0.1 to 1.0 and their final runs are links into `prod`, made by
  `scripts/nn_linkset.sh prodh prod "0.1 ... 1.0"` (new; it checks that the blocks are identical).
- **Queued (2026-12-01, 06:07 PST), one 8-node job per window** (`scripts/nn_prod.sh`, `NAME=prodh ALLW="0.1 ... 1.0
  1.5 2.0 2.5" DZMIN=0.75`): stage `lam0` with **600 steps** (`STEPS=600 MIN0=112`, limit 1 h 58 min): 62363740
  (z0 = 1.5), 62363742 (2.0), 62363744 (2.5); then by dependency `lam0ft` and `lam3ft` with 200 steps each
  (`FT=200 MIN1=36`, limit 1 h 20 min): 62363741, 62363743, 62363745. Off windows (at least 0.75 = 2 sigma_z away):
  for 1.5 the narrow windows 0.1 to 0.7 and the window 2.5; for 2.0 the windows 0.1 to 1.0; for 2.5 the windows 0.1
  to 1.0 and 1.5. While these jobs wait or run, pull only commits that do not touch the training code.
- When they are back: evaluation (`nn_prod_eval.sh` with `NAME=prodh` and the thirteen windows), the response
  (`nn_xkernel.sh`; the grid of quasar windows ends at z = 2.9 and has to be extended for the windows 2.0 and 2.5:
  `--prep` into a new `OUT` with a larger zmax), report.
- **sigma_8 on the maps below z = 1 (user, 2026-12-01: implement the plan on what we have; all auto- and
  cross-spectra with fits; NaMaster with nhits and other templates projected out; the maps against each other and
  against the prediction from auto-spectra and n(z) overlaps). Done: `reports/nn_sigma8/report.md`.**
  - Spectra: job 62363840 (`scripts/nn_spectra.sh`, debug queue, 18 min), training and validation areas (9,086 deg2;
    ACT 3,019 deg2), templates nhits, rms, valid, stars, ebv, zodi; file `reports/nn_sigma8/data/spectra_prodw.npz`.
  - sigma_8 per window from C^{kappa m} and C^{mm} (ACT + Planck outside ACT, k < 0.15 h/Mpc), z0 = 0.3 to 1.0:
    0.65 to 0.89, total errors 0.04 to 0.10; weighted mean 0.773 +- 0.013 (fit) +- 0.035 (response) without penalty,
    0.778 +- 0.017 +- 0.041 with it; with the response set to zero beyond z0 + 1: 0.778 +- 0.013 +- 0.018. Fiducial
    0.814. The fit error of the mean ignores the covariance between windows.
  - Cross-spectra of neighbouring maps agree with the prediction (0.89 to 1.05) once the white part of the
    auto-spectra gets the same overlap: the plateau at high l is shared between maps, so it is not instrument noise.
    Windows 0.5 or more apart: |r| <= 0.07. Penalised maps 0.3 apart are less correlated than their responses predict.
  - Open: the signal of the auto-spectrum is 1.2 to 1.5 times the square of the response against DESI for f = 0.85
    (0.87 to 1.06 for f = 1), and 1.3 to 1.4 at z0 = 0.9 and 1.0 where quasars set the normalisation. Either the
    quasar-based response is about 15% low, or the auto-spectra hold 40% extra large-scale power and sigma_8 above
    is 18% low.
  - Choices of mine to be confirmed by the user: N kept between zero and the high-l plateau; f = 0.85 (0.7 to 1.0);
    both tail variants shown (I would use the cut: same assumption as the anchor of alpha, half the response error).
  - Not done: whole-sky maps (most of ACT is outside the DESI area), covariance between windows, the wide windows.
  - Later the same day: shared shot noise in the map x DESI cross-spectra measured band by band (`xkernel.py --bands`,
    `scripts/selfterm_table.py`): 10 to 20% of the cross-spectrum on LRG windows at k < 0.15 h/Mpc, 3 to 17% on quasar
    windows (user: SPHEREx sees quasars too); it explains most of the LRG / quasar difference that f stood for. The
    amplitude of the maps from the auto-spectrum is then 10 to 25% above the one from the cross-spectra with DESI.
  - **Decision of the user (2026-12-01): sigma_8 from the lensing cross-spectrum and the auto-spectrum of the map is
    the one to trust; push forward and deal with the normalisation against DESI later.** Reasons given: shot noise of
    unresolved objects and instrument noise are tangled in the maps, so no split of the data separates them; DESI x
    lensing would be the clean check but is known to be biased, because the DESI systematics weights correlate with
    kappa (they have pulled real signal from somewhere). The test area (20%) is meant for the final measurement.
- **Decisions of the user, 2026-12-02:** apply the maps we have to the whole sky (debug queue if it fits); measure
  the response again on the full overlap with DESI, training + validation + held-out area together (**the held-out
  area is in use from now on**); if map x kappa and the map auto-spectra agree between the training area, the held-out
  area and the whole sky, "we call it a day". The error will be dominated by the response, which the user accepts as
  the limit to be in. Code for this: `sky.py` (all windows in one pass, tiles inside the ACT or Planck lensing mask,
  `scripts/nn_sky_prep.sh` then `scripts/nn_sky.sh`), `xkernel.py --splits ...,test,all`, `spectra.py --area train |
  val | test | all | sky | skyout`.
- **Done 2026-12-02 (report: first section of `reports/nn_sigma8/report.md`).** Whole-sky maps of the ten windows
  (jobs 62408414, 62408415; `$PSCRATCH/spherex_ls/nn/prod/sky/`, 7.6 GiB, not copied elsewhere: remade in 15
  minutes), response on every area (62408416), spectra per area (62408417, 62408419, 62408420, 62411801, 62411802).
  - alpha: training -1.61 +- 0.14, validation -0.73 +- 0.28, held-out -1.52 +- 0.30; all areas together
    **-1.52 +- 0.12**, used from now on.
  - The user's test, in units of the training area (z0 = 0.3 to 1.0, correlation between windows included): map x
    kappa 0.88 +- 0.07 on the held-out area, 1.04 +- 0.04 on the sky outside DESI, 1.03 +- 0.04 on the whole sky; map
    auto-spectrum 0.99 +- 0.04, 0.96 +- 0.03, 0.97 +- 0.03. All within 2 sigma; the held-out area is the low one in
    map x kappa (-1.8 sigma).
  - sigma_8 (simple weights, full covariance, no penalty): DESI footprint 0.737 +- 0.028, sky outside 0.786 +- 0.026,
    **whole sky 0.771 +- 0.024** (0.785 +- 0.019 with the response zero beyond z0 + 1); fiducial 0.814.
  - Open: chi2 of the whole-sky fits at z0 = 0.8 to 1.0 is 62 to 69 for 36 to 39 data; no list of anomalous patches
    outside the DESI footprint; the verdict on the test is the user's.
- **Training results, 2026-12-02 (premium queue; jobs 62363744, 62405272, 62405273 done, 62363745 running).**
  - Refinement of the ten narrow maps (300 further steps; runs `lam0ft2_s0`, `lam3ft2_s0` in `prod`), validation score
    old -> new, no penalty / penalty: 0.1: 0.9058 -> 0.9188 / 0.9054 -> 0.9335; 0.2: 0.9503 -> 0.9526 / 0.9493 ->
    0.9520; 0.3: 0.9052 -> 0.9076 / 0.9050 -> 0.9061; 0.4: 0.8460 -> 0.8461 / 0.8444 -> 0.8447; 0.5: 0.8122 -> 0.8131 /
    0.8055 -> 0.8078; 0.6: 0.7967 -> 0.7984 / 0.7859 -> 0.7917; 0.7: 0.7827 -> 0.7845 / 0.7716 -> 0.7766; 0.8: 0.7619 ->
    0.7654 / 0.7460 -> 0.7516; 0.9: 0.6812 -> 0.6841 / 0.6542 -> 0.6594; 1.0: 0.5365 -> 0.5385 / 0.4873 -> 0.4889.
    Gains of 0.000 to 0.006 except at z0 = 0.1 (0.013, 0.028). The kept step is well before the end in most runs
    (24 to 161 of 300; at the last step only for 0.1 and for the penalised 0.6 and 0.7): the maps are at their best
    validation score, further steps only raise the training score. So the maps are converged now.
  - New windows (set `prodh`), validation (training) score: z0 = 1.5: `lam0_s0` 0.4505 (0.4574), kept step 386 of 600,
    `lam0ft_s0` 0.4509, `lam3ft_s0` 0.4508; z0 = 2.0: 0.2820 (0.3154), kept step 266 of 600, `lam0ft_s0` 0.2825,
    `lam3ft_s0` 0.2782; z0 = 2.5: 0.1605 (0.2168), kept step 484 of 600, `lam0ft_s0` 0.1638. 600 steps were enough.
  - Queued for the refined maps (2026-12-02 04:30 PST): whole-sky pass 62415801, response on all areas 62415802
    (`NAME=prod RUNS=lam0ft2_s0,lam3ft2_s0 OUT=xkern_ft2`). Spectra per area with `TAG=_<area>_ft2` to be submitted when
    the CPU debug queue has room (limit: five submitted jobs).
- **Deep fields (user, 2026-12-02): they stay in the training; blocks with a mean of 18 or more SPHEREx exposures are
  left out of the spectra for sigma_8** (`spectra.py --nhits-max 18`, the default now). How 18 was found: per
  NSIDE-256 pixel the mean of every map against the number of exposures; below 18 the shift is under 0.13 of the pixel
  rms in all windows, at 18 to 20 it reaches 0.26 (z0 = 1.0), above 25 it is 0.3 to 1.75 for z0 = 0.6 to 1.0. 18 is the
  98.5th percentile of the training set; the cut removes 543 deg2 of the 25,640 deg2 of the sky used (143 deg2 inside
  the DESI footprint). The response is still measured with these blocks. Spectra with the cut: jobs 62415705, 62415707,
  62415708, 62415710, 62415711; results without the cut are in `reports/nn_sigma8/data/nocut/` and
  `figures_sky_nocut/`.
- **Premium, 2026-12-02 02:04 PST:** enabled by the user in Iris (an hour to reach Slurm); the four training jobs
  62363744, 62363745, 62405272, 62405273 were moved with `scontrol update jobid=<id> qos=premium`.
- **Queue, 2026-12-02 00:20 PST (user: go with all premium, repackaging the refinement jobs).** `lam0_s0` (600 steps)
  of z0 = 1.5 and 2.0 finished after 15.5 hours of waiting (62363740, 62363742). Of the fourteen other jobs twelve had
  gained no age: only two pending jobs of a user age at a time. Premium is not enabled for the user on `m4895_g`
  (`Invalid qos specification`): the PI enables it per user in Iris; then `scontrol update jobid=<id> qos=gpu_premium`
  for the four jobs. Repackaged in the regular queue meanwhile: **62405272** (80 nodes, the ten refinement windows side
  by side, replaces 62379707 to 62379729), **62405273** (16 nodes, `lam0ft` + `lam3ft` of z0 = 1.5 and 2.0, replaces
  62363741 and 62363743); kept: **62363744** (`lam0` of z0 = 2.5) and its dependent **62363745**. About 180 node-hours
  at the regular rate, twice that in premium; 724 of 2,000 GPU node-hours were left.
- **Refinement of the ten narrow maps, queued 2026-12-01 evening** (the ten jobs below were replaced by 62405272) (user: they are not quite converged, try a bit
  harder overnight): jobs 62379707, 62379710, 62379711, 62379713, 62379714, 62379715, 62379721, 62379723, 62379727,
  62379729 for z0 = 0.1 ... 1.0 (`NAME=prod STAGES="lam0ft2 lam3ft2" FT2=300 MIN2=54 WINDOWS=<z0> sbatch -N 8
  -t 01:58:00 scripts/nn_prod.sh`, new stages of the script). Runs `<ztag>_lam0ft2_s0` (300 steps at 1e-3 from
  `lam0ft_s0`, no penalty) and `<ztag>_lam3ft2_s0` (the same from `lam3ft_s0` with the penalty), in set `prod`.
  Scores to beat (validation, lam0ft / lam3ft): 0.1: 0.9058 / 0.9054; 0.2: 0.9503 / 0.9493; 0.3: 0.9052 / 0.9050;
  0.4: 0.8460 / 0.8444; 0.5: 0.8122 / 0.8055; 0.6: 0.7967 / 0.7859; 0.7: 0.7827 / 0.7716; 0.8: 0.7619 / 0.7460;
  0.9: 0.6812 / 0.6542; 1.0: 0.5365 / 0.4873. At z0 = 1.0 the unpenalised run was already past its best validation
  step, so no gain is expected there.
- **Covariance of sigma_8 between windows (user, 2026-12-01 evening):** the Monte Carlo over the response has to carry
  the covariance of the measurements, so that neighbouring windows, which are highly correlated, are combined
  correctly. Plan: `spectra.py` stores the Gaussian covariance blocks between different windows (lensing cross with
  lensing cross, auto with auto, lensing cross with auto); `sigma8.py` draws the data of all windows jointly in every
  realisation and gives the covariance matrix of sigma_8 and the mean with it. **Done 2026-12-01** (spectra job 62379767; report section "The windows
  together, with their covariance", figure `s8_09_corr.png`): neighbouring windows correlate at 0.47 to 0.84 from the
  spectra alone and 0.62 to 0.87 with the response; mean over z0 = 0.3 to 1.0 with the simple weights and the full
  matrix 0.773 +- 0.044 (no penalty; 0.778 +- 0.031 with the response zero beyond z0 + 1), with least squares weights
  0.739 +- 0.036 (0.760 +- 0.028); the least squares weights are partly negative and the matrix comes from 400
  realisations, so the simple weights are the safer number. The per-window scatter of the realisations reproduces the
  analytic errors. To be repeated with the refined maps.
- User on the cross-spectra of pairs of maps (2026-12-01): the prediction with the white parts fully shared and the
  one without bracket the truth, the measurement lies between them, so that comparison is fine.
- **Convergence of the runs at 300 steps (user's question).** The learning rate follows a cosine from 2e-3 to 1e-4 over
  the 300 steps, so the curve flattens by construction: the validation score gains 0.0003 to 0.0027 over the last 50
  steps. The 120 further steps at 1e-3 (`lam0ft`) then add 0.013 at z0 = 0.1, 0.002 to 0.007 at 0.2 to 0.9, nothing
  at 1.0 (best step 244 of 300 there: the validation score falls while the training score rises), and 0.005 to
  0.006 for the wide windows; seven of the ten narrow `lam0ft` runs have their best step at the last step. So the
  maps below z = 1 are within about 0.5% of their score (1.4% at z0 = 0.1) but not fully converged; a longer run
  would gain a few 0.001. Not rerun (user: make progress with what we have).


**Second round, 2026-11-30 (user's comments on the production report):**

- Decisions of the user: above z = 1 the data do not support narrow windows; sigma_z = 0.15 (1 + z0) there, windows at
  z0 = 1.2, 1.4, 1.6, 1.8 (the narrow windows 1.1 to 1.5 of `prod` stay as a record). Quasars are needed in the
  redshift kernels past z = 1.5, and ELG and quasar slices should be wider. The step between the LRG and ELG parts of
  the inferred kernels (a factor of a few at z0 = 1.0) has to be fixed, e.g. through the LRG x ELG cross-spectrum.
- Set `prodw` (`$PSCRATCH/spherex_ls/nn/prodw`): its own `blocks.npz` (blocks, cells and split identical to `prod`,
  checked array by array) and the four wide targets (job 62283726, `NAME=prodw BASE=prod Z0=1.2,1.4,1.6,1.8
  SIGMA_REL=0.15 ZMAX=3.6 scripts/nn_targets.sh`; quasars to z = 3.5). The cache, the narrow targets 0.1 to 1.0 and
  their final runs are symbolic links into `prod` (do not delete `prod` while `prodw` is in use).
- **Done (2026-12-01): the four wide windows.** Job 62284674 (`nn_prod.sh`, 32 GPU nodes; waited 24 h 47 min, ran
  94 min): three stages each (`lam0_s0`, `lam0ft_s0`, `lam3ft_s0`); off windows = the narrow windows at least 0.7
  (2 sigma_z) below. Then 62287912 (`nn_prod_eval.sh`, all fourteen windows of `prodw`, leak into all others) and
  62287913 (`nn_xkernel.sh`, the four wide windows). Report: section "Wide windows above z = 1" of
  `reports/nn_prod/report.md`; files in `reports/nn_prod/data/bandeval_w/` and `data/xkern/`; figures
  `prod_07_scores_wide.png`, `prod_08_leak_wide.png`, and `prod_04`, `prod_06` redone with fourteen panels.
  - Validation score without / with penalty: 1.2: 0.5650 / 0.5595; 1.4: 0.4802 / 0.4725; 1.6: 0.4113 / 0.3981;
    1.8: 0.3450 / 0.3276 (narrow windows of `prod`: 0.418 at 1.2, 0.381 at 1.4). Rms leak into the far windows
    0.03 to 0.04 without and 0.01 to 0.02 with penalty.
  - alpha is unchanged with all fourteen fits (-1.61 +- 0.14 training, -0.73 +- 0.28 validation, used -1.43 +- 0.36).
  - Response to matter (training area, k < 0.15 h/Mpc, magnification taken out): the core follows the target; mean
    redshift 1.38, 1.59, 1.72, 1.79 (penalised) for z0 = 1.2 to 1.8; a tail to high redshift (z0 = 1.2: 0.28 of the
    peak at z = 2.0, 0.10 to 0.15 at 2.4 to 2.8, where the target is zero; from 2.4 up the tail is made by the
    magnification correction, the measured correlation there is zero); the map of z0 = 1.8 peaks at z = 1.6.
  - The new runs, the four targets and the small result files are copied to `$PROJ_DIR/SphereXPump_data/nn_prodw/`
    (1.2 GiB; `blocks.npz` is identical to the one of `nn_prod` and was not copied again).
  - `scripts/make_prod_plot.py`: the grey band of the leak figure is now drawn per run of neighbouring windows (it
    covered far narrow windows for z0 = 0.6 to 0.8 in a set with wide windows; nothing changes for `prod`).
  - `make_xkernel_plot.py` takes the tracer comparison from the fit file with the largest lmax, now z0 = 1.8;
    `tracers_<split>.json` and `prod_05_tracers.png` were put back to the committed version (z0 = 1.0, l <= 918),
    which the report describes. Running the script again overwrites them: `git checkout` the three files.
- Open after the wide windows (for the user): is the tail to high redshift acceptable or should the wide windows
  be penalised against something above them (there is no narrow target above z = 1.0 in `prodw`); are 1.6 and 1.8
  both worth keeping, given that their responses differ by 0.07 in mean redshift; the quasar grid ends at z = 2.9,
  which cuts the response of z0 = 1.6 and 1.8.
- Done: multi-tracer kernel (`spherexpump/nn/xkernel.py`, window maps cached in `prodw/runs/xkern/windows_*.npz`) on
  the ten narrow windows (jobs 62285782, 62285783). Results in `reports/nn_prod/report.md`, section "Second round":
  ELG bias from the cross-spectra 15 to 18% below the stored value at z = 0.9 to 1.0; the three tracers give one
  continuous response on linear scales; LRG points are upper limits (the maps contain the LRGs themselves); a
  negative floor against quasars far above the window, of the size expected from magnification.
- Done (user, 2026-11-30: prepare ACT DR6 for the cross-correlations): `spherexpump/nn/kappa.py`, jobs 62289175
  (ACT), 62290208 (Planck), 62291067 (check), 62291151 (transfer functions on the whole masks). Check on the z0 = 0.5
  penalised map, training and validation areas inside both masks (2,861 deg2; inside the ACT mask 3,024 of 9,086 deg2):
  C^{kappa m} at 11.9 sigma with ACT and 8.6 sigma with Planck (Gaussian errors), amplitude of ACT with Planck as
  template 1.04. Result file: `$PSCRATCH/spherex_ls/kappa/act_dr6/check_prodw_z0500_lam3ft_s0.json`.
- Plan of the user for after the runs are settled: all target maps against Planck and ACT DR6 in cross and against
  themselves in auto, for sigma_8; white noise of the auto-spectra a free parameter, quoted as an effective number
  density. Needs: whole-sky maps (`sky.py apply`; most of the ACT footprint is outside the DESI area), the response
  R(z) with its tails, magnification, a model of the auto-spectrum.
- Decisions of the user, 2026-11-30 (magnification): ELGs are not used for the redshift response (they stay in
  the targets); above z = 0.9 the response comes from the quasars alone; the quasar magnification is taken out with
  one fitted coefficient, anchored on zero response far above the window for the penalised maps of z0 <= 0.9; "good
  enough" is the standard. The magnification of a map's own sources stays in the response.
- Done: `spherexpump/nn/response.py`, `scripts/make_response_plot.py`, section "Final response" of
  `reports/nn_prod/report.md`. alpha = 5s - 2 = -1.61 +- 0.14 (training area), -0.73 +- 0.28 (validation), used
  -1.43 +- 0.36. Quasar bias measured to z = 3.1 (job 62292297, `desi_bias_qso_z35.json`): the extrapolation in use
  holds. Found on the way: the response figure normalised each map per grid window (fixed); the maps of z0 = 0.5 to
  0.8 have a negative lobe 0.7 above z0.
- User, 2026-11-30: accept the error of alpha (inflated, -1.43 +- 0.36), keep the test area for the final maps.
  Next question of the user: how to carry the uncertainty of the response into sigma_8. First numbers (penalised
  maps, training area, the factor int R W_cmb w / sqrt(int R^2 w) on linear scales): magnification left in would
  shift it by 12 to 25%; the error of alpha by 3 to 6.5% (1.4 to 2.6% if R is set to zero beyond z0 + 1); the noise
  of the response 4 to 6% per map (3 to 4.5%); the smoothing of the response by the grid windows biases
  sqrt(int R^2) by 4 to 8%. Proposal sent to the user; nothing implemented.
- **Plan for sigma_8 and for carrying the uncertainty of the response into it: `docs/SIGMA8_PLAN.md`** (agreed with
  the user 2026-11-30: per slice a fit of bias, sigma_8 and white noise to the lensing cross-spectrum and the
  auto-spectrum; the response as a smooth curve, Gaussian core plus a broad component; the error of the fit enlarged
  by the spread over realisations of the response). Not implemented.
- Open: why alpha differs between the training and validation areas (2.8 sigma; the test area could decide); the size
  of the LRG and BGS self-term below z = 0.9 (two-component fit over the bands?); magnification of the LRG windows;
  the negative lobe 0.7 above z0; whether the targets should use the cross-calibrated ELG bias.

**Production on the set `prod`, first three windows (2026-11-26, code d62f0ef), finished:**

| job | window | lam = 0: validation score | lam = 3: validation score, penalty | time |
|---|---|---|---|---|
| 62037364 | z0 = 0.5 | 0.8099 (train 0.8104) | 0.8039, 0.0062 | 48 min, 9.4 s per step |
| 62037365 | z0 = 1.1 | 0.4479 (train 0.4676) | 0.2836, 0.0225, **not converged** | 52 min, 10.2 s per step |
| 62037366 | z0 = 1.5 | 0.3379 (train 0.3536) | 0.2075, 0.0363, **not converged** | 52 min, 10.3 s per step |

Runs `<ztag>_lam0_s0`, `<ztag>_lam3_s0` (16 GPU nodes per job, 8 per run, 300 steps). The runs with penalty at 1.1 and
1.5 learn slowly from a random start (validation 0.05 at step 100, still rising by 0.02 to 0.04 per 50 steps at the
end), so their numbers say nothing about the cost of the penalty yet.

**Penalised run started from the run without penalty (`train.py --init lam0_s0`, 120 steps, lr 1e-3; jobs 62041588-90,
debug queue, 8 nodes, 18 to 21 min), validation, penalty over the windows in the loss:**

| window | lam 0: score | lam 3 from random start: score, penalty | lam 3 continued (`lam3ft_s0`): score, penalty |
|---|---|---|---|
| 0.5 | 0.8099 | 0.8039, 0.0062 | 0.8055, 0.0058 |
| 1.1 | 0.4479 | 0.2836, 0.0225 | 0.3961, 0.0186 |
| 1.5 | 0.3379 | 0.2075, 0.0363 | 0.2938, 0.0335 |

Better score and lower penalty at every window, so **the production run with penalty is the continued one**
(`<ztag>_lam3ft_s0`); the `lam3_s0` runs of these three windows stay only as the record of this test. Leak of the run
without penalty into all other windows (job 62041606, `runs/bandeval_<ztag>_prod.json`), validation: at 1.1 it is 0.154,
0.230, 0.209 into 0.8, 0.9, 1.0 and 0.090, 0.112 into 1.4, 1.5; at 1.5 it is 0.083 to 0.173 into 1.0 to 1.4; at 0.5 at
most 0.086 (into 0.7).

**All fifteen windows trained (2026-11-26):** jobs 62043826-9 (`scripts/nn_prod.sh`, 24 GPU nodes, 73 to 76 min each)
made `lam0_s0` and `lam3ft_s0` for the windows 0.1-0.4, 0.6-1.0, 1.2-1.4; 0.5, 1.1, 1.5 are from the jobs above.
Validation score, lam 0 / lam 3 continued: 0.1: 0.8930 / 0.9054; 0.2: 0.9480 / 0.9493; 0.3: 0.9009 / 0.9050;
0.4: 0.8442 / 0.8444; 0.5: 0.8099 / 0.8055; 0.6: 0.7902 / 0.7859; 0.7: 0.7788 / 0.7716; 0.8: 0.7552 / 0.7460;
0.9: 0.6788 / 0.6542; 1.0: 0.5305 / 0.4873; 1.1: 0.4479 / 0.3961; 1.2: 0.4128 / 0.3503; 1.3: 0.3990 / 0.3761;
1.4: 0.3773 / 0.3581; 1.5: 0.3379 / 0.2938. Below z0 = 0.5 the continued run scores higher than the run it started
from: the run without penalty was still improving at step 300 there, so part of the difference is 120 more steps and
not the penalty (hence the controls below).

**Controls (2026-11-26, jobs 62071436-9, evaluation 62073310 with tag `_ctl`):** the run without penalty continued
for 120 steps without penalty (`lam0ft_s0`), validation score: 0.1: 0.9058; 0.3: 0.9052; 0.8: 0.7619; 1.1: 0.4512
(300 steps: 0.8930, 0.9009, 0.7552, 0.4479; penalised continuation: 0.9054, 0.9050, 0.7460, 0.3961). Its leak values
are those of the 300-step run. So the gain of the penalised run at low redshift is the 120 extra steps; **the map
without penalty is `lam0ft_s0`**, and the cost of the penalty is `lam3ft_s0` against `lam0ft_s0`.

**Production finished (2026-11-26, last code 8729bc4). Nothing is running.** Report: `reports/nn_prod/report.md`.

- Maps per window: `<ztag>_lam0ft_s0` (no penalty) and `<ztag>_lam3ft_s0` (penalty, lam = 3), all fifteen windows.
  Jobs 62073356-9 (`STAGES=lam0ft scripts/nn_prod.sh`, 20 to 22 min) made `lam0ft_s0` for the eleven windows that
  did not have it. `scripts/nn_prod.sh` now runs the three stages `lam0`, `lam0ft`, `lam3ft` for a window.
- Evaluation: job 62075145 (`RUNS=lam0_s0,lam0ft_s0,lam3ft_s0 sbatch scripts/nn_prod_eval.sh`) ->
  `runs/bandeval_<ztag>_prod.json`, local copies and `summary.json` / `summary.md` in `reports/nn_prod/data/bandeval/`.
- Kernels: job 62073439 (`scripts/nn_prod_kernel.sh`, 12 GPU nodes, 8 min) -> `runs/kern/`; local copies of
  `kernel_fit_<ztag>.npz` in `reports/nn_prod/data/kern/`. Figures: `python scripts/make_prod_plot.py
  reports/nn_prod/data/bandeval reports/nn_prod/figures` and `python scripts/make_prod_kernel_plot.py
  reports/nn_prod/data/kern reports/nn_prod/figures "lam0ft_s0=no penalty,lam3ft_s0=penalty λ = 3" train` (and `val`).
- Copy on project storage: `$PROJ_DIR/SphereXPump_data/nn_prod/` (set files, targets, per run the small files and
  `best_params.npy`, the maps of the thirty final runs, evaluation and kernel fits).

**Open after production:**

1. The user chooses per window between the two maps (the trade-off is in the report). Then whole-sky maps
   (`sky.py apply`) for the chosen runs. `sky.py` has not been run on the set `prod` yet.
2. Maps for z0 >= 1.2 respond negatively to LRGs at z = 0.6 to 0.95 with either training; not understood.
3. `kernel.py` with shot-noise subtraction (K1) fails for ELG slices; the production figure uses K0. A kernel
   estimator that works in the shot-noise dominated regime (wider slices, or a fit of the shot term) is open.
4. Independent check of the high-redshift maps: Planck lensing cross-correlation (`lensing.py`, not adapted to
   the set `prod`), or QSO slices.
5. One seed per run; the test area has not been looked at.

Done before that, same day: job 62037181 (`scripts/nn_prep.sh`, `NAME=prod TARGET=0 FLAG_MASK=0`, bad-patch mask of `lrg`;
3.6 min) made the spectra cache of `prod`: 4,314 tiles, 258 GB, `sigma.npz` (0.978 of the `lrg` values in the median),
`baux.npy`, `bad_blocks.npy` (72,568 blocks, 0.52%). Blocks that count per window (train / val / test, million):
0.5: 5.87 / 0.85 / 1.43; 1.1: 7.64 / 1.09 / 2.13; 1.5: 7.61 / 1.08 / 2.12. Pilot 62037318 (6 steps, 60 tiles, both runs)
ran through; its 60 tiles hold no validation blocks, so it says nothing about validation.

Test asked by the user on 2026-11-25: per-pixel features 32 -> 48 (`--nfeat 48`), loss up to l = 800 (`--lmax 800`),
separately and together, on the three targets, without any flag input, three seeds each. One job = three seeds side
by side on 24 GPU nodes (`scripts/nn_train3.sh`), regular queue, 55 min. Common options:
`--block conv3 --width 32,64,64,64 --stars 0 --outlier 0`. Logs: `logs/spx_nn3-<job>_z<z0>_<run>_s<seed>.out`.

| job | target | run names (`_s0`, `_s1`, `_s2`) | options |
|---|---|---|---|
| 61967328 | LRG z = 0.5 | `z0500_wc_f48` | `--nfeat 48` |
| 61967350 | LRG z = 0.5 | `z0500_wc_l800` | `--nfeat 32 --lmax 800` |
| 61967351 | LRG z = 0.5 | `z0500_wc_f48l800` | `--nfeat 48 --lmax 800` |
| 61967352 | BGS Bright z = 0.3 | `z0300_wc_nobit` | `--nfeat 32` (baseline without the OUTLIER bit; the old `z0300_wc_s*` had it) |
| 61967353 | BGS Bright z = 0.3 | `z0300_wc_f48` | `--nfeat 48` |
| 61967354 | BGS Bright z = 0.3 | `z0300_wc_l800` | `--nfeat 32 --lmax 800` |
| 61967355 | BGS Bright z = 0.3 | `z0300_wc_f48l800` | `--nfeat 48 --lmax 800` |
| 61967356 | LRG z = 0.8 | `z0800_wc_nobit` | `--nfeat 32` (baseline without the bit) |
| 61967357 | LRG z = 0.8 | `z0800_wc_f48` | `--nfeat 48` |

- Baseline at z = 0.5: `z0500_wc_nobit_s*` (exists, 0.7495 ± 0.0009).
- The lmax of the targets is 333 (z = 0.3), 526 (z = 0.5), 776 (z = 0.8). At z = 0.8 a run to 800 would be the same
  run to within 3% in lmax, so it is not submitted; say so to the user.
- Then: the scores of runs with different lmax are on different bands. Evaluate all runs of a target on the same
  bands, train and validation only: `Z0=0.5 RUNS=<all twelve> LMAX=0,800 TAG=_l800 sbatch --export=ALL scripts/nn_bandeval.sh`
  (writes `runs/bandeval_<ztag>_l800.json`). Compare on validation only; no test.
- 2026-11-25 03:11: the three z = 0.5 jobs are COMPLETED, all nine runs 300 steps. `wc_f48` on the fiducial bands:
  validation 0.7486, 0.7451, 0.7401 (0.7446 ± 0.0043) against 0.7495 ± 0.0009. Band evaluation of the twelve z = 0.5
  runs submitted: job 61984952 (debug; writes `runs/bandeval_z0500_l800.json`; first run of `bandeval.py` on NERSC).
  The six jobs for z = 0.3 and z = 0.8 are still pending.
- Pilot 61967317 (2026-11-25, debug, 50 s): passed.
- Band evaluation 61984952 done (z = 0.5; `reports/nn_z0500/data/f48l800/bandeval_z0500_l800.json`; it reproduces the
  runs' own validation scores). Validation, mean ± scatter of three seeds, bands to 526 / bands to 800:
  `wc_nobit` 0.7495 ± 0.0009 / 0.6969 ± 0.0014; `wc_f48` 0.7446 ± 0.0043 / 0.6923 ± 0.0038;
  `wc_l800` 0.7495 ± 0.0036 / 0.6981 ± 0.0040; `wc_f48l800` 0.7505 ± 0.0067 / 0.6993 ± 0.0064. No gain at z = 0.5.
- **2026-11-26: all nine jobs COMPLETED, 27 runs with 300 steps. Test closed.** Band evaluations 62024954 (z = 0.3, bands to
  333 and 800) and 62024955 (z = 0.8, own bands). Difference from the fiducial on validation: 48 features −0.0015 ± 0.0010
  (z = 0.3), −0.0049 ± 0.0025 (z = 0.5), −0.0051 ± 0.0072 (z = 0.8); l = 800 on the target's own bands −0.0040 ± 0.0046
  (z = 0.3), 0.0000 ± 0.0021 (z = 0.5); both: +0.0041 ± 0.0023 (z = 0.3, to 333), +0.0122 ± 0.0022 (z = 0.3, to 800),
  +0.0010 ± 0.0039 (z = 0.5, to 526). Only significant effect: z = 0.3, bands above 333. Fiducial stays. No-flag baselines:
  0.8987 ± 0.0017 (z = 0.3), 0.6940 ± 0.0057 (z = 0.8). Report "More features and a higher ℓmax"; data `data/f48l800/`.
  The main NERSC copy has no pending jobs any more: it can be synced from the working copy.
- **User, 2026-11-26: the loss stays at k = 0.4 h/Mpc for every window** (already aggressive; beyond it only the non-linear
  bias of the tracer is reproduced, not wanted). No higher lmax for the low-redshift windows, 32 features everywhere.

**Cubes: new location, 2026-11-26.** The copy on the other user's scratch
(`/pscratch/sd/j/jeanchdj/spherex/dr1/...`) disappeared on 2026-11-25 21:51 and job 62035889 (`nn_prep.sh` for `prod`)
failed on it. The user pointed to `/global/cfs/cdirs/cosmo/staging/spherex/dr1/hips5_cube/hips_20261026/Norder5`
(project storage of `cosmo`, not purged, world-readable): 12,288 files of 320,909,760 bytes, same layout. Check: four
tiles of the set `lrg` (0, 2579, 5642, 12287) recomputed from there give spectra and aux arrays identical to the
cached ones, bit by bit. `config.SPHEREX_ROOT` now points there (environment variable `SPHEREX_ROOT` overrides);
no copy to our own scratch is needed.

Order of work for production: `NAME=prod TARGET=0 FLAG_MASK=0 BADMASK=$PSCRATCH/spherex_ls/nn/lrg/patches/bad_mask_nside64.npy
sbatch --export=ALL scripts/nn_prep.sh` (a re-run skips finished tiles), then `PILOT=1 scripts/nn_prod_submit.sh 0.5`,
then `scripts/nn_prod_submit.sh 0.5 1.1 1.5`, then the other twelve windows.

**Production set `prod` (2026-11-26):** job 62035652 (`scripts/nn_targets.sh`, 13 min) made `blocks.npz` (13,838,086 blocks,
11,342 deg2, 4,314 tiles; 299 cells keep their split from `lrg`, 25 new), `target_z0100.npz` ... `target_z1500.npz`,
`target_kernels.npz`, `target.json` (local copies of the two small files: `reports/nn_prod/data/`). Windows 0.4 and 0.5
use only the 6,716 deg2 with all four tracers (coverage cut QMIN = 0.9 in `target_multi.py`; BGS-only sky covers 0.88 of
the 0.4 window, sky without BGS 0.87 of the 0.5 window). Spectra cache: see the job list below.

**Decisions of the user, 2026-11-26 (production):** every window is trained twice, lam = 0 and lam = 3, compared at the
end; one network per window; tracers combined with the weight W(z) b_T / sum_T b_T^2 nbar_T; block set = union of the
tracer footprints; cache rebuilt without any pipeline flag (`--flag-mask 0`, new set name) and bad-patch mask applied;
loss to 0.4 h/Mpc x chi(z0), 32 features. Code committed and on GitHub (`slosar/SphereXPump`, private); NERSC runs from a
git checkout (`docs/NN_STATE.md`, section 1). Clean-up of 2026-11-26: fiducial = default of `train.py`, `code` in
`config.json`, `cache.json` per set, part names of `sky.py`, `tests/`, `scripts/nn_selftest.sh`; checked on NERSC by
jobs 62030645 (tests: 13 passed; GPU transform OK), 62030646 (leak evaluation identical to before the change),
62030647 (six-step pilot without options = pilot with the options spelled out).

**Off-window penalty (user, 2026-11-25: willing to give up some correlation for a cleaner window).** Code in
`train.py` (`--off`, `--lam`). The first scan ran from a separate copy `$PROJ_DIR/SphereXPump_pen` because jobs were
pending on the main copy; the main copy has the code since 2026-11-26 and `_pen` was deleted that day on the user's word
(its logs are in the main copy's `logs/`).

- Measured first, locally, from the saved mode sums (`data/gauss/kernel_z0500_LRG.npz`, train / validation): the
  correlation of the `wc_nobit` maps with an LRG window of sigma 0.05 at z = 0.65, 0.70, 0.75, 0.80, 0.90, 1.00 is
  0.17, 0.07, 0.03, 0.03, 0.03, 0.02 on train (0.18, 0.08, 0.06, 0.05, 0.02, 0.03 on validation); the target itself
  has 0.09 at 0.65 and 0 beyond. So the leak is mostly a shoulder at 0.6 to 0.75.
- Job 61986445 (CPU debug): off-window targets `target_z0650_w05.npz` ... `target_z1000_w05.npz` (LRG, sigma 0.05).
  `target.json` saved before as `target_before_offwindows.json`.
- Pilot 61986538 passed (2026-11-25): without `--off` and with `--off ... --lam 0` the scores agree step by step to
  1e-4 (fp16); `--lam 10` takes other steps. On 60 tiles the leak values are noise (up to 0.19).
- **Scan submitted: job 61990488** (regular, 24 nodes, from `SphereXPump_pen`): `z0500_wc_pen3_s0`, `z0500_wc_pen10_s0`,
  `z0500_wc_pen30_s0`, seed 0, logs `logs/spx_nnm-61990488_z0.5_<run>.out` (moved to the main copy). These runs do not
  evaluate the test area. Compare with `z0500_wc_nobit_s0`.
- **Scan 61990488 COMPLETED (2026-11-26, 300 steps each).** Validation score: 0.7415 (lam 3), 0.7248 (lam 10), 0.6827
  (lam 30), against 0.7487 for `wc_nobit_s0`. Leak (band-weighted correlation with the part of each window orthogonal to
  the target) on validation, windows 0.65, 0.70, 0.75, 0.80, 0.90, 1.00: baseline 0.112, 0.083, 0.073, 0.065, 0.031, 0.020;
  lam 3: 0.037, 0.018, 0.023, 0.020, -0.010, -0.001; lam 10 and 30 the same within 0.01 (training area: lam 3 gives 0.019,
  0.004, 0, 0, 0.004, 0.001). Validation penalty 0.035 -> 0.0076 / 0.0067 / 0.0072. So lam 3 already reaches the floor on
  validation; more only costs correlation. Baseline numbers in these units: `bandeval --off` (job 62026742,
  `runs/bandeval_z0500_pen.json`; it reproduces the runs' own penalty values).
- **Kernel of the four runs: job 62026714 done** (debug, main copy, `OUT=pen`, train and validation) -> `runs/pen/`, local
  `reports/nn_z0500/data/pen/`. Kernel x b on validation, no penalty / lam 3 / 10 / 30: fraction at 0.4 < z < 0.6 0.752,
  0.874, 0.875, 0.844; above 0.7: 0.106, 0.033, 0.033, 0.040. Paired, lam 3 minus none: +0.123 ± 0.017 and -0.073 ± 0.011.
  Report section "Off-window penalty", `nn_16_penalty.png` (`scripts/make_pen_plot.py`).
- **Second scan 62026894 COMPLETED (2026-11-26, 300 steps each)**; `bandeval --off` 62029140 and kernel 62029141 for all
  eight runs (`runs/pen/`, `runs/bandeval_z0500_pen.json`, local `reports/nn_z0500/data/pen/`). Validation score: lam 0.3
  0.7235, lam 1 0.7391 (seed 0); lam 3 seed 1 0.7351 against 0.7494 for `wc_nobit_s1`. Kernel fraction at 0.4 < z < 0.6:
  0.813, 0.853; seed 1: 0.760 -> 0.866. Cost not monotonic in lam: penalised runs have 5 to 9 drops > 0.03 in validation
  in the first 90 steps (1 to 2 without); the lam 0.3 run was set back near step 100. Report section rewritten with all
  runs. **Nothing of the penalty test is in flight. Open: the user's choice of the weight (proposal lam 3); optional run
  with the penalty switched on after 50 to 100 steps (needs a `--lam-start` option in `train.py`, not written); off
  windows on the low side; check with lensing or ELG windows.**
- Was planned as: pilot (`NPER=1 STEPS=6`, three runs: no `--off`; `--off` with `--lam 0`, must give the same scores; `--lam 10`),
  then the scan at z = 0.5, seed 0, `--lam 3, 10, 30`, `--off z0300,z0650_w05,z0700_w05,z0750_w05,z0800_w05,z0900_w05,z1000_w05`
  (`scripts/nn_multi.sh`, runs `z0500_wc_pen3_s0` etc.), then kernels of these runs on train and validation
  (`OUT=pen RUNS=... SPLITS=train,val sbatch scripts/nn_kernel.sh`) against `wc_nobit_s0`.
- Review by codex: `codex_review.md`; what is taken from it: `docs/STATUS.md`, section 6. Two runs side by side in one job, lmax 800 gives 15 bands,
  48 features give 108,145 parameters, step time as with 32 features (60 tiles).

Collected 2026-11-24: 61910669 (bias; report "Bias of the DESI tracers"), 61911191 (Gaussian-window kernel of `wc_nobit`;
report "Redshift kernel of the no-flag network"; files in `reports/nn_z0500/data/gauss/`), 61910422 to 61910424
(per-pixel chi2 inputs: validation 0.703, 0.732, 0.529 against 0.7495 without flags, training much slower; report
"Own flags from the cube", `nn_14_flag_inputs.png`).

## Production plan asked for on 2026-11-24 (not started)

User: targets at z0 = 0.1, 0.2, ..., 1.5 with sigma_z = 0.06 (1 + z0); the windows straddle
the DESI tracers, which have different biases; measure b(z) per tracer and smooth it; use the
same b(z) to correct the n(z) measured after training.

Done (2026-11-24, job 61910669): b(z) of BGS Bright, LRG, ELG, QSO in `spherexpump/nn/desi_bias.json`, report section
"Bias of the DESI tracers". Open there: cause of the ELG shot noise 1 to 4% below Poisson; magnification;
jackknife errors about 20% too large. Open, to be decided with the user:

- How the tracers are combined in one target (proposal: every galaxy weighted by
  W(z) b_T(z) / sum over tracers of b_T^2 nbar_T(z), which estimates the matter overdensity in
  the window with the least shot noise).
- The block set: `lrg` is the LRG footprint; BGS, ELG and QSO cover other areas. A set on the
  union needs a new cache.
- Rebuild of the cache without the OUTLIER bit in the background, and the bad-patch mask.
- One network per window (15 windows x 3 seeds x 8 nodes x 40 min) or one network with 15
  outputs.
