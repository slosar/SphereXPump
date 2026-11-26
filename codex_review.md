# Adversarial review of the SPHEREx → DESI network

2026-11-25. Review of the local working tree, including the uncommitted network code.

**Recommendation: retain the current 90,209-parameter network as the baseline, but do not freeze the complete architecture yet.** The evidence supports a useful DESI-correlated map. It does not yet establish that the chosen preprocessing, spatial aggregation, loss, and calibration produce the redshift-localized field needed for the proposed fifteen-window product. Another width comparison cannot settle those questions.

The most consequential missing demonstrations are: redshift selectivity beyond brightness selection; robustness to block boundaries and observing conditions; separation of matter response from shared-object correlation; and a clean comparison after removing flag-dependent preprocessing. The shared-encoder versus separate-network decision also remains genuinely architectural.

This review does not request a general test suite, repository cleanup, or more capacity sweeps. The checks below are targeted experiments that can change the scientific interpretation or architectural choice. No production code was changed, no NERSC jobs were launched or inspected, and no additional test-split result files were opened. Previously published test diagnostics in the documentation were read. In-flight job status is therefore the status recorded locally, not a live queue check.

## What I would retain

- Shared local weights, no coordinates, and no DESI catalogue inputs are sensible restrictions against learning sky positions.
- Retaining wavelength position through flattening is appropriate; pooling away absolute wavelength would discard redshift information.
- The two-pass gradient construction is sound for this deterministic, batch-independent model. A local CPU probe using the actual network and correlation code, with a small explicit spherical-harmonic matrix, matched direct backpropagation to **2.25 × 10⁻⁷ relative gradient L2 error**. Held-out map gradients were exactly zero. This does not certify MPI or production mixed precision, but it supports the mathematical design.
- The repository already has a focused GPU transform/gradient check, `spherexpump/nn/test_sht.py`. That is useful evidence even though there is no general test suite.
- The saved Gaussian-window covariance matrices allow substantial additional diagnostics without rerunning the expensive network.

Severity below: **P1** means resolve before the architectural/scientific conclusion or final evaluation; **P2** means a bounded implementation or calibration issue that must be addressed before relying on the affected result. “Confirmed” refers to code behavior or a reproduced calculation; “risk” identifies a failure mode whose size is not established.

## 1. P1 — Correlation is an incomplete specification of the desired map

**Confirmed objective limitation.** `spherexpump/nn/sht.py:87–109` and `train.py:71–86` optimize a weighted mean of band correlations. There is no direct penalty on off-target redshift response, no calibrated output amplitude, and no direct constraint on power outside the fitted multipoles.

For an idealized target signal `s` and independent contaminant `q`, an output `m = s + εq` has

`r(m,s) = [1 + ε² Var(q)/Var(s)]^(-1/2)`.

Leakage degrades correlation only quadratically near the optimum. Small score improvements need not imply narrower redshift response. With noisy targets, correlated foregrounds, and shared galaxies, the correspondence is weaker still. Positive affine transformations `m → am + b` leave this loss unchanged; I verified that numerically to 1.5 × 10⁻¹⁵ in a toy calculation.

The existing no-flag measurement already demonstrates the distinction: the report gives validation mean redshift **0.544 ± 0.015**, width **0.130 ± 0.021**, **75.9 ± 3.3%** of the inferred response in `0.4 < z < 0.6`, and **10.2 ± 3.2%** above `z = 0.7` for the nominal `z0 = 0.5` model. These are conditional on the kernel convention and measured redshift range; they are not a measurement of all possible leakage. See `reports/nn_z0500/report.md:584–632`.

**Demonstration required.** Compare candidates on a predeclared combination of validation correlation, kernel centroid, width, off-window response, and angular-scale stability. Measure kernels for all three development targets, including beyond the target tracer's own redshift range. Record signed response and negative lobes; normalizing a signed kernel to unit sum does not make it a probability distribution. For production, measure the full window-to-redshift response matrix and cross-map covariance, not fifteen isolated diagonal scores.

First decide whether the product is an empirically calibrated galaxy-weighted field or an estimator of projected matter. A broad but stable response may be acceptable for the former. It cannot silently stand in for the requested Gaussian matter window. A measured response multiplied by tracer bias is also not separately an identifiable source `n(z)` and network bias.

If localization fails while correlation improves, the next architectural comparison should involve the objective: multi-window supervision or explicitly controlled off-window response. I would not automatically impose zero cross-correlation with every other slice, because overlapping windows, magnification, and real correlations require a physical model.

## 2. P1 — Shared-object correlation still leaves the matter response ambiguous

**Confirmed ambiguity; physical decomposition unresolved.** `kernel.py:110–130` subtracts shot noise from the tracer covariance when requested, but leaves the map–tracer cross-vector unchanged. The two conventions correspond to different assumptions about that cross-vector.

Schematically, if `C_mt = K S + N_mt` and `C_tt = S + N_tt`, then fitting with `C_tt` gives `(K S + N_mt)/(S + N_tt)`, while fitting with the shot-subtracted covariance gives `K + N_mt/S`. Neither generally recovers `K` when the map partly responds to the very galaxies in the target. A correlation above the independent-noise ceiling is evidence to investigate this, not proof of a better matter estimator. Detecting DESI galaxies in the images is legitimate signal for a galaxy map; its interpretation is the issue.

I refit the **current no-flag** saved Gaussian LRG matrices using `Kernel.fit`, without reading test data. The ratio of the summed window coefficients with shot subtraction to those without is:

| Split | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Train | 1.881 | 1.882 | 1.883 |
| Validation | 1.945 | 1.954 | 1.951 |

These sums precede bias weighting and bin cuts. The ambiguity survives removal of the explicit flag input. The existing synthetic check of an independent density tracer is valuable, but it tests one endpoint of this problem.

**Demonstration required.** Use a forward experiment with known density response and controllable shared/disjoint source populations. Recover the injected response while varying the fraction of image sources that also enter DESI. On data, compare the current no-flag map with other spectroscopic populations over their overlap and redo lensing, with angular-scale dependence retained. Stacks versus redshift, magnitude, and target class are useful diagnostics but do not alone separate the terms.

Simply dividing DESI into two random catalogue halves does **not** eliminate map–catalogue cross-shot noise: the spectral cube still contains light from both halves. Likewise, matching the three BGS/LRG overlap bins does not validate the entire LRG tail or the high-redshift windows.

Do not choose the favorable shot convention using lensing agreement and then present the same lensing amplitude as an independent validation.

## 3. P1 — The spatial model is still sensitive to the arbitrary block grid

**Confirmed architectural property; trained-model impact unmeasured.** `model.py:118–135` applies two padded 3×3 convolutions independently inside each 8×8 block, then averages. Its spatial receptive field is 5×5. **48 of the 64 output positions are within two pixels of a boundary** and can depend on artificial padding. Adjacent blocks cannot supply the missing context.

This improves on the 2×2 tree, but it does not provide translation invariance of the integrated source response. In a CPU probe of the actual `BlockNetConv`, a single identical feature moved around the block produced different responses, including different signs for one random initialization. This is a counterexample to a structural invariance guarantee, not a measurement of the trained sky model's error. “No tile-edge effects” should not be read as “no artificial boundary effects.”

**Demonstration required.** Move realistic, wavelength-dependent source profiles through every subpixel/block phase on representative backgrounds. Include a source crossing into an adjacent block, blends, and rotations/reflections. Compare summed response over neighboring blocks and low-multipole response after translating the input and accounting for the translation. Individual map pixels need not stay fixed when a real source crosses their boundary; integrated selection should remain stable within the scientific tolerance.

Compare the fiducial with one minimal alternative: shared per-pixel nonlinear processing followed by additive pooling. If boundary sensitivity matters, test a two-pixel input halo with outputs restricted to the central 8×8 region, or another explicitly defined overlap scheme. This is more diagnostic than another increase in feature width. Measure orientation dependence before imposing rotational invariance: the instrumental PSF may itself be anisotropic.

## 4. P1 — Preprocessing is part of the architecture, and the current inputs are not flag-independent

**Confirmed and already acknowledged in the project notes.** `cache.py:32–53` excludes OUTLIER pixels from both background and noise estimation. `sky.py:97–108` uses the same loader. Therefore `--outlier 0` removes a model input but does not remove the flag's influence on fluxes or on validity when too few background pixels remain.

I reproduced this with a synthetic tile: holding IMAGE and NHITS fixed and changing only OUTLIER changed the background-subtracted flux. That demonstrates the dependency; the magnitude of the effect on real maps still needs measurement. The published three-tile flux offsets cannot bound coherent errors across the survey or prove that architecture rankings are unaffected.

The local background is also a substantive scientific filter. Its 64×64-pixel median gives the end-to-end estimator a larger dependency region than the neural network's 8×8 block. A channel-wise constant diffuse component is removed exactly. Compact-source density fluctuations can survive through nonlinear detection, so this does **not** imply that large-scale galaxy-density recovery is impossible. It does mean that the product is not automatically an intensity map of the original cube.

**Demonstration required.** Rebuild in a fresh, versioned cache without catalogue-derived flag selection, then repeat the decisive baseline-versus-challenger comparisons on train/validation. On injected sources and diffuse signals, measure the transfer through background subtraction and the network together. Try a modest background-scale change to establish whether the inferred kernel depends strongly on the chosen 13.7′ scale. Include crowded regions and changing depth.

Removing explicit Gaia input is sensible, but all-sky reliability still requires checks against stellar density, extinction, exposure pattern, calibration/background residuals, and wavelength-dependent missingness. A global channel sigma plus NHITS is not demonstrated to encode the actual local noise covariance. The current acceptance rule is merely an aggregate valid fraction ≥ 0.5 (`train.py:168–172`); two accepted blocks can retain very different redshift-sensitive channels.

A zero shuffled-tile result does not close this question: shuffling destroys both cosmological alignment and geographically aligned nuisance correlations. A foreground or observing-condition pattern that correlates with residual DESI selection can pass that null. Keep the shuffle as a pipeline check, alongside conditional depth/foreground splits and nuisance-response measurements on the unshuffled maps.

## 5. P1 — The experiments do not yet isolate spectral redshift information

**Risk, not a claim that the network ignores spectra.** The linear baseline clips and averages raw spectral flux (`model.py:160–163`); the CNN changes nonlinear detection, spectral processing, and spatial context simultaneously. A win over that baseline does not establish that a strided spectral CNN is the essential ingredient. Apparent magnitude and population type alone can select a broad redshift range.

The wavelength CNN also assumes useful locality in channel index, uses strides before the final compression, and mixes across masked gaps. Supplying log wavelength helps but does not establish that this inductive bias is superior to a small wavelength-aware MLP. The wavelength tables and actual noise/PSF behavior should decide this empirically.

**Demonstration required.** Run a small, matched comparison:

1. A nonlinear broadband/brightness control, retaining the same quality inputs and spatial aggregation.
2. A modest per-pixel spectral MLP with the same spatial head and comparable capacity/training budget.
3. The current spectral CNN with additive spatial pooling, to separate spectral learning from spatial context.

Evaluate kernels as well as correlation, and inspect optimization curves. A failed 300-step run is not evidence against an input if it is still far from converged. Use retrained ablations for claims about information content; scrambling wavelengths only at inference creates an out-of-distribution input and is not a fair architecture comparison. A fixed channel permutation followed by retraining also preserves the available information, so it tests the convolutional ordering prior rather than removal of spectral information.

A full fifteen-output decision should include a shared spectral encoder with separate window heads versus independent networks. Use per-window masks and normalized losses; inspect whether one tracer/window dominates shared gradients. Do not impose a softmax across outputs: these are overlapping density fields, not mutually exclusive classes. Include at least one actual ELG/QSO-dominated high-redshift target before extrapolating from BGS 0.3 and LRG 0.5/0.8. The footprint and multi-tracer target definition must be settled for that comparison.

## 6. P1 — The blind-test policy is not enforced, and the original area is already partly diagnostic

**Confirmed implementation problem.** `train.py:353–375` evaluates, saves, and prints all three splits for every run. `kernel.py:487` defaults to `test,train`; `analyze.py` evaluates all splits and performs test jackknifes. The plotting script also embeds test scores in training-curve titles (`scripts/make_nn_plots.py:43–59`). None requires a distinct final-evaluation action.

This does not put test labels into the training gradient. It does make accidental inspection easy and conflicts with the stated one-look policy. The old test area has already informed diagnoses of Jupiter/IRC+10216 and subsequent mask work. An unread new model's score on that same area is not a wholly independent new holdout.

There is a further, concrete dependency: `analyze.py:55–59` normalizes each ensemble member by its standard deviation on **all valid blocks**, including test. A test-region artifact in one seed changes that seed's weight everywhere. This uses test inputs rather than test labels, but the fitted ensemble is still adapted to the evaluation domain. It also means the ensemble is not specified solely by the training results.

**Required change before final evaluation.** Make train/validation the default everywhere, with explicit test opt-in. Fix member centering/scales and ensemble weights using development data and store them as part of the model. Freeze the quality mask and threshold before the final readout. If no genuinely untouched region remains, report the original area honestly as reused validation of the revised pipeline and seek an independent region or future data for final confirmation.

The NSIDE-8 split is substantially better than random individual pixels. Nested tiles/background cells lie within those cells, so I found no basis to claim direct overlapping-input leakage across the split. Nevertheless, one random geographical partition does not test deployment to a different depth, cap, or observing regime. Use a few spatial development folds or a contiguous-region holdout **within the development area**, with appropriate buffers, before spending the remaining holdout.

Three initialization seeds quantify optimizer variability on one sky realization. They do not establish the uncertainty of an architectural gain. Compare paired gains across sky regions as well as seeds, and account for selecting the best checkpoint out of hundreds of validation evaluations.

## 7. P1/P2 — Harmonic scores and physical spectra need different levels of validation

**Confirmed estimator choices; magnitude of bias unresolved.** The loss uses sharp masks and pseudo-harmonic band sums. `lensing.py:44–51` and `bias.py:spectra` use weight/area normalization rather than a full mask-coupling response. Applying the same mask to two fields does not generally cancel coupling in a ratio of differently shaped spectra.

For optimizing a fixed empirical score, this can be entirely reasonable. For interpreting a band as a physical `k` range, measuring a kernel, or predicting a lensing amplitude, it needs calibration. A sharp, disconnected split mask mixes multipoles. Training “up to ℓ = 800” therefore does not correspond to a perfectly isolated physical band; increasing it may also put more emphasis on shared-object correlation. NSIDE-2048 output sampling does not validate the unsupervised high-multipole content of the output map.

**Demonstration required.** Propagate known correlated fields and injected contaminants through the actual completeness, mean removal, split masks, and proposed bad-patch mask. Recover band response, kernel, and uncertainty. Either forward-model the coupling or use a calibrated/deconvolved estimator for physical interpretation. Compare a lower-multipole objective and the existing ℓmax variants on common bands, common masks, and redshift leakage. `bandeval.py` is the right direction for the band comparison.

The bad-patch mask is currently absent from training, scoring, kernel, and lensing selections. This is confirmed by their code, not just the TODO list. Applying it is necessary, but an RMS-based mask is itself signal-dependent: show that realistic extragalactic density/source injections do not preferentially trigger rejection. Freeze its selection rule on development data. Include changes in area and covariance when comparing masked and unmasked scores.

## 8. Concrete implementation defects and traps

These are narrower than the scientific issues above, but several can silently invalidate the planned reruns.

| Priority | Evidence and trigger | Consequence and required remedy |
|---|---|---|
| P1 | `cache.py:61–67,103–110`: an existing tile stat file or `sigma.npz` causes reuse without a preprocessing/version check. | Editing the loader and rerunning preparation does not rebuild a clean cache. I reproduced `_tile` returning successfully with a stat marker present and both spectrum/auxiliary files absent. Use a fresh cache identity or explicit validated invalidation; verify all files and their block ordering. |
| P1 | `sky.py:120–124,189–205`: part names contain redshift, rank, and world size, but not model/run list or cache identity. Collection globs all matching parts. | Applying a new model at the same redshift can silently skip because old parts exist. Different world sizes can leave overlapping parts that overwrite each other during collection. Namespace by immutable inference manifest and reject missing, duplicate, mismatched, or incomplete tiles. This is particularly relevant to the planned no-flag all-sky rerun. |
| P1 | `train.py:290–293,367–370` saves configuration/weights but no immutable preprocessing or dataset fingerprint; downstream code reloads live targets and `sigma.npz`. Target filenames encode only `z0` (`target.py:124`). | A cache rebuild or a new tracer/window at the same center can change what a saved run means. Bind model, target/tracer/window, block IDs, split, normalization, masks, wavelengths, code, and environment to one manifest. Preserve immutable data versions; this does not require setting up a full repository workflow now. |
| P2 | `target.py:25–36,124–125` stores only galaxy squared weights in `nvar`; `kernel.py:318–375` likewise builds only galaxy shot-pair terms. `bias.py` already includes random-catalogue terms. | Finite random noise in `D − αR` is omitted from training S/N weights/ceilings and kernel covariance subtraction. For independent Poisson samples the additional term is `α² Σw_R²` (and pairwise window products). Carry it consistently, then calibrate effects of estimated α, shared randoms, support selection, and mean subtraction. Actual survey impact is not measured here. |
| P2 | `model.py:75–90`: `null` zeros only the flux input; `own` and `chi2` still use the original flux. | `--kind null --own ...` or `--chi2 ...` is not a flux-null experiment. Reproduced directly. Reject these combinations or zero every flux-derived input, including any intended block statistics. Existing no-derived-feature nulls are not invalidated by this finding. |
| P2 | `train.py:205–207` computes optional local sigma from set blocks; `sky.py:168` computes it from every block in the tile. | Own/chi2 models can change on the same sky pixel between cached inference and all-sky inference. Use a common, frozen definition if retaining these options. The current fiducial does not consume local sigma, so this is not a demonstrated fiducial mismatch. |
| P2 | `scripts/make_bias_plots.py:191–199,224–225`: jackknife curves use the full-sample normalization; BGS/LRG ratio errors combine uncertainties as independent. | Errors are conditional on fixed normalizations/biases and omit shared-sky covariance in the ratio. They are not the full uncertainty of a repeatedly normalized kernel estimator. Recompute the declared estimator in matched delete-cell samples and propagate relevant bias uncertainty; direction and size of the correction need measurement. |
| P2 | `scripts/nn_train3.sh:13–22`: background `srun`s are followed by bare `wait` and a grep. | A successful seed can hide another seed's failure in the batch job status. Record each PID and check each exit status; assert all expected completed runs before comparing seeds. |

Additional bounded points:

- `train.py:118–123` defaults still select the old tree/narrow network with stars enabled. Make the documented fiducial a named explicit configuration before the clean comparison, so a plain launch cannot silently test a different architecture.
- `bandeval.py:35–51` uses the ordinary validity mask for every map. It does not reconstruct shuffled-run validity as `analyze.py` does. It is suitable for the listed unshuffled ℓmax comparisons; reject shuffled inputs or support their masks explicitly.
- Map readers generally check only the length of `rows.npy`, not equality of row IDs/order (`analyze.py:45–49`, `bandeval.py:48–51`, `kernel.py:424`). A changed block set can pass a length check. Assert identities against the dataset manifest.
- `Kernel._solve` has no conditioning/positive-definiteness diagnostics after shot subtraction. I checked the current train/validation Gaussian matrices: condition numbers were approximately **8.5–16.8**, with positive minimum eigenvalues. There is no evidence here that the present integrated fits are numerically singular. Add diagnostics before extending to sparse high-z windows or narrow angular bands; do not introduce arbitrary regularization without showing its effect on recovered kernels.
- The recomputed-forward method relies on no dropout, state-changing normalization, or stochastic augmentation between its two passes. Preserve this explicitly if expanding the architecture. Validate production fp16 gradients against fp32/bf16 and vary chunk/rank counts; the existing transform test does not exercise MPI reduction or recomputation. Different batch shapes and fp16 make “exact gradient” a mathematical description, not bitwise equivalence.

## The shortest decision sequence I would trust

The first action is to stop treating “architecture” as only layer widths. Freeze a candidate definition that includes preprocessing, target, objective, output normalization, and evaluation domain. Then:

| Gate | Demonstration before opening the remaining holdout | Decision it settles |
|---|---|---|
| 1. Clean and reproducible inputs | Fresh flag-independent cache, versioned masks/targets; cached versus all-sky replay agrees on identical blocks; test output disabled by default. | Whether comparisons refer to the intended data and model at all. |
| 2. Spatial response | Source translations, blends, orientations, and background-scale perturbations; compare additive pooling and, only if needed, a halo implementation. | Whether the 8×8 independent-block boundary is acceptable. |
| 3. Spectral selectivity | Brightness-only and spectral-MLP controls; kernels for 0.3/0.5/0.8, with full-range leakage and common-band scores. | Whether spectral convolutions/compression are justified and redshift localization is adequate. |
| 4. Target and shared encoder | Define tracer combination/footprints; shared encoder with separate heads versus independent networks; include an ELG/QSO-dominated target. | Whether the production architecture is one model or fifteen, and whether current targets are representative. |
| 5. Nuisance and generalization checks | Fiducial flux-null and several shuffled-tile seeds; contiguous development-region/depth holdouts; nuisance cross-spectra and controlled noise/missing-channel perturbations. | Whether the model transfers beyond the random sky split and whether score is driven by observing conditions. |
| 6. Physical response | Known shared-source forward experiment, actual-mask spectrum response, current-model lensing/independent-tracer comparison, scale-dependent kernels. | Whether the outputs can be calibrated as the intended cosmological fields. A full production precision analysis can follow, but the response must first be identifiable. |
| 7. Locked evaluation | Predeclare checkpoints, seed ensemble normalization, quality mask, bands, leakage criteria, and failure handling; evaluate the locked choice once. | A defensible final assessment without selecting the model from the holdout. |

Do the cheap probes first. Use existing saved mode sums for kernel/band diagnostics. Run the small controlled architecture comparison on a representative development subset, then take only viable candidates to the full three-seed comparison. Do not multiply every ablation by every redshift and seed before it has shown a useful distinction.

Acceptance tolerances should come from the intended science: allowed centroid/leakage error, angular response error, and nuisance contamination relative to the statistical error budget. They should be written down before seeing the final evaluation. If those requirements are not yet specified, a provisional engineering freeze is possible, but a scientifically validated architecture freeze is premature.

## Checks performed and limits of this review

- Read the network, target/cache, transform/loss, distributed training, evaluation, kernel/bias, sky inference, lensing, patch-mask code, relevant launch/plot scripts, and current design/status/results documents. This was a focused review of the NN pipeline, not a line-by-line re-audit of the upstream Legacy Surveys catalogue construction.
- Ran small CPU probes with local PyTorch **2.2.1**, NumPy, healpy, and SciPy. No CUDA, almond, or mpi4py was available in the local Python environment. No production MPI/GPU training was reproduced.
- Verified the fiducial parameter count (**90,209**), the null/derived-feature dependency, spatial position sensitivity, the flag-to-background dependency, and the cache completion-marker failure mode. Synthetic probes demonstrate mechanisms, not their prevalence in the survey.
- For the gradient check, used an 18-block small network (`width=(2,2,2,2)`, `nfeat=bwidth=2`, `block=conv3`), explicit complex spherical harmonics at NSIDE 4/ℓmax 8, nonuniform weights, six masked-out blocks, and different forward/recomputation chunks. Compared direct parameter gradients with recomputed chunk gradients using the real `Correlator` equations.
- Recomputed only train/validation fits from `reports/nn_z0500/data/gauss/kernel_z0500_{LRG,BGS_BRIGHT}.npz`. The factor-of-two convention comparison and matrix conditioning above are measurements from these saved files. I did not regenerate cubes, masks, targets, trained maps, or lensing results.
- A simple independent-Poisson check gave variance **23.945** for `D − 0.2 R` with means 20 and 100, consistent with the expected **24**, versus the galaxy-only **20**. This verifies the omitted random-noise mechanism, not the numerical correction appropriate to the actual weighted DESI catalogue.

The current results justify continuing with this model family. The unresolved issues concern what field it learns and how reliably that field transfers across redshift, sky position, and preprocessing choices. Those are the demonstrations I would prioritize before further capacity tuning or a final look at the test patch.
