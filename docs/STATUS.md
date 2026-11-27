# Status of SphereXPump

Written 2026-11-25. One page on where the repository stands, what has been tested and with what
result, and what I (Claude) think should come next. Details are in the files it points to:

| question | file |
|---|---|
| how to recover after an interruption, where every file is | `docs/NN_STATE.md` |
| method of the network work | `docs/NN.md` |
| all numbers and figures of the network work up to production | `reports/nn_z0500/report.md` |
| the production maps (fifteen windows, 2026-11-26) | `reports/nn_prod/report.md` |
| open items and jobs in flight | `NN_TODO.md` |
| the catalogue product: format, pipeline, numbers | `docs/DATA_FORMAT.md`, `docs/PIPELINE.md`, `reports/v1/report.md` |
| the original brief | `docs/HANDOFF.md` |

## 1. What the repository holds

Two pieces of work.

1. **The catalogue product v1** (finished 2026-11-22, committed). Legacy Surveys DR11 sources and
   DESI DR1 redshifts filed under the full-resolution SPHEREx pixels (12.9"), one HDF5 file per
   SPHEREx tile. 3.92 billion sources in 9,596 tiles, 579 GiB.
2. **A local network on the SPHEREx cube** (2026-11-22 to now, not committed). A CNN along
   wavelength per pixel and a small network per 8 x 8 pixel block give an NSIDE-2048 map. The
   weights are trained so that the map correlates, in harmonic space, with a DESI galaxy map in a
   Gaussian redshift window. Only SPHEREx measurements enter the network.

The network work departs from the brief in two ways. The loss is a correlation of a_lm with a
DESI map, not a Poisson likelihood of catalogue positions; and the network has no reach across
blocks and no rotation-equivariant layers. The first experiment the brief suggested (a redshift
regressor on the spectra at DESI positions) was not done.

## 2. State of the repository

### Code and version control

- Git, branch `main`, remote `origin` = `github.com/slosar/SphereXPump` (private, since 2026-11-26). The network
  work was committed that day in two steps: the state as it ran for all tests so far (`949ed36`), then the
  clean-up before production (defaults, version stamp, file-name rules, tests).
- Not in git: the nine result arrays over 5 MB of `reports/nn_z0500/data/` (250 MB; `.gitignore`). They are on
  `$PROJ_DIR/SphereXPump_data/nn_lrg/report_data/`, checked against the local copies.
- NERSC: `$PROJ_DIR/SphereXPump` is a git checkout and is what jobs run from; it is updated with `git pull` from
  `$PROJ_DIR/SphereXPump.git`, to which the working copy pushes (`docs/NN_STATE.md`). Every training run stores the
  commit of the code in its `config.json`. Frozen copies: `SphereXPump_prod` (v1 product jobs) and `SphereXPump_nn1`
  (architecture runs of 2026-11-23; can be deleted when the user agrees).

| part | modules | what it does |
|---|---|---|
| product | `prep`, `randoms`, `sweeps`, `resolve`, `tiles`, `index`, `checks`, `stats`, `reader` | builds, checks and reads v1 |
| training set | `nn/target`, `nn/aux`, `nn/cache`, `nn/common` | blocks and split, DESI targets, spectra cache |
| network | `nn/model`, `nn/sht`, `nn/train` | model, differentiable transform and loss, MPI training |
| evaluation | `nn/analyze`, `nn/bandeval`, `nn/kernel`, `nn/bias`, `nn/sky`, `nn/lensing`, `nn/patches` | scores with jackknife, common-band scores, redshift kernel, tracer bias, whole-sky maps, Planck lensing, list of anomalous patches |

### Software tests

No continuous integration. What exists:

- `tests/` (pytest, since 2026-11-26; CPU, no data needed, under a second): bands and band correlation of the loss,
  the off-window leak, the gradient of loss plus penalty through the transform against finite differences (healpy in
  place of almond), the size of the fiducial network, that no flag reaches it, that `train.py` builds it by default,
  the rules for cache parameters and part names. `sbatch scripts/nn_selftest.sh` runs them on NERSC together with
  the GPU check below. Each of four deliberate errors (gradient factor, penalty formula, band edges) fails a test.

- `spherexpump/checks.py`: the checks of the product (round trip of pixels, recount against the
  sweep files, duplicates, layout against SPHEREx 3.38 µm, DESI row links). All passed on v1.
- `python -m spherexpump.nn.test_sht` (needs a GPU): the transform against healpy (3e-14) and the
  gradient of the loss against finite differences (4e-9).
- Checks built into the analysis and recorded in the report: the target map through the kernel
  fit returns its own weights; the whole-sky application reproduces the training maps
  (correlation 0.99999998); a synthetic check of the kernel with overlapping windows; the
  parameter count asserted in `make_arch_plot.py`.

### Data

| what | where | size | backed up |
|---|---|---|---|
| product v1 | `$PSCRATCH/spherex_ls/v1/` | 579 GiB (+ 578 GiB of intermediate shards) | **no** |
| spectra cache of the training set `lrg` | `$PSCRATCH/spherex_ls/nn/lrg/` | 178 GiB | **no** (4 min on 2 CPU nodes to rebuild, from the cubes) |
| runs: weights, histories, scores | same, `runs/` | 6 GiB with maps | weights and scores on `$PROJ_DIR/SphereXPump_data/nn_lrg/` (refreshed 2026-11-26, all runs to date including the penalty scans); small files also in `reports/nn_z0500/data/` |
| whole-sky maps, lensing sums | same, `sky/` | 1.5 GiB | summaries only |
| SPHEREx cubes | another user's scratch | 321 MB x 12,288 | **not ours** |

Scratch is purged after some weeks without access. The cubes on the other user's scratch are the
one input we cannot rebuild from.

## 3. Tests so far and what they showed

All scores are the band-averaged correlation coefficient with the DESI target (30 ≤ ℓ ≤ ℓmax,
ℓmax = 0.4 h/Mpc x distance), on the validation area (10% of the sky) unless "test" is written.
Section names refer to `reports/nn_z0500/report.md`.

### The catalogue product

| test | result |
|---|---|
| the seven checks of the brief | all passed (`reports/v1/report.md`) |
| stacked SPHEREx spectra of DESI galaxies | the 1.6 µm bump follows (1 + z) from z = 0 to 1.2: the redshift information is in the single-pixel spectra |
| signal of one source | 0.3σ per channel per pixel for a typical Legacy Surveys source |

### First network (29,489 parameters, LRG z = 0.5 ± 0.05), 2026-11-22/23

| test | result | section |
|---|---|---|
| network with the OUTLIER bit, test | 0.713 ± 0.023 | Result |
| network without it, test | 0.612 ± 0.087 (one bad patch, see below) | Result |
| Legacy Surveys photo-z counts, test | 0.668 ± 0.015 | Result |
| linear in the spectrum (103 parameters), test | 0.130 ± 0.112 | Result |
| null: tiles shuffled, test | 0.002 ± 0.011 and −0.006 ± 0.019 | Null test |
| ablation: spectra zeroed, test | 0.013 without the bit, 0.40 with it: the bit alone carries signal | The OUTLIER flag |
| redshift kernel (top-hat slices) | peaks at the target; 78 to 82% inside z0 ± 2σ (target 97%); tail to high z | Redshift kernel |
| Planck PR4 lensing, whole sky | amplitude 1.05 ± 0.09 on the training area, 1.17 ± 0.06 on 22,181 deg² never trained on; 4 to 5σ on the 979 deg² without Legacy Surveys imaging | Planck lensing |
| auto-spectrum model | lensing at 0.79 ± 0.07 and 0.86 ± 0.04 of the prediction; the DESI target map itself gives 0.85 ± 0.10 | Auto-spectrum |

### Inputs: which flags may be fed

| test | result | section |
|---|---|---|
| what OUTLIER and SOURCE are | SOURCE comes from an external reference catalogue that includes the Legacy Surveys; OUTLIER is only computed where SOURCE is not set, so it shows the SOURCE mask. Both withdrawn as inputs (user, 2026-11-23) | Own flags |
| value of the OUTLIER bit in the chosen network | 0.7550 ± 0.0034 with, 0.7495 ± 0.0009 without | Own flags |
| own per-channel flags from the cube (2, 3, 5σ of the tile noise) | 0.7458 ± 0.0065: no gain | Own flags |
| per-pixel χ² over all channels | 0.655 ± 0.110: worse, because the training is slowed; not converged at 300 steps | Own flags |

### Anomalous sky

| test | result | section |
|---|---|---|
| cause of the unstable test scores | two patches: IRC+10216 (test cell 68) and Jupiter in October 2025 (cell 74) | The anomalous patches |
| whole-sky list from the cubes alone | 267 NSIDE-64 pixels, 224 deg² (0.54%); 41.9 deg² of the training set; checked against 2MASS | List of anomalous patches |
| mask applied in training or evaluation | **not done** | |

### Architecture

| test | result | section |
|---|---|---|
| seed scatter of the first network | 0.013 (three seeds); the same seed twice agrees to 0.0003 | Architecture tests |
| 600 steps | validation peaks at step 249, then falls: not under-trained | same |
| stellar density input removed | 0.7356 against 0.7370: dropped | same |
| flux scale 1σ, 10σ | no gain | same |
| 3 x 3 pixel context, wide spectral CNN, both; three seeds, three targets | both together win on all three targets: 0.7550 (LRG 0.5), 0.7007 (LRG 0.8), 0.8978 (BGS 0.3), with the OUTLIER bit | Architecture decision |
| test area of the chosen configuration (with the bit) | LRG 0.5: 0.745, 0.747, 0.744 without the Jupiter cell; BGS 0.3: 0.893, 0.896, 0.890; LRG 0.8: 0.645, 0.639, 0.594 | same |

**Fiducial since 2026-11-23**: `--block conv3 --nfeat 32 --width 32,64,64,64 --stars 0 --outlier 0`,
90,209 parameters, 0.7495 ± 0.0009 at LRG z = 0.5, 7.4 s per step on 32 GPUs, 300 steps.
Diagram: `reports/nn_z0500/nn_15_architecture.png`.

### Measurements made for the production plan

| test | result | section |
|---|---|---|
| bias of BGS Bright, LRG, ELG, QSO in Gaussian windows | smooth b(z) per tracer in `spherexpump/nn/desi_bias.json`; a free white term is needed for LRG and ELG | Bias of the DESI tracers |
| redshift kernel of the no-flag network, Gaussian windows, times b(z); train and validation | mean z 0.543, 79% in 0.4 < z < 0.6, 9 to 10% above z = 0.7, nothing below 0.35; BGS and LRG agree in the overlap to 6 ± 3% | Redshift kernel of the no-flag network |

### Features and ℓmax (2026-11-25, finished)

Features per pixel 32 → 48 and loss up to ℓ = 800, separately and together, three seeds, three
targets, all runs of a target scored on the same bands; validation only. Report section "More
features and a higher ℓmax", numbers in `reports/nn_z0500/data/f48l800/summary.json`.

| change | BGS z = 0.3 | LRG z = 0.5 | LRG z = 0.8 |
|---|---|---|---|
| 48 features, own bands | −0.0015 ± 0.0010 | −0.0049 ± 0.0025 | −0.0051 ± 0.0072 |
| ℓ to 800, own bands | −0.0040 ± 0.0046 | 0.0000 ± 0.0021 | not run (own ℓmax is 776) |
| both, own bands | +0.0041 ± 0.0023 | +0.0010 ± 0.0039 | |
| both, bands to 800 | +0.0122 ± 0.0022 | +0.0024 ± 0.0038 | |

The one significant effect is at z = 0.3 on the bands above the target's own ℓmax of 333 (k = 0.4
to 0.96 h/Mpc), which the fiducial does not train on. The fiducial stays. The no-flag baselines
of the fiducial on the two other targets: 0.8987 ± 0.0017 (z = 0.3), 0.6940 ± 0.0057 (z = 0.8).

### Off-window penalty (2026-11-26, two scans finished)

λ = 0.3, 1, 3, 10, 30 at z = 0.5, seed 0, against `wc_nobit_s0`, and λ = 3 with seed 1; validation area.
Report section "Off-window penalty", figure `nn_16_penalty.png`, numbers in
`reports/nn_z0500/data/pen/penalty_summary.json`.

| seed 0 | no penalty | λ = 0.3 | λ = 1 | λ = 3 | λ = 10 | λ = 30 |
|---|---|---|---|---|---|---|
| validation score | 0.7487 | 0.7235 | 0.7391 | 0.7415 | 0.7248 | 0.6827 |
| kernel × b at 0.4 < z < 0.6 | 0.752 | 0.813 | 0.853 | 0.874 | 0.875 | 0.844 |
| kernel × b at z > 0.7 | 0.106 | 0.036 | 0.032 | 0.033 | 0.033 | 0.040 |

- λ = 3 minus no penalty (paired jackknife): inside the window +0.123 ± 0.017 (seed 0), +0.106 ± 0.018 (seed 1);
  above 0.7 −0.073 ± 0.011, −0.059 ± 0.010; score −0.007, −0.014.
- More weight than 3 costs correlation and cleans nothing further on validation. Less weight leaves the shoulder
  at z = 0.6 to 0.7.
- The cost is not monotonic in λ: penalised training is bumpier in the first 90 steps, and part of the cost is
  that. A delayed start of the penalty is not tried.

### Production (2026-11-26, finished)

Fifteen windows z0 = 0.1 to 1.5 on the set `prod` (union of the four DESI footprints, 11,342 deg², combined-tracer
targets, no pipeline flags, anomalous patches removed). Per window a map without penalty and a map with the
off-window penalty at λ = 3, both continued for 120 steps from a 300-step run. Report `reports/nn_prod/report.md`.

- Validation score without penalty: 0.91, 0.95, 0.91, 0.85, 0.81, 0.80, 0.78, 0.76 for z0 = 0.1 to 0.8, then
  0.68, 0.54, 0.45, 0.42, 0.40, 0.38, 0.34 for 0.9 to 1.5.
- Penalty: rms leak into the windows at least 0.2 away falls to 0.01 (z0 ≤ 0.8) and 0.02 to 0.04 (above), from
  up to 0.09. Cost: at most 0.2% of the score up to z0 = 0.4, 0.8 to 2.1% for 0.5 to 0.8, 4% at 0.9, 6 to 16% above.
- A penalised run from a random start does not converge in 300 steps at z0 ≥ 1.1; hence the continuation.
- Kernels from fine DESI slices agree with the leak values. Maps for z0 ≥ 1.2 respond negatively to LRGs at
  z = 0.6 to 0.95 with either training (not understood). The kernel estimate with shot-noise subtraction fails for
  ELG slices; the production figure uses the one without.
- The SPHEREx cubes moved to `/global/cfs/cdirs/cosmo/staging/spherex/dr1/...` (same data, checked on four tiles).

## 4. What is established and what is not

Established:

- A network that sees only SPHEREx spectra and NHITS of one 1.7' block gives a map with a
  correlation of 0.75 with DESI LRG at z = 0.5 on the validation area (which only selects the
  kept step), above a map of Legacy Surveys photo-z counts on the same area (0.68), and zero
  with shuffled tiles.
- The map selects the target redshift. The kernel is wider than the target on the high side.
- The map carries a Planck lensing signal at the same amplitude outside the training area,
  including where there is no Legacy Surveys imaging.
- Seeds scatter by 0.001 with the fiducial and by 0.003 to 0.006 for its variants, so three
  seeds resolve differences of about 0.005.

Not established, or known to be wrong in what exists:

- **The test score of the fiducial (no flag) has not been looked at.** By the rule of this
  work it is looked at once, for the model that is finally chosen.
- **The lensing, auto-spectrum and whole-sky results are from the network with the OUTLIER
  bit**, the first architecture, and top-hat redshift slices. None is redone with the fiducial.
- **The cache is not clean of the OUTLIER bit**: the background and the noise per channel leave
  out the OUTLIER pixels (effect on the level −0.06 to +0.02σ in three tiles).
- **The bad-patch mask is not applied.** Until it is, test scores at z = 0.5 and 0.8 depend on
  how a seed happens to react to two objects.
- **How the map responds to matter as opposed to the DESI galaxies themselves is open.** The
  band correlation exceeds the ceiling of a noiseless tracer at ℓ > 130, so the map responds to the
  target galaxies themselves (or to objects in the same haloes), not only to the density field. This sets the absolute lensing amplitude (the two kernel conventions
  differ by 1.9).
- No kernel for the z = 0.3 and z = 0.8 maps. No shuffled-tiles null for the fiducial.
- No direct test of large-scale systematics in the maps (correlation with stellar density,
  ecliptic latitude, NHITS, extinction).
- Bias measurement: ELG shot noise 1 to 4% below Poisson (cause not looked for), no
  magnification, jackknife errors about 20% too large.

## 5. Plan as I see it

In order. Items marked **(decision)** need the user's answer before I act.

### A. Close the architecture question (closed 2026-11-25)

1. Done 2026-11-25: neither 48 features nor ℓ = 800 gains on the bands of the targets; the
   fiducial stays and the architecture is frozen. Decided by the user on 2026-11-26: the loss
   stays at 0.4 h/Mpc × χ(z0) for every window. Correlation beyond that scale only reproduces
   the non-linear bias of the tracer and is not wanted; the hope was that a loss to ℓ = 800
   would help the bands below, and it does not (0.000 ± 0.002 at z = 0.5, −0.004 ± 0.005 at
   z = 0.3).
2. Done 2026-11-26: the fiducial is the default of `train.py`; a six-step pilot without options reproduces the
   pilot with the options spelled out.

### B. Secure what exists (before any long run)

1. Done 2026-11-26: committed, private repository `slosar/SphereXPump` on GitHub, NERSC runs from a checkout.
2. **(decision)** Copy the product v1 (579 GiB) to project storage, or accept that it is
   rebuilt (30 min, 4 nodes) for as long as the DR11 sweeps and the cubes exist. The shards in
   `v1/work/` (578 GiB) are not needed and can be deleted.
3. **(decision)** The SPHEREx cubes live on another user's scratch. Everything here depends on
   them. Ask their owner how long they stay, or copy the tiles in use (3,665 tiles of the
   training set are 1.2 TB; the whole sky 3.9 TB).
4. Slurm announces a maintenance week in mid-December (`docs/NN_STATE.md`, section 5); scratch
   files keep ageing through it. B.1 to B.3 should be settled before then.

### C. A clean training set, then the one look at the test area

1. Rebuild the cache with a background and noise that do not use the OUTLIER bit (4 min on 2
   CPU nodes; changes every input slightly, so all runs after it are a new series).
2. Apply the bad-patch mask (threshold 1.2) in the loss, the scores and the lensing masks.
3. Retrain the fiducial, three seeds on the three targets (9 runs, 3 jobs of 24 GPU nodes).
   Expectation: validation unchanged within 0.003; if it moves more, find out why before
   going on.
4. Shuffled-tiles null for the fiducial (one run).
5. Then look at the test area, once, for the three targets, with the mean map of the seeds.

### D. Characterise the clean network

1. Redshift kernels with Gaussian windows times b(z) for all three targets (z = 0.3 and 0.8
   have none).
2. Whole-sky maps and Planck lensing with the fiducial; auto-spectrum model; compare the areas
   as before.
3. Mean network output at the positions of DESI objects against their redshift and magnitude,
   and the same at positions of Legacy Surveys galaxies that are not DESI targets. This is the
   direct test of what the kernel-convention question asks: whether the map follows the density
   through other galaxies or mainly marks the DESI targets.
4. Systematics: cross-spectra of the maps with stellar density, ecliptic latitude, NHITS and
   extinction, inside and outside the training area. Not done so far, and a map intended for
   cosmology needs it more than another 0.005 of correlation.

### E. The production run (user's plan of 2026-11-24; training done 2026-11-26, see section 3 "Production")

Still open from this list: the choice between the two maps per window (the user's), whole-sky maps, lensing
amplitude, the one look at the test area. The text below is the plan as written before the runs.

Fifteen windows, z0 = 0.1 to 1.5, σ = 0.06 (1 + z0). Decisions and my recommendations:

1. **(decision) Combining tracers in one target.** Weight every galaxy by
   W(z) b_T(z) / Σ_T b_T² n̄_T(z). That estimates the matter overdensity in the window with the
   least shot noise, and the b(z) for it is measured. I recommend it.
2. **(decision) Block set.** The present set is the LRG footprint; 30% of the BGS footprint is
   outside it, and ELG and QSO differ again. I recommend one set on the union of the four
   footprints, with a completeness map per window, so that every window trains on all the sky
   its tracers cover. This needs a new cache (larger than 178 GiB; size to be measured) and
   possibly more than 8 nodes per run for memory.
3. **(decision) One network per window or one network with fifteen outputs.** Per window:
   15 x 3 seeds x 8 nodes x 40 min = 240 GPU node-hours, and fifteen independent maps. One
   network with fifteen outputs costs about one run, because the spectral network dominates the
   time and the transforms are cheap (0.04 s each), and shares what it learns between
   neighbouring windows; the risk is a lower score per window. I recommend testing this first
   on the three existing targets (one network with three outputs against the three separate
   fiducials, three seeds): three runs decide it.
4. Expect less at the ends of the range. Above z ≈ 1 the tracers are ELG and QSO, which I
   expect to be fainter in the SPHEREx bands than LRG (not measured here); the network may find little. That is a result too,
   and the three-target test does not predict it. I would run the windows at z = 1.1 and 1.5
   early, before committing to all fifteen.
5. For each window: kernel times b(z) (the n(z) of the map), lensing amplitude, test score.

### F. Loose ends of the measurements

- ELG shot noise below Poisson; magnification bias (matters for QSO and the highest windows);
  rescale or replace the jackknife errors.
- The 15% by which both the network map and the DESI target fall below the lensing prediction
  in the auto-spectrum model.

### G. Off-target penalty in the loss (added 2026-11-25; works, weight being chosen)

The user is willing to give up some correlation for a cleaner window. The loss gets a penalty on the correlation
of the map with DESI maps in windows next to and beyond the target window (`--off`, `--lam`; `docs/NN.md`,
"Model"). First scan (section 3): λ = 3 removes the tail above z = 0.65 on the validation area for 1% of the
score (1 to 2% over two seeds); more weight only costs. Next:

1. Weight: λ = 3 is the proposal (second scan done: less leaves the shoulder at 0.6 to 0.7, more only costs)
   **(decision)**. Optional: switch the penalty on after the first 50 to 100 steps, to see whether the cost of 0.007
   to 0.014 shrinks.
2. A check with a tracer the penalty did not use: lensing cross-spectrum, or ELG windows at z > 0.8.
3. Off windows on the low side as well (now only BGS at z = 0.3), since the kernel moved down by 0.03.
4. In production the loss is the matrix version: output i against window i, penalised against the windows it
   should not see. The windows of the production set are the off windows of each other, so no extra targets
   are needed.

### H. What I would not spend more time on

- Flag inputs of any kind (three tests, no gain).
- Wider or deeper networks (48 features: no gain on three targets).
- External full-sky inputs (WISE, Gaia): discussed on 2026-11-25, not worth it, and they would
  break the rule that only SPHEREx measurements enter.

## 6. External review (`codex_review.md`, 2026-11-25)

The code claims I checked are correct. Taken from it:

| point of the review | what is done with it |
|---|---|
| correlation does not constrain off-target response (1) | the penalty of section 5.G; kernels for all three targets; for production the full matrix of window against redshift |
| test area evaluated and printed by every run (6) | `train.py` no longer evaluates the test area unless `--test 1`; still to do: default splits of `kernel.py`, and the seed-ensemble normalisation of `analyze.py` from the training area only |
| cache and whole-sky parts are reused by file name (8) | done 2026-11-26: a set records its cache parameters in `cache.json` and refuses others; whole-sky parts are named after their runs and `collect` refuses mixed or incomplete parts |
| a failed seed is hidden by `wait` (8) | `nn_train3.sh` and `nn_multi.sh` now fail if any run fails |
| target file names hold only z0 (8) | `nn-target --tag`; the production targets get tagged names |
| block-grid sensitivity (3) | one cheap check on real data in step D: apply the trained network with the block grid shifted by 4 pixels and compare the a_lm; no source-injection campaign |
| matter response against shared objects (2) | already open (section 4); step D.3 and lensing; the warning not to pick the kernel convention from lensing and then quote lensing as validation is right |
| ℓ = 800 rewards correlation with the target's shot noise (7) | to keep in mind when reading the ℓ = 800 result |

Not taken, to avoid delay: forward simulations with injected sources and known responses, mask-coupling
calibration of the band scores, spectral-MLP and brightness-only control networks (the linear model with no
redshift selection and the localised kernel of the CNN already show that the spectrum is used), spatial
cross-validation folds, a manifest system for runs, fp16 against fp32 gradient checks under MPI, and the random-
catalogue term in the target noise (expected small, not checked).

The largest remaining gain is more likely in the target (more tracers, lower shot noise, more
area) and in the cleanliness of the map than in the network.
