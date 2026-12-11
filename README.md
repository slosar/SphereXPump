# SphereXPump

Code, results and working notes behind the paper **"Redshift slices without object catalogs: a learned
transformation of the SPHEREx spectral cube"** (A. Slosar, 2026).

A small local network turns the SPHEREx DR1 spectral cube into maps that follow the large-scale structure in a
chosen redshift window. It is trained on the clustering itself: the loss is the correlation, in harmonic space,
between the output map and a map of DESI DR1 galaxies and quasars weighted by the window. No photometric
catalogue enters. The maps are then characterised with fine DESI slices (redshift kernels), cross-correlated
with the ACT DR6 and Planck PR4 lensing maps, and used for a demonstration measurement of sigma_8 and Omega_m.

Most of the code, the analysis and the figures were produced with AI agents under the direction of the author,
and the repository is organised so that an agent (or a person) can pick the work up from the notes.

## Where to start

Read in this order:

1. This file.
2. `NG_response_fits.md`, from the section "Final state" to the end: the analysis as it is in the paper (kernel
   fits, sigma_8, Omega_m, lensing significance), with the numbers and a block of commands that reproduces them.
3. `docs/NN.md`: the method (training set, network, loss, training, evaluation) and all options.
4. `docs/NN_STATE.md` and `NN_TODO.md`: the history of the work in the order it happened, with every test,
   every decision and the dead ends.

The notes are a laboratory notebook, kept as written. Later entries supersede earlier ones, and some documents
describe approaches that were dropped (for example `docs/NN_F_FACTOR.md` and `docs/SIGMA8_PLAN.md`). Where the
notes and the paper disagree, the paper is right.

## What is here and what is not

| path | content |
|---|---|
| `spherexpump/nn/` | training set, model, loss, training, sky maps, spectra, kernel fits, sigma_8 and Omega_m |
| `spherexpump/` | an earlier product (Legacy Surveys and DESI sources on the SPHEREx pixel grid), not used in the paper |
| `scripts/` | Slurm job scripts for NERSC (`nn_*.sh`), analysis scripts, and `scripts/paper/` for the figures of the paper |
| `tests/` | tests that run on a CPU without the data: `python -m pytest` |
| `docs/` | method, formats, state |
| `reports/` | reports with their figures and the small result files behind them |

Not in the repository, because of their size: the training set (180 GiB), the network weights, the maps, and the
band powers and covariances (about 1.5 GB; the patterns are listed in `.gitignore`). They are made by the chain
below. **All intermediate products are available upon request from the author.** The fitted kernels (`reports/nn_sigma8/data/response_fit/noprior/`), the sigma_8 and Omega_m results
(`reports/nn_sigma8/data/gauss/`) and the other small products are in the repository.

## Inputs

All inputs are public:

- SPHEREx DR1 Spectral All-Sky Cube (IRSA, doi:10.26131/IRSA679).
- DESI DR1 large-scale-structure catalogues (BGS, LRG, ELG, QSO) with their randoms.
- ACT DR6 and Planck PR4 lensing convergence maps, masks and simulations.

The paths in the scripts are those of NERSC (Perlmutter), where the work was done. `scripts/nn_env.sh` sets up
the environment. The training needs GPUs and the spherical harmonic transform library
[almond](https://github.com/slosar/almond); the spectra need NaMaster and the theory needs CAMB.

## The chain

1. **Training set and targets**: `scripts/nn_prep.sh`, `scripts/nn_targets.sh` (`spherexpump/nn/cache.py`,
   `aux.py`, `target_multi.py`).
2. **Training**: `scripts/nn_prod_submit.sh` submits one job per window (`spherexpump/nn/train.py`). Ten narrow
   windows at z0 = 0.1 to 1.0 (set `prod`) and three broad ones at z0 = 1.5, 2.0, 2.5 (set `prodh`), each with
   and without the off-window penalty.
3. **Maps on the whole sky**: `scripts/nn_sky_prep.sh`, `scripts/nn_sky.sh` (`spherexpump/nn/sky.py`).
4. **Spectra**: `scripts/nn_spectra.sh`, `scripts/nn_spectra_jk.sh` (`spherexpump/nn/spectra.py`): auto-spectra,
   spectra between maps, cross-spectra with lensing, covariances, 32 sky deletions.
5. **Redshift kernels**: band powers of the maps with fine DESI slices (`scripts/nn_slice_bands.sh`, `spherexpump/nn/slice_bands.py`), their
   covariance from model spectra (`spherexpump/nn/slice_covariance.py`), and fits of sums of Gaussians
   (`scripts/run_response_fits.sh`, `scripts/select_gaussian_response.py`).
6. **sigma_8 and Omega_m**: `python -m spherexpump.nn.sigma8`, `gaussian_sigma8`, `s8om`;
   `scripts/compare_areas.py` for the test of generalisation.

The exact commands of steps 5 and 6, as run for the paper, are in the block "Reproduce" at the end of the
section "Final state" of `NG_response_fits.md`.

## Figures of the paper

Each script writes into `Paper/figures/`, where `Paper` is a link to a checkout of the paper source (not part of
this repository). Scripts in `scripts/paper/` are run from that directory.

| figure | script |
|---|---|
| areas; maps | `scripts/paper/fig_maps.py` |
| network diagram | `scripts/make_arch_plot.py Paper/figures portrait` |
| cross-power with DESI slices; kernels | `scripts/paper/fig_response.py` |
| scores of the maps | `scripts/paper/fig_scores.py` |
| correlation with templates | `scripts/paper/fig_templates.py` |
| spectra between maps | `scripts/paper/fig_spectra.py`, `scripts/plot_broad_spectra.py` |
| maps against their targets | `scripts/paper/fig_rho.py` |
| lensing cross-spectra | `scripts/paper/fig_lensing.py` |
| generalisation; sigma_8 per window | `scripts/paper/fig_sigma8.py` |
| sigma_8 and Omega_m | `scripts/paper/fig_contour.py` |
| effective number density | `scripts/effective_density.py` |

The significance of the lensing detection quoted in the paper is computed by `scripts/lensing_significance.py`.
Most figure scripts read the band-power files of step 4, which are not in the repository.

## Tests

`python -m pytest` (needs numpy, torch, healpy, fitsio; a minute at most): the bands and the band correlation of
the loss, the off-window penalty and its gradient through the transform, the size of the fiducial network and
that no flag reaches it, the defaults of the training script, the file-name rules. On NERSC,
`sbatch scripts/nn_selftest.sh` runs the same and the GPU check of the almond transform.

## The earlier catalogue product

`spherexpump/cli.py` and the modules beside it file Legacy Surveys sources and DESI redshifts under the
full-resolution SPHEREx pixels, one file per SPHEREx tile (`docs/DATA_FORMAT.md`, `docs/PIPELINE.md`,
`reports/v1/report.md`). It was the starting point of the project and is not used by the network or the paper.

## Licence

MIT; see `LICENSE`.
