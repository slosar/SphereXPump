# State of the network work and how to recover

Updated 2026-12-02. This file is the place to start after any interruption. Method:
`docs/NN.md`. Results: `reports/nn_z0500/report.md`. Open items: `NN_TODO.md`. Overview of the
state, of all tests and of the plan: `docs/STATUS.md` (2026-11-25).

## 0. Start here (state on 2026-12-03)

**Update 2026-12-11: the repository was brought up to date and made public for the paper (section
"Reproducibility" of the paper points to it). `README.md` is the entry point for outside readers; the analysis as
it is in the paper is recorded in `NG_response_fits.md` from "Final state" to the end. Nothing is running or
queued.**

**Update 2026-12-10: the kernels were refitted on k < 0.25 h/Mpc with halofit, all maps on the whole DESI overlap, and
everything downstream and the paper text were redone (not committed, not pushed). Start with the section "Final
state" of `NG_response_fits.md`.**

**Update 2026-12-08: the redshift kernels are now Gaussian sums fitted with a model-spectra covariance, and all
sigma_8 results and the paper were redone with them. Start with `NG_response_fits.md` in the repository root;
the text below describes the state before that and is kept as history. Nothing is running or queued; the work of
2026-12-05 to 2026-12-08 is committed on the branch `response-fit-model-covariance`.**

**Nothing is running or queued on NERSC, and nothing local.** Everything is committed and pushed (`origin` and
`nersc`), and the checkout on NERSC is at the head of `main`. History with all numbers and the decisions of the
user: "In flight" part of `NN_TODO.md`.

**The paper (2026-12-03).** Draft "Redshift slices without object catalogs" in `~/latex/Papers/SphereXPump` (git
clone of the Overleaf project; `Paper` in the repository root is a soft link to it, not in git). The plan was
reviewed, agreed by the user and then implemented: all sections are written, 13 figures, bibliography by adstex
(`main.bib`, keys are arXiv numbers), pushed to Overleaf as commit e0a79a2. Figures: `scripts/paper/fig_*.py`
(each writes into `Paper/figures/`; `scripts/make_arch_plot.py Paper/figures portrait` for the network diagram of
the paper, `network_portrait.pdf`, upright on the page; with `paper` in place of `portrait` the landscape
`network.pdf`, kept for presentations).
Second pass after the user's reading (2026-12-03, later the same day): both figures of the spectra between maps
stay; the figure of sigma_8 per window shows the auto-spectrum normalisation only; the lensing figure has a guide
line through the three broad windows (measured kernel, free amplitude; no fit of sigma_8); the figure of the maps
against their targets shows how far the white part of the target can move its auto-spectrum (see below); a variant
of the figure of the maps with the six templates projected out before the smoothing (`figures/maps_deproj.pdf`,
from `spectra.py --area sky --clean-maps 256`, files `reports/nn_sigma8/data/clean_256_prod.npz` and
`clean_256_prodh.npz`, not in git; copies in `$PROJ_DIR/SphereXPump_data/nn_prod/spectra/` and
`.../nn_prodh/spectra/`). Result: the gradients of the maps above z = 1 change but do not go away (table in the
last section of `reports/nn_sigma8/report.md`). The user fixed the transform-library flag (footnote to github.com/slosar/almond) and
edited abstract, captions and the paragraph on the maps on Overleaf.
Third pass (2026-12-03, user: "you misunderstood me"; pushed to Overleaf as a157ed1): the figure of the maps as
made stays as it was; the maps with the templates projected out are now a figure of their own right after it
(figure 7), followed by a new figure of the correlation of every map with every template (figure 8,
`scripts/paper/fig_templates.py`, from `template_corr` of the whole-sky spectra files: coefficient averaged over
the bands with 30 <= l < 310); the auto-spectrum of the target (orange points and band) is out of the figure of the
maps against their targets, the numbers stay in the text of section 5.1.
Fourth pass (2026-12-03, pushed to Overleaf as 3728f89; 14 figures): the maps are shown with the templates
projected out only (`figures/maps_deproj.pdf`, label `fig:maps`; the figure of the maps as made is out, the text
says what the projection changes; `maps.pdf` is still written by `fig_maps.py` and not used); the correlations of
the maps with the templates have jackknife error bars (40 regions, from the NSIDE 256 maps; cache
`reports/nn_sigma8/data/template_corr_jk.npz`); the figure of sigma_8 per window has the range 0.4 to 1.0; the
Omega_m, sigma_8 figure shows the auto-spectrum normalisation only. The DESI normalisation is now in no figure,
only in the text of sections 5 and 5.1 ("not shown").
Fifth pass (2026-12-03, pushed to Overleaf as c0fc715; 25 pages, 14 figures). Decision of the user: "Remove
section 5.1, I don't believe we actually have a problem." Section 5.1 (two normalisations in conflict, excess in
the target auto-spectrum, sigma_8 from the targets alone) is out of the paper. The figure of the maps against
their targets is now at the end of section 4 with the user's argument: each of the three spectra (map auto, target
auto, cross) has a white part of its own, independent of the other two; with these removed the cross-spectrum
must equal the geometric mean of the autos on linear scales (linear bias), and may differ beyond. `fig_rho.py`
now removes from each spectrum its lowest band power at l > 900: the ratio over k < 0.15 h/Mpc is 0.98 to 1.01 for
z0 = 0.2 to 1.0 (0.76 to 0.97 with nothing removed; 1.06 to 1.48 at l = 600). The joint Omega_m, sigma_8 fit and
its figure moved into section 5; the paragraph on sigma_8 per window says that the two normalisations differ by
0.06 to 0.15 with one sign, 0.7 to 1.6 kernel errors (2.7 at z0 = 1.0), and agree for f = 1. Introduction and
conclusions no longer speak of a normalisation problem; sigma_8 = 0.78 (+0.04, -0.03) is given as consistent with
the fiducial value and as a demonstration. The numbers on the target auto-spectrum stay on record below and in
the report; they are not in the paper.
Sixth pass (2026-12-03, pushed to Overleaf as 749522a): the second normalisation (amplitude of the kernel from
the DESI slices) is out of the text altogether, at the user's decision: the DESI biases are conditioned on an
assumed sigma_8, so the bias of a map can only come from its auto-spectrum with its lensing cross-spectrum. The
paper now says that only the shape r(z) of the kernel enters the fits. The factor f stays where it is part of
what was done (the smooth kernel model of section 3.3, the kernel realisations, the appendix); it is no longer
discussed as a source of uncertainty of the normalisation. The DESI-normalisation numbers remain in the code
output (`sigma8.py`, `s8om.py`, `fig_sigma8.py`, `fig_contour.py` print them) and in the report.
Open with the user: two `[Agent check: ...]` flags in the text (name and reference of the cube product;
acknowledgments). Parked by the user ("leave it in for now ... let us come back to it after I think about it"):
whether f stays in the paper; the argument on f and on the second normalisation, with the numbers and the ways to
settle it, is in `docs/NN_F_FACTOR.md`.
Decisions of the user of 2026-12-03: sigma_8 only for z0 <= 1 (no handle on bias evolution beyond); an Omega_m,
sigma_8 fit with the measurement covariance; the three broad windows against lensing for the detection only.

**New on 2026-12-03 (all in the paper; numbers also in `reports/nn_sigma8/report.md`, last section):**

- *Three broad windows on the whole sky*: `prodh/sky/` (links to the tiles, star map and lensing masks of `prod`),
  spectra `spectra_prodh_sky.npz`, `spectra_prodh_skyout.npz`. Detection against lensing (k < 0.15 h/Mpc, ACT +
  Planck outside ACT): 66, 44, 11 sigma (z0 = 1.5, 2.0, 2.5); outside DESI 48, 32, 5. Not used in any fit.
- *Omega_m and sigma_8 together* (`spherexpump/nn/s8om.py`, windows 0.3 to 1.0, penalised maps, whole sky, 300
  kernel realisations): auto-spectrum normalisation sigma_8 = 0.781 (0.752 to 0.819), Omega_m = 0.321 +- 0.007,
  chi2 262 / 216; DESI normalisation 0.841 (0.791 to 0.892), 0.331 +- 0.018, chi2 168 / 154. With the measurement
  covariance alone 0.762 and 0.899. `reports/nn_sigma8/data/s8om/`.
- *Maps against their own targets* (`spectra.py --target 1`, `spectra_prod_all_tgt.npz`, `scripts/paper/fig_rho.py`):
  cross-spectrum = geometric mean of the autos to a few % (ratio 1.00 to 1.07 for z0 = 0.3 to 1.0 with the fitted
  white term of the map, the Poisson noise of the target and nothing removed from the cross; 0.98 to 1.01 with
  the high-l level removed from each of the three, the version of the paper since the fifth pass). What follows
  on the target auto-spectrum is not in the paper (the user does not regard it as a problem: its white part is
  not known). **The target
  auto-spectrum is 1.19, 1.33, 1.35, 1.25, 1.22, 1.14, 1.06, 1.01 times the unit-bias prediction** (z0 = 0.3 to
  1.0; 1.4 to 1.7 in the lowest band), while target x lensing agrees with unit bias (0.97 to 1.05 for z0 >= 0.4).
  The targets alone give sigma_8 = 0.71 to 0.81 by the auto-spectrum route: the low sigma_8 is in the DESI targets
  and the model of them, not made by the network. Not understood; this is the next thing to look at (DESI only:
  narrow-slice biases against wide windows, large-scale systematics, estimator of bias.py against NaMaster).
  Caveat found on the second pass (question of the user): the shot noise subtracted from the target is the Poisson
  value, 0.70 to 0.96 of the plateau of its raw auto-spectrum at l > 900. With the whole plateau subtracted the
  ratios are 1.16, 1.23, 1.21, 1.15, 1.11, 1.04, 0.97, 0.93 and sigma_8 from the targets alone 0.92, 0.77, 0.75,
  0.74, 0.80, 0.83, 0.84, 0.83: at z0 >= 0.8 the excess is within the uncertainty of the white part, at z0 <= 0.7
  and in the lowest band it is not (table in `reports/nn_sigma8/report.md`, last section).

**Where the work stood before the paper:**

- *sigma_8 from the ten narrow maps (z0 = 0.1 to 1.0)*: done on the training area, the held-out area (released by
  the user on 2026-12-02), all three areas, the whole sky and the sky outside DESI, with the deep fields cut out of
  the spectra (`spectra.py --nhits-max 18`, the default) and the response from all three areas (alpha = -1.52 +-
  0.12). Report: first section of `reports/nn_sigma8/report.md`, with all commands. Headline (no penalty, z0 = 0.3
  to 1.0, simple weights with the full covariance): DESI footprint 0.740 +- 0.029, whole sky 0.772 +- 0.024 (0.786
  +- 0.019 with the response set to zero beyond z0 + 1), fiducial 0.814. **Waiting for the user's verdict on the
  comparison of the areas** (map x kappa on the held-out area is 0.89 +- 0.07 of the training area; everything else
  agrees).
- *Refined maps* (`lam0ft2_s0`, `lam3ft2_s0`: 300 further steps, user's request of 2026-12-01): whole chain repeated.
  The means move by under 0.01 and the signal to noise does not change (paragraph "Refined maps" of the same
  report; `data/ft2/`, `figures_ft2/`). The first maps stay the reference.
- *Three windows above z = 1* (set `prodh`, z0 = 1.5, 2.0, 2.5, sigma_z = 0.375): trained, evaluated, response
  measured to z = 3.3. Section "Three windows above z = 1" of `reports/nn_prod/report.md`. Main caveat: at z0 = 2.5
  (and at 2.0 on the held-out area) the response outside the training area is a quarter smaller and 0.13 lower in
  redshift, so the response of these windows has to be taken from the validation and held-out areas.

**Not done, and not asked for yet** (candidates for the next step; ask the user):

- sigma_8 for the three new windows: not wanted (user, 2026-12-03); the whole-sky maps and spectra exist;
- the poor chi2 of the whole-sky fits at z0 = 0.8 to 1.0 (61 to 64 for 36 to 39 data; not from the deep fields);
- a mask of anomalous patches outside the DESI footprint (the list exists only inside);
- the high point at z = 2.5 in the response of the z0 = 2.5 maps;
- the normalisation question (auto-spectrum signal 1.2 to 1.6 times the square of the response against DESI):
  parked by the user on 2026-12-01.

**Data that is not in git** (copy back to rerun the local fits): `$PROJ_DIR/SphereXPump_data/nn_prod/spectra/`
(`spectra_prod_<area>.npz`, `..._<area>_ft2.npz` and `spectra_prod_all_tgt.npz` -> `reports/nn_sigma8/data/`; `.../nn_prodh/spectra/` the same for `spectra_prodh_sky.npz` and `_skyout.npz`; `.../nn_prodh/lowres_256.npz` -> `lowres_256_prodh.npz`), `.../nn_prod/spectra_nocut/`,
`.../nn_prod/xkern_all/` (-> `reports/nn_sigma8/data/xkern_all/`, and the ten narrow files also ->
`reports/nn_prod/data/xkern_h/`), `.../nn_prod/xkern_ft2/` (-> `reports/nn_sigma8/data/xkern_ft2/`),
`.../nn_prodh/runs/xkern35/` (-> `reports/nn_prod/data/xkern_h/`), `.../nn_prod/lowres_256.npz`. Runs and targets
of all three sets: `.../nn_prod/`, `.../nn_prodw/`, `.../nn_prodh/`.

**Whole-sky maps:** `$PSCRATCH/spherex_ls/nn/prod/sky/` (`scripts/nn_sky_prep.sh`, then `scripts/nn_sky.sh`; 15
minutes in the debug queues; `map_<ztag>_<run>.npy` for the four runs of every narrow window). Scratch is purged
after some weeks without access: the maps can be remade from the runs on project storage.

**Queues (lessons of 2026-12-02).** The debug queues (`-q debug`, 30 minutes, GPU jobs of up to 8 nodes, five
submitted jobs per user, two CPU debug jobs run at a time) start within minutes: use them for everything that fits.
In the regular queue only two pending jobs of a user gain age priority at a time, so submit few jobs, each as large
as it has to be. Premium is enabled for `anze` on m4895 (`sbatch -q premium`, or `scontrol update jobid=<id>
qos=premium` for a pending job; `gpu_premium` is refused): twice the regular rate, five submitted jobs. 724 of
2,000 GPU node-hours were left on 2026-12-02 before the last training jobs (about 180 node-hours at the regular
rate, charged double).

To train again (examples of the last round; a window that fails in a job with several windows does not stop the
others, the job then ends with exit code 1 and the log names the window):

    NAME=prod STAGES="lam0ft2 lam3ft2" FT2=300 MIN2=54 WINDOWS="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0" sbatch -N 80 -t 01:58:00 --export=ALL scripts/nn_prod.sh
    NAME=prodh ALLW="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.5 2.0 2.5" DZMIN=0.75 WINDOWS="1.5 2.0" STAGES="lam0ft lam3ft" FT=200 MIN1=36 sbatch -N 16 -t 01:20:00 --export=ALL scripts/nn_prod.sh
    NAME=prodh ALLW="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.5 2.0 2.5" RUNS=lam0ft_s0,lam3ft_s0 sbatch -N 4 --export=ALL scripts/nn_prod_eval.sh
    NAME=prodh ZMAX=3.5 OUT=xkern35 SPLITS=train,val,test,all WINDOWS="1.5 2.0 2.5" sbatch -N 1 --export=ALL scripts/nn_xkernel.sh

While training jobs wait or run from the checkout, pull only commits that leave the training code (`train.py`,
`model.py`, `sht.py`, `common.py`) alone.

**sigma_8 on the maps below z = 1** (user, 2026-12-01): first version done on the maps as they were. Code:
`spherexpump/nn/spectra.py` (NaMaster, on NERSC: `NSIM=200 sbatch -q debug -t 00:30:00 scripts/nn_spectra.sh`, 18
minutes), `spherexpump/nn/sigma8.py` and `scripts/make_sigma8_plots.py` (local; set `OMP_NUM_THREADS=4` when several
fits run side by side). Report with numbers, figures and all commands: `reports/nn_sigma8/report.md`. Training and
validation areas only. Decision of the user: the sigma_8 to trust is the one from the lensing cross-spectrum and the
auto-spectrum of the map; the mismatch with the DESI-normalised response is left for later. The covariance of
sigma_8 between windows is in (joint realisations of the spectra of all windows; a fit with 200 + 400 realisations
takes 25 minutes at 5 threads). Nothing local is running.

The second round (four wide windows of `prodw`, z0 = 1.2 to 1.8) is finished and stays as a record: section "Wide
windows above z = 1" of `reports/nn_prod/report.md`. Plan for sigma_8: `docs/SIGMA8_PLAN.md`.

| what | where |
|---|---|
| maps per window | `$PSCRATCH/spherex_ls/nn/prodw/runs/<ztag>_lam0ft_s0` (no penalty), `<ztag>_lam3ft_s0` (penalty); z0 = 0.1 to 1.0 are links into `prod`, 1.2 to 1.8 are new |
| copy on project storage | `$PROJ_DIR/SphereXPump_data/nn_prodw/` (1.2 GiB): the twelve new runs, the four wide targets, `target.json`, `target_kernels.npz`, the `bandeval` and `xkernel_fit` files. `blocks.npz` is the one of `nn_prod` |
| local result files | `reports/nn_prod/data/bandeval_w/` (scores and leak, fourteen windows), `reports/nn_prod/data/xkern/` (kernel fits and response, fourteen windows) |

To remake the local figures and numbers:

    T=$(mktemp -d); python scripts/make_prod_plot.py reports/nn_prod/data/bandeval_w $T "lam0ft_s0=no penalty,lam3ft_s0=penalty λ = 3"
    cp $T/prod_01_scores.png reports/nn_prod/figures/prod_07_scores_wide.png; cp $T/prod_02_leak.png reports/nn_prod/figures/prod_08_leak_wide.png
    python scripts/make_xkernel_plot.py reports/nn_prod/data/xkern reports/nn_prod/figures      # also: ... "<runs>" val lin, ... train all
    git checkout -- reports/nn_prod/data/xkern/tracers_train.json reports/nn_prod/data/xkern/tracers_val.json reports/nn_prod/figures/prod_05_tracers.png
    python -m spherexpump.nn.response reports/nn_prod/data/xkern --splits train,val             # and --bands all
    python scripts/make_response_plot.py reports/nn_prod/data/xkern reports/nn_prod/figures     # and ... "<runs>" val

The `git checkout` line: the tracer comparison of the report is from the z0 = 1.0 fit file (l <= 918);
`make_xkernel_plot.py` takes the file with the largest lmax, now z0 = 1.8, and overwrites it. The evaluation job of
`prodw` held only `lam0ft_s0` and `lam3ft_s0`, hence the run list given to `make_prod_plot.py`.

To copy further runs of `prodw` to project storage (`--no-links` leaves out the links into `prod`):

    cd $PSCRATCH/spherex_ls/nn/prodw && rsync -a --no-links --prune-empty-dirs --include="*/" --include=model.pt \
      --include=best_params.npy --include=config.json --include=final.json --include=history.json \
      --include="bandeval_*.json" --include="xkernel_fit_*.npz" --exclude="*" runs $PROJ_DIR/SphereXPump_data/nn_prodw/

**Released by the user on 2026-12-02:** whole-sky maps and the held-out (test) area; both are in use.

**Questions open for the user.** From `docs/SIGMA8_PLAN.md`, section 7: far tail of the response free or zero beyond
z0 + 1; prior on the scale of the LRG and BGS points; which map per window, with or without the penalty. New with the
wide windows: their response has a tail to high redshift (z0 = 1.2: 0.28 of the peak at z = 2.0, target 0.06), and
from z = 2.4 up that tail exists only through the magnification correction; the maps of z0 = 1.6 and 1.8 differ by
0.07 in the mean redshift of the response; the quasar grid of the response ends at z = 2.9.

**Code on NERSC:** the checkout `$PROJ_DIR/SphereXPump` was pulled to the head of `main` on 2026-12-01 (the jobs of
the wide windows ran from c959e77). Pull it after every push when no job is running from it.

**2026-11-26: the SPHEREx cubes are now read from `/global/cfs/cdirs/cosmo/staging/spherex/dr1/hips5_cube/hips_20261026/Norder5`**
(`config.SPHEREX_ROOT`); the copy on the other user's scratch is gone. The new files reproduce the cached spectra of the
set `lrg` exactly (four tiles compared). Details: "In flight" part of `NN_TODO.md`.

**2026-11-26: production is done for all fifteen windows on the set `prod`** (`reports/nn_prod/report.md`). Per window
the maps are the runs `<ztag>_lam0ft_s0` (no penalty) and `<ztag>_lam3ft_s0` (penalty) in
`$PSCRATCH/spherex_ls/nn/prod/runs/`; a copy of everything needed to remake them is in
`$PROJ_DIR/SphereXPump_data/nn_prod/`. Scripts: `scripts/nn_targets.sh` (targets), `nn_prep.sh` (cache), `nn_prod.sh`
(training, three stages), `nn_prod_eval.sh` (scores and leak), `nn_prod_kernel.sh` (kernels). Open items: top of the
"In flight" part of `NN_TODO.md`.

## 1. Where the code is

| copy | path | note |
|---|---|---|
| working copy | `/home/anze/Dropbox/work/SphereXPump` (git, branch `main`) | remotes: `origin` = `git@github.com:slosar/SphereXPump.git` (private), `nersc` = the bare repository below |
| NERSC, bare repository | `$PROJ_DIR/SphereXPump.git` | receives `git push nersc main` from the working copy (through the ssh master; NERSC needs no GitHub login) |
| NERSC, jobs run from here | `$PROJ_DIR/SphereXPump` = `/global/cfs/cdirs/m4895/users/anze/SphereXPump` | a git checkout of the bare repository; `logs/` and the large result arrays in it are untracked |
| NERSC snapshot | `$PROJ_DIR/SphereXPump_nn1` | frozen on 2026-11-23 for the architecture runs; can go once the user says so |
| NERSC snapshot | `$PROJ_DIR/SphereXPump_prod` | what the v1 product jobs ran from |

To bring code to NERSC: commit, then

    git push origin main && git push nersc main
    ssh nersc 'cd $PROJ_DIR/SphereXPump && git pull --ff-only && git status --short | head'

Not while a job is running from the checkout, unless the commit only adds files. Do not rsync code into the
checkout: a run stores the commit it ran from (`code` in `config.json`), and `+changes` there means the code is not
the commit. After a pull, `sbatch scripts/nn_selftest.sh`.

The result arrays over 5 MB of `reports/nn_z0500/data/` are not in git (`.gitignore`); copies:
`$PROJ_DIR/SphereXPump_data/nn_lrg/report_data/` and the working copy.

NERSC access: host alias `nersc` only; check the master with `ssh -O check nersc-ctrl`; if it
is gone the user runs `ssh -fN nersc-ctrl`. Accounts: `m4895` (CPU), `m4895_g` (GPU).

## 2. Environments

- CPU stages (`nn-target`, `nn-aux`, `nn-sigma`, `nn-cache`, `nn-collect`, `patches`):
  `scripts/env.sh` (`$PY`, the tomoilc environment, read-only).
- GPU stages: `scripts/nn_env.sh` (`$PYNN` = `$PROJ_DIR/envs/spxnn/bin/python`: a venv on the
  NERSC module `pytorch/2.8.0` with cupy, healpy, fitsio, mpi4py and almond from
  `$PROJ_DIR/almond`; how it was made: `$PROJ_DIR/envs/spxnn_create.log`). No CAMB there.
- Local (plots, fits that need CAMB): the user's anaconda python with camb 2.0.4, healpy,
  astropy, matplotlib.

## 3. Where the data are

Everything under `$PSCRATCH` is purgeable (NERSC removes files not touched for some weeks).

| what | path | size | to make it again |
|---|---|---|---|
| v1 product (LS + DESI on SPHEREx pixels) | `$PSCRATCH/spherex_ls/v1/` | 579 GiB | `scripts/prod_A.sh`, `prod_B.sh` (`docs/PIPELINE.md`) |
| training set `lrg` | `$PSCRATCH/spherex_ls/nn/lrg/` | 178 GiB + runs | `sbatch scripts/nn_prep.sh` (2 CPU nodes, 4 min; finished tiles are skipped) |
| — blocks, split, targets | `blocks.npz`, `target.json`, `target_z0300/0500/0800.npz` | small | `nn-target`; **the split depends on the random seed 1 and the LRG randoms, and is reproduced exactly by the code** |
| — spectra cache | `spec/`, `aux/`, `stat/`, `sigma.npz`, `baux.npy`, `rms.npy`, `stars.npy` | 178 GiB | `nn-aux`, `nn-sigma`, `nn-cache`, `nn-collect` |
| — runs | `runs/<ztag>_<run>/` (`config.json`, `history.json`, `final.json`, `model.pt`, `best_params.npy`, `map.npy`, `rows.npy`) | 6 GiB | one run: 8 GPU nodes, 23 to 40 min |
| — whole-sky maps, lensing | `sky/` | 1.5 GiB | `sbatch scripts/nn_sky.sh` |
| — list of anomalous patches | `patches/` | 1.2 GiB | `sbatch scripts/nn_patches.sh` (4 CPU nodes, 4 min) |
| — tracer bias | `bias/bias_<tracer>.npz` | small | `sbatch scripts/nn_bias.sh` (1 GPU node) |
| job logs | `$PROJ_DIR/SphereXPump/logs/` | | |

**Copy on project storage (made 2026-11-24, not purged):**
`$PROJ_DIR/SphereXPump_data/nn_lrg/` (465 MiB) holds, for all 53 runs up to that date,
`config.json`, `final.json`, `history.json`, `model.pt`, `best_params.npy`, and from the set
`blocks.npz`, `sigma.npz`, `target*.npz`, `target.json`, `stars.npy`, `baux.npy`, `rms.npy`,
and the patch list (`bad_mask_nside64.npy`, `bad_patches.csv`, `bad_groups.csv`,
`pixels.npz`, `summary.json`). With these and the spectra cache every map can be made again
without training. To refresh it after new runs:

    cd $PSCRATCH/spherex_ls/nn/lrg && rsync -a --prune-empty-dirs --include="*/" --include="model.pt" \
      --include="best_params.npy" --include="config.json" --include="final.json" --include="history.json" \
      --exclude="*" runs $PROJ_DIR/SphereXPump_data/nn_lrg/

Local copies of all small result files are in `reports/nn_z0500/data/` (the per-run
`history.json` / `final.json`, the analysis, kernel, lensing, patch and bias files). The
figures of the report are made from that directory alone.

Not copied anywhere else: the v1 product and the spectra cache (too large; the user has not
decided on a copy to project storage).

**CMB lensing (2026-11-30, `spherexpump/nn/kappa.py`, `scripts/nn_kappa.sh`).** ACT DR6 (release v1, `baseline`,
`/global/cfs/cdirs/act/www/dr6_lensing_v1`) and Planck PR4 (`$CFS/cmb/data/planck2020/PR4_lensing`, simulation inputs
in the FFP10 files) are prepared in one form in `$PSCRATCH/spherex_ls/kappa/<act_dr6|planck_pr4>/`: `kappa_alm.npy`
(equatorial, l <= 2048), `mask.npy` (NSIDE 2048 NESTED; use > 0.99 for ACT, > 0.9 for Planck), `sims/rec_NNNN.npy` and
`sims/inp_NNNN.npy` (400 and 480 pairs, complex64), 13 and 17 GB. On scratch only: remaking takes 20 minutes
(`sbatch scripts/nn_kappa.sh`). Every analysis has to measure its transfer function per band from the simulation
pairs with its own mask (`kappa.transfer`): 1.00 for ACT, but 0.91 for Planck on the equatorial overlap with DESI
(0.98 over the whole Planck mask). ACT x Planck is not a clean check: the two reconstructions share CMB modes and
their cross-spectrum has a noise term.

## 4. The chain, in order

    cd $PROJ_DIR/SphereXPump
    sbatch scripts/nn_prep.sh                                         # training set
    TRACER=BGS_BRIGHT Z0=0.3 SIGMA=0.05 sbatch --export=ALL scripts/nn_target.sh    # one more target on the same blocks
    # one training run of the chosen configuration (regular queue: it needs 39 min, the debug queue allows 30)
    RUN=wc_nobit_s0 MIN=47 EXTRA="--block conv3 --nfeat 32 --width 32,64,64,64 --stars 0 --outlier 0 --seed 0" \
        sbatch -q regular -N 8 -t 00:50:00 --export=ALL scripts/nn_train.sh
    RUNS=... sbatch --export=ALL scripts/nn_analyze.sh                # scores with jackknife errors
    RUNS=... sbatch --export=ALL scripts/nn_kernel.sh                 # redshift kernels from DESI slices
    RUNS=... sbatch --export=ALL scripts/nn_sky.sh                    # whole sky + Planck lensing
    sbatch scripts/nn_patches.sh                                      # list of anomalous patches
    sbatch scripts/nn_bias.sh                                         # slice spectra of the DESI tracers

Then locally (copy the small files from `runs/`, `sky/`, `patches/`, `bias/` into
`reports/nn_z0500/data/` with scp):

    python scripts/make_nn_plots.py reports/nn_z0500/data reports/nn_z0500
    python -m spherexpump.nn.bias fit reports/nn_z0500/data/bias                    # writes spherexpump/nn/desi_bias.json
    python scripts/make_bias_plots.py spherexpump/nn/desi_bias.json reports/nn_z0500 reports/nn_z0500/data/gauss/kernel_fit_z0500.npz
    python scripts/make_arch_plot.py reports/nn_z0500                               # nn_15_architecture.png

Run names: `<ztag>_<run>`, e.g. `z0500_wc_nobit_s1`. `wc` = wide + 3 x 3 (the chosen
configuration); `_nobit` without the OUTLIER bit; `_own` with own per-channel flags; `_chi2`
with the per-pixel chi2 inputs; `_s<seed>`. Runs made before 2026-11-23 afternoon fed the
OUTLIER bit unless named `cnn` or `shuffle` (`config.json` of the run says: `outlier`).

## 5. Jobs in flight

See the end of `NN_TODO.md` ("In flight"), which is updated whenever something is submitted
or collected. `squeue --me` and `sacct -u $USER -S <date> -X` on NERSC show the truth.

Queue notes, the short version (2026-12-02): priority = base of the queue + one point per minute of waiting, but only
two pending jobs of a user gain age at a time; nothing of ours was backfilled in 18 hours on 2026-12-01; premium has to
be enabled per user in Iris. So submit few jobs.

Queue notes (seen on 2026-11-24): the GPU partition was full, a 1-node debug job waited about
two hours and 8-node regular jobs longer. Seen on 2026-11-30 and 12-01: a 32-node job of 2 h 20 min in `gpu_regular`
waited 24 h 47 min. The priority is the base of the queue plus one point per minute of waiting (fair-share has no
weight); the base of `gpu_debug` is 1440 above `gpu_regular`, so every new debug job is ahead of a regular job
younger than 24 h. Jobs of 8 to 16 nodes and at most 2 h were backfilled within 20 to 60 minutes on the evening of
2026-11-30, the 32-node job never: for work of this size, one job of 8 nodes per window is likely to start sooner.
`gpu_premium` has a base 5761 higher (charge not checked). Slurm shows a maintenance reservation over all nodes
from 2026-12-16 06:00 to 2026-12-23 06:00 (Pacific time): nothing runs then, and scratch files
keep ageing towards the purge.

## 6. Things that went wrong before (so they need not again)

- **Inline python through ssh breaks on quoting.** Write the script locally, `scp` it to
  `$PSCRATCH`, run it with `bash -l`, delete it.
- **Scripts run outside the repository need `PYTHONPATH=$PROJ_DIR/SphereXPump`.**
- **The chosen configuration does not fit the debug queue**: 300 steps take 39 min on 8 nodes
  (7.7 s per step). Use `-q regular -t 00:50:00` and `MIN=47`.
- **Seed scatter.** One seed is not enough to compare two models: the baseline scatters by
  0.013 on validation, the chosen configuration by 0.003. Always three seeds.
- **Models are compared on validation only.** The test area is looked at once, for the model
  that is chosen (user's rule).
- **Test scores of single seeds are unstable** because of two patches (IRC+10216, Jupiter);
  the mask of `patches.py` is not applied yet.
- **Redshift windows compared with theory must be smooth (Gaussian), not top-hat** (user,
  2026-11-24). For top-hat slices CAMB's source-window spectra depend on how the table is
  padded and disagree with a Limber integral by up to 1.6 at l = 1000; for Gaussian windows
  CAMB and Limber agree to 0.3% at l >= 150 (details in `docs/NN.md`, bias section).
  `kernel.py` uses Gaussian windows too since 2026-11-24 (sigma 0.01); kernel files in
  `runs/` and `runs/variants/` from before that hold top-hat slices and are still read. With
  overlapping windows the shot noise of every pair of windows must be subtracted, not only
  the diagonal.
- **The shot noise of the DESI tracers is not exactly Poisson** (ELG 1 to 4% below) and LRG have
  extra white power: auto-spectra are fitted with a free white term (`bias.py`, `shot`).
  Without it b moves by 3 to 8% and depends on the range of k.
- **Inputs that are constant along wavelength and large slow the training.** The per-pixel chi2
  inputs (`--chi2`) left all three seeds unconverged at step 300 (validation 0.53 to 0.73
  against 0.75). A lower score from a new input can be an optimisation effect: compare the
  train scores and the curves (`nn_14_flag_inputs.png`) before concluding anything.
- **CAMB's galaxy counts follow cold dark matter + baryons**, `get_matter_power_interpolator`
  gives total matter by default: 0.9% in power.
- **Completeness from randoms per NSIDE-2048 pixel is noisy.** Sums of c^2 must have the
  Poisson term of the randoms removed (`bias.py`) or use the NSIDE-512 average (`target.py`).
- **The OUTLIER bit is not a clean input** (it shows the SOURCE mask, which is made from
  external catalogues including the Legacy Surveys). `--outlier 0` is the default. The cache
  background still leaves out the OUTLIER pixels.
- **`ModuleNotFoundError: spherexpump`** in a script under `scripts/`: it needs the
  `sys.path.insert` line at the top (see `scripts/nn_patch_identify.py`).
