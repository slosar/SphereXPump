# State of the network work and how to recover

Updated 2026-12-01. This file is the place to start after any interruption. Method:
`docs/NN.md`. Results: `reports/nn_z0500/report.md`. Open items: `NN_TODO.md`. Overview of the
state, of all tests and of the plan: `docs/STATUS.md` (2026-11-25).

## 0. Start here (state on 2026-12-02, 00:20 PST)

Everything is committed and pushed (`origin` and `nersc`). A restart of the local machine loses only the background
watcher of the jobs and whatever local fit was running (both are restarted with the lines below). History with all
numbers: "In flight" part of `NN_TODO.md` (third round). Decisions of the user are listed there too.

**Four jobs are queued on NERSC** (state 2026-12-02 00:20 PST; `scripts/nn_prod.sh`; repackaged that night, see
below). Done already: `lam0_s0` with 600 steps for z0 = 1.5 and 2.0 (jobs 62363740, 62363742, 1 h 43 min each).

| what | job | nodes, limit | set | runs it makes |
|---|---|---|---|---|
| (a) new window z0 = 2.5: stage `lam0`, 600 steps | 62363744 | 8, 1 h 58 min | `prodh` | `z2500_lam0_s0` |
| the same window, `lam0ft` + `lam3ft`, 200 steps each, afterok on 62363744 | 62363745 | 8, 1 h 20 min | `prodh` | `z2500_lam0ft_s0`, `z2500_lam3ft_s0` |
| (a) new windows z0 = 1.5 and 2.0, `lam0ft` + `lam3ft`, 200 steps each | 62405273 | 16, 1 h 20 min | `prodh` | `<ztag>_lam0ft_s0`, `<ztag>_lam3ft_s0` |
| (b) refinement of the ten narrow windows z0 = 0.1 to 1.0, side by side: 300 further steps for each of the two maps | 62405272 | 80, 1 h 58 min | `prod` | `<ztag>_lam0ft2_s0` (from `lam0ft_s0`, no penalty), `<ztag>_lam3ft2_s0` (from `lam3ft_s0`, penalty) |

**Whole sky and held-out area (user, 2026-12-02; decisions in the "In flight" part).** Submitted 01:20 PST, all in the
debug queues:

| job | script | what | output |
|---|---|---|---|
| 62408414 | `nn_sky_prep.sh` (CPU) | tiles inside the ACT or Planck lensing mask, Gaia stellar density | `$PSCRATCH/spherex_ls/nn/prod/sky/tiles.npy`, `star_map_nside128.npy` |
| 62408415 | `nn_sky.sh` (8 GPU nodes, afterok on the prep) | the ten narrow windows, both maps, applied to all those tiles in one pass | `prod/sky/map_<ztag>_<run>.npy`, `valid.npy`, `nhits.npy`, `rms.npy` |
| 62408416 | `nn_xkernel.sh` (3 GPU nodes; `NAME=prodw OUT=xkern_all SPLITS=train,val,test,all`) | response on every area and on all three together | `prodw/runs/xkern_all/xkernel_fit_<ztag>.npz` |
| 62408417, 62408419, 62408420 | `nn_spectra.sh` (CPU; `NAME=prod AREA=train / test / all`) | spectra per area of the DESI footprint | `prod/runs/spectra/spectra_prod_<area>.npz` |

Next, when 62408415 is done: `NAME=prod AREA=sky TAG=_sky NSIM=200 sbatch -q debug -t 00:30:00 --export=ALL
scripts/nn_spectra.sh` and the same with `skyout` (the whole sky, and the sky outside the DESI footprint). Then
locally: copy the `xkernel_fit` files of `xkern_all` to `reports/nn_sigma8/data/xkern_all/` and the spectra files to
`reports/nn_sigma8/data/`; `python -m spherexpump.nn.response <xkern_all> --splits train,val,test` and `--splits
all`; the sigma_8 fits per area with the response of all areas; the comparison of training area, held-out area and
whole sky (the user's test: if map x kappa and the auto-spectra agree, this stage is finished).

**Premium queue (user, 2026-12-02: go with all premium).** Not possible yet: the QOS `gpu_premium` is not enabled for
user `anze` on `m4895_g` (`sbatch: Invalid qos specification`; `sacctmgr show assoc user=anze account=m4895_g
format=qos` has no premium). The PI or a PI proxy enables it per user in Iris (iris.nersc.gov, project m4895, the
user's row, "Premium" for the GPU allocation). Once it is on (check with the `sacctmgr` line), move the four jobs
(the limit is five submitted premium jobs per user):

    for j in 62363744 62363745 62405272 62405273; do ssh nersc "scontrol update jobid=$j qos=gpu_premium"; done

Cost: premium is charged twice the regular rate (four times once the project has used 20% of its allocation on
premium). The four jobs are about 180 node-hours at the regular rate; 724 of 2,000 GPU node-hours were left on
2026-12-02.

**Why repackaged.** Only two pending jobs of a user gain age priority at a time, in the order of submission among the
jobs that are eligible (seen on 2026-12-02: 12 of 14 pending jobs had no age after 10 to 18 hours). With one job per
window the sixteen jobs would have been served two at a time, about 15 hours per pair, and none was backfilled. So:
few jobs, each as large as it has to be. The ten 8-node refinement jobs (62379707 to 62379729) and the continuation
jobs 62363741 and 62363743 were cancelled and replaced by 62405272 and 62405273.

Watch (background command; it ends when all are done or one has failed):

    J=62363744,62363745,62405272,62405273
    ssh -O check nersc-ctrl                       # if it is gone, the user runs: ssh -fN nersc-ctrl
    ssh nersc "squeue --me; sacct -j $J -X -o jobid,state,start,elapsed"
    while true; do out=$(ssh nersc "sacct -j $J -X -n -o jobid,state,elapsed" 2>/dev/null); \
      n=$(echo "$out" | grep -c "PENDING\|RUNNING\|COMPLETING\|REQUEUED"); \
      if [ -n "$out" ] && [ "$n" = 0 ]; then echo "$out"; break; fi; \
      if echo "$out" | grep -q "FAILED\|TIMEOUT\|NODE_FAIL\|OUT_OF_ME"; then echo "$out"; break; fi; sleep 600; done

If 62363744 fails, 62363745 never starts: cancel it and resubmit both (lines in the "In flight" part). To resubmit
the others:

    NAME=prod STAGES="lam0ft2 lam3ft2" FT2=300 MIN2=54 WINDOWS="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0" sbatch -N 80 -t 01:58:00 --export=ALL scripts/nn_prod.sh
    NAME=prodh ALLW="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.5 2.0 2.5" DZMIN=0.75 WINDOWS="1.5 2.0" STAGES="lam0ft lam3ft" FT=200 MIN1=36 sbatch -N 16 -t 01:20:00 --export=ALL scripts/nn_prod.sh

(add `-q premium` once it is enabled). In a job with several windows a window that fails does not stop the others;
the job then ends with exit code 1 and the log names the window. While jobs wait or run, pull to the NERSC checkout
only commits that leave the training code (`train.py`, `model.py`, `sht.py`, `common.py`) alone.

**When (a) is done:** `NAME=prodh ALLW="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.5 2.0 2.5" RUNS=lam0ft_s0,lam3ft_s0
sbatch -N 4 --export=ALL scripts/nn_prod_eval.sh`; the response with the quasar grid extended to z = 3.4:
`NAME=prodh ZMAX=3.5 OUT=xkern35 WINDOWS="1.5 2.0 2.5" sbatch -N 1 --export=ALL scripts/nn_xkernel.sh` (the window maps
are made again in the new `OUT`); then figures and a report section as for the wide windows of `prodw`.

**When (b) is done:** validation scores of the new runs against the old ones (last lines of
`logs/spx_nnp-62405272_z<z0>_lam0ft2_s0.out` and `..._lam3ft2_s0.out`; old scores in the "In flight" part). If they are
kept: evaluation (`NAME=prod RUNS=lam0ft2_s0,lam3ft2_s0 TAG=_ft2 WINDOWS="0.1 ... 1.0" sbatch -N 3 scripts/nn_prod_eval.sh`),
response (`scripts/nn_xkernel.sh` with `RUNS=lam0ft2_s0,lam3ft2_s0` and an own `OUT`), spectra
(`RUNS=lam0ft2_s0,lam3ft2_s0 NAME=prod TAG=_ft2 sbatch -q debug -t 00:30:00 scripts/nn_spectra.sh`; `prod` holds the
runs, `prodw` and `prodh` only link the first ones), and the sigma_8 fits again. Copy the new runs to project storage
(rsync line below).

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

**Not to be started without the user:** whole-sky maps (`sky.py apply`), which wait for the user's choice of the
map per window; anything on the test area.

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
