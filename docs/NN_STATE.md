# State of the network work and how to recover

Updated 2026-11-30. This file is the place to start after any interruption. Method:
`docs/NN.md`. Results: `reports/nn_z0500/report.md`. Open items: `NN_TODO.md`. Overview of the
state, of all tests and of the plan: `docs/STATUS.md` (2026-11-25).

## 0. Start here (state on 2026-11-30, 13:45 PST)

Everything is committed and pushed (`origin` and `nersc`); the working tree is clean. A restart of the local machine
loses only the background watcher of the jobs. The history of the second round, with all numbers and decisions:
"In flight" part of `NN_TODO.md`. Plan for sigma_8: `docs/SIGMA8_PLAN.md`.

**Waiting on three jobs** (submitted 2026-11-30 01:31 PST, all pending at 13:45 PST; the GPU partition is full):

| job | script | what | state |
|---|---|---|---|
| 62284674 | `nn_prod.sh`, 32 GPU nodes, 2 h 20 min | set `prodw`, wide windows z0 = 1.2, 1.4, 1.6, 1.8, stages `lam0_s0`, `lam0ft_s0`, `lam3ft_s0` | pending, priority |
| 62287912 | `nn_prod_eval.sh`, 4 nodes | scores and leak of all fourteen windows of `prodw` | after 62284674 (afterok) |
| 62287913 | `nn_xkernel.sh`, 1 node | multi-tracer kernel of the four wide windows | after 62284674 (afterok) |

If 62284674 fails, the two others never start (`afterok`): cancel them, find the cause in
`logs/spx_nnp-62284674*.out`, and resubmit with the lines in the headers of the three scripts.

**1. Check the master and the queue, restart the watcher** (background command; it ends when the jobs do):

    ssh -O check nersc-ctrl                       # if it is gone, the user runs: ssh -fN nersc-ctrl
    ssh nersc 'squeue --me; sacct -j 62284674,62287912,62287913 -X -o jobid,jobname,state,start,elapsed'
    while true; do out=$(ssh nersc 'sacct -j 62284674,62287912,62287913 -X -n -o jobid,state,elapsed' 2>/dev/null); \
      n=$(echo "$out" | grep -c "PENDING\|RUNNING\|COMPLETING\|REQUEUED"); \
      if [ -n "$out" ] && [ "$n" = 0 ]; then echo "$out"; break; fi; \
      if echo "$out" | grep -q "62284674.*\(FAILED\|TIMEOUT\|CANCELLED\|NODE_FAIL\|OUT_OF_ME\)"; then echo "$out"; break; fi; \
      sleep 300; done

**2. When the three jobs are done** (agreed with the user; none of this uses the test area):

    # training: all twelve runs finished, validation scores
    ssh nersc 'bash -lc "cd \$PROJ_DIR/SphereXPump && tail -30 logs/spx_nnp-62284674.out | cut -c1-220; grep -L wrote logs/spx_nnxk-62287913_z*.out"'
    # small result files; the files of prodw go to their own directory, the fifteen of prod stay as the record
    mkdir -p reports/nn_prod/data/bandeval_w
    scp 'nersc:/pscratch/sd/a/anze/spherex_ls/nn/prodw/runs/bandeval_z*_prod.json' reports/nn_prod/data/bandeval_w/
    scp 'nersc:/pscratch/sd/a/anze/spherex_ls/nn/prodw/runs/xkern/xkernel_fit_z1[2468]00.npz' reports/nn_prod/data/xkern/
    python scripts/make_prod_plot.py reports/nn_prod/data/bandeval_w <figure directory>     # scores and leak, 14 windows
    python scripts/make_xkernel_plot.py reports/nn_prod/data/xkern reports/nn_prod/figures  # see the header for the arguments
    python -m spherexpump.nn.response reports/nn_prod/data/xkern --splits train,val         # alpha and corrected response
    python scripts/make_response_plot.py reports/nn_prod/data/xkern reports/nn_prod/figures

`make_prod_plot.py` writes `prod_01_scores.png` and `prod_02_leak.png`: give it a directory or rename the output so
that the figures of the fifteen narrow windows in `reports/nn_prod/figures/` are not overwritten. The response and
kernel scripts read every `xkernel_fit_z*.npz` of the directory, so they redo the ten narrow windows together with the
four wide ones; check that alpha does not move (-1.61 +- 0.14 training area, anchor = penalised narrow maps of
z0 <= 0.9, which the new files do not change). Then: section for the wide windows in `reports/nn_prod/report.md`,
`NN_TODO.md` and this file brought up to date, memory file updated, and the new runs copied to project storage (as
for `prod`: per run `config.json`, `final.json`, `history.json`, `model.pt`, `best_params.npy`, and the set files, to
`$PROJ_DIR/SphereXPump_data/nn_prodw/`; rsync line in section 3).

**3. Not to be started without the user:** the smooth model of the response and the sigma_8 fit (plan only);
whole-sky maps (`sky.py apply`), which wait for the user's choice of the map per window; anything on the test area.

**Questions open for the user** (`docs/SIGMA8_PLAN.md`, section 7): far tail of the response free or zero beyond
z0 + 1; prior on the scale of the LRG and BGS points; which map per window, with or without the penalty.

**Code on NERSC:** the checkout `$PROJ_DIR/SphereXPump` is at c959e77 (the queued jobs run from it); the bare
repository has the later commits, which change only `scripts/make_prod_plot.py` and documentation. Pull the checkout
when no job is running from it.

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

Queue notes (seen on 2026-11-24): the GPU partition was full, a 1-node debug job waited about
two hours and 8-node regular jobs longer. Slurm shows a maintenance reservation over all nodes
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
