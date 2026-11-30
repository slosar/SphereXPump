# SphereXPump

Legacy Surveys DR11 sources and DESI DR1 redshifts filed under the full-resolution SPHEREx DR1
pixels (HEALPix NSIDE 16384, 12.9"), one file per SPHEREx HiPS tile, for training local models
on the SPHEREx spectral cube (labels: galaxy density per redshift bin and stars).

Origin and plan: `docs/HANDOFF.md` (brief written from the parent project `SourceLessPhotoZ`).
Where things stand, what was tested and what comes next: `docs/STATUS.md`.

## The product

`/pscratch/sd/a/anze/spherex_ls/v1/` on NERSC (scratch: purged after weeks of no access; copy
to CFS if it should last).

- `tiles/tile_NNNNN.h5`: for SPHEREx tile NNNNN (the cube `Norder5/Dir*/NpixNNNNN_cube.fits`),
  every DR11 source in it sorted by image pixel `(y, x)` with fluxes, photo-z and the DESI
  redshift where there is one; the DESI redshifts of the tile (also those with no DR11
  source); coverage maps from the DR11 randoms on 4 x 4 pixel cells.
- `index.h5`: per-tile summary, the image layout, the inputs and diagnostics.

Format: `docs/DATA_FORMAT.md`. Pipeline and design choices: `docs/PIPELINE.md`. Numbers,
checks and plots: `reports/v1/report.md`.

```python
import sys; sys.path.insert(0, "/global/cfs/cdirs/m4895/users/anze/SphereXPump")
from spherexpump.reader import Product
P = Product("/pscratch/sd/a/anze/spherex_ls/v1")
with P.tile(6000) as t:
    n = t.counts()            # [512, 512] number of LS sources per SPHEREx pixel
    src = t.pixel(200, 300)   # the sources of one pixel, all columns
    desi = t.desi()           # DESI redshifts of the tile
```

## Local network on the SPHEREx cube

`spherexpump/nn/`: a per-pixel CNN along wavelength and a small network per 8 x 8 pixel block
give an NSIDE-2048 map; the weights are trained so that its a_lm correlate with those of a
DESI map in a Gaussian redshift window (almond transform, exact gradient with the data in GPU
memory). An optional penalty keeps the map from following DESI windows at other redshifts.
Only SPHEREx measurements enter the network: no flag of the SPHEREx pipeline, no external
catalogue.

- Method, data format, options: `docs/NN.md`.
- State, all tests so far and the plan: `docs/STATUS.md`. How to pick the work up again:
  `docs/NN_STATE.md`. Open items and jobs in flight: `NN_TODO.md`.
- Plan for sigma_8 from the maps and CMB lensing, and for the uncertainty of the redshift response:
  `docs/SIGMA8_PLAN.md`.
- Results: `reports/nn_z0500/report.md` (DESI LRG at z = 0.5, with checks on LRG at z = 0.8 and
  BGS Bright at z = 0.3): correlation with the target, redshift kernel from fine DESI slices,
  cross-correlation with Planck lensing, bias of the DESI tracers, architecture tests, the
  off-window penalty.
- Training set: `/pscratch/sd/a/anze/spherex_ls/nn/lrg/` (180 GiB, scratch). Weights and scores
  of all runs and the large result arrays that are not in git:
  `$PROJ_DIR/SphereXPump_data/nn_lrg/`.

## Layout

| path | content |
|---|---|
| `spherexpump/` | the catalogue pipeline (`cli.py`, one module per stage) and the reader |
| `spherexpump/nn/` | training set, model, loss, training, evaluation (kernel, lensing, bias) |
| `scripts/` | Slurm job scripts for NERSC (`prod_*.sh`, `nn_*.sh`) and the plotting scripts (`make_*.py`) |
| `tests/` | tests that run on a CPU without the data: `python -m pytest` |
| `docs/` | formats, methods, state |
| `reports/` | reports with their figures and the small result files behind them |

## Tests

`python -m pytest` (needs numpy, torch, healpy, fitsio; a minute at most): the bands and the
band correlation of the loss, the off-window penalty and its gradient through the transform
(healpy in place of almond), the size of the fiducial network and that no flag reaches it, the
defaults of the training script, the file-name rules. On NERSC, `sbatch scripts/nn_selftest.sh`
runs the same and the GPU check of the almond transform; run it from a new checkout before
anything else.

## Running it

NERSC, account m4895. Jobs run from a git checkout, `$PROJ_DIR/SphereXPump`; every training
run stores the commit it ran from in its `config.json`. `$PROJ_DIR/SphereXPump_prod` is the
snapshot the v1 catalogue jobs ran from.

Catalogue product:

```bash
cd $PROJ_DIR/SphereXPump_prod
CODE=$PWD V=v1 sbatch --export=ALL scripts/prod_A.sh                       # prep + randoms, 1 node
CODE=$PWD V=v1 sbatch --export=ALL --dependency=afterok:<A> scripts/prod_B.sh   # the rest, 4 nodes
```

Then copy `<version>/stats/`, `checks.json`, `index.h5` and run
`python scripts/make_plots.py <that dir> reports/<version>/` locally.

Network (details and all options in `docs/NN.md`):

```bash
cd $PROJ_DIR/SphereXPump
sbatch scripts/nn_selftest.sh                                   # tests
NAME=lrg Z0=0.5 sbatch --export=ALL scripts/nn_prep.sh          # target, auxiliary maps, spectra cache
Z0=0.5 RUN=fid sbatch --export=ALL scripts/nn_train3.sh         # three seeds of the fiducial network, 24 GPU nodes
```
