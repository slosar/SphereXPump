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
DESI map in a redshift window (almond transform, exact gradient with the data in GPU memory).
Method and data format: `docs/NN.md`. First result (DESI LRG, z0 = 0.5):
`reports/nn_z0500/report.md`, with the redshift kernel of the map from fine DESI slices
(`kernel.py`) and its cross-correlation with Planck lensing over the whole sky (`sky.py`,
`lensing.py`; full-sky maps in `nn/lrg/sky/`). Training set: `/pscratch/sd/a/anze/spherex_ls/nn/lrg/` (180 GiB,
scratch).

## Running it

NERSC, account m4895. Code in `$PROJ_DIR/SphereXPump` (development) and
`$PROJ_DIR/SphereXPump_prod` (snapshot used by the production jobs; do not edit while they run).

```bash
cd $PROJ_DIR/SphereXPump_prod
CODE=$PWD V=v1 sbatch --export=ALL scripts/prod_A.sh                       # prep + randoms, 1 node
CODE=$PWD V=v1 sbatch --export=ALL --dependency=afterok:<A> scripts/prod_B.sh   # the rest, 4 nodes
```

Then copy `<version>/stats/`, `checks.json`, `index.h5` and run
`python scripts/make_plots.py <that dir> reports/<version>/` locally.
