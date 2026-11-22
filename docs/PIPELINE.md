# Pipeline

Code: `spherexpump/`, run as `python -m spherexpump.cli STAGE --version V`. On NERSC the code
lives in `$PROJ_DIR/SphereXPump` and runs with the Python environment of the parent project
(`$PROJ_DIR/envs/tomoilc`, used read-only: numpy, scipy, healpy, fitsio, astropy, h5py,
matplotlib). Job scripts in `scripts/`; `scripts/env.sh` sets the environment.

| stage | module | parallel | output (in `<version>/work/` unless noted) |
|---|---|---|---|
| prep | `prep.py` | 1 process | `layout.npz`, `sweeps.json`, `desi_prep.npy` (+ `.json`) |
| randoms | `randoms.py` | 1 node, pool | `cov_counts.npy`, `cov_means.npy`, `randoms.json` |
| sweeps | `sweeps.py` | srun tasks x pool | `shards/NNNN.npy` (+ `_meta.npz`), one per sweep file |
| resolve | `resolve.py` | 1 process | `tile_shards.npz`, `desi_filed.npy`, `desi_tile_start.npy`, `resolve.json` |
| tiles | `tiles.py` | srun tasks x pool | `<version>/tiles/tile_NNNNN.h5` |
| index | `index.py` | pool | `<version>/index.h5` |
| checks | `checks.py` | pool | `<version>/checks.json` |
| stats | `stats.py` | pool | `<version>/stats/*.npz` |

Then, locally: `python scripts/make_plots.py <copy of stats, checks, index> reports/<version>/`.

## What each stage does

**prep.** Tile layout from the WCS of two tiles (must agree). Sweep file list (north first; the
position in the list is the shard id). DESI: all `zall-pix-iron` rows with `ZCAT_PRIMARY` and
`OBJTYPE == 'TGT'` (one row per TARGETID, checked), joined by TARGETID with the NGC and SGC
clustering catalogues of LRG, ELG_LOPnotqso, QSO, BGS_BRIGHT, BGS_ANY (membership bit, WEIGHT,
Z), sorted by the full-resolution pixel of TARGET_RA, TARGET_DEC.

**randoms.** The 20 DR11 random files in chunks of 4 million rows; counts and sums per
NSIDE-4096 cell accumulated over the sky; stored per tile.

**sweeps (pass 1).** For each sweep file, the needed columns of the sweep and its photo-z file
(row-matched; RELEASE, BRICKID, OBJID compared row by row), the rows of the file's own region,
pixel `P`, sorted by `P`, written as one structured `.npy`. The DESI objects in the NSIDE-256
cells of the file's sources and their neighbours are matched to the file's sources (nearest
within 2"), so that a DESI object near a sweep or tile edge gets a candidate from every file it
could match into.

**resolve.** Each DESI object takes the nearest candidate over all files; matches beyond 1"
are dropped; a DR11 source claimed by two DESI objects keeps the closer one. The DESI table gets
its filing pixel (the matched source's pixel, else its own) and is sorted by it.

**tiles (pass 2).** For each tile, its slices of the shards (memory-mapped), sorted by image
index `k`, the DESI rows of the tile with the two-way row links, the coverage maps; written to a
temporary file and renamed. Existing tile files are skipped, so a killed job can be resubmitted.

## Why these choices

- **DR11, positional match to DESI.** DR11 is deeper than DR9 and has the i band in the south,
  but DESI targeted DR9 sources, so there is no ID join; DR9 IDs are kept in `/desi`.
- **All rows, no cuts.** Cuts (masks, magnitude, type) are cheap at read time and depend on the
  experiment.
- **HDF5, one file per tile, one dataset per column, uncompressed.** The access pattern is "one
  tile with its cube" and "the sources of some pixels"; whole columns load in one read, pixel
  slices are offsets into contiguous arrays, and any column can be memory-mapped. 
- **DESI in a separate table with row links** instead of DESI columns on every source: 0.5% of
  sources have a spectrum, so DESI columns on every row would cost ~40 bytes x 4 billion. The
  source table keeps `Z_DESI` and a flag byte for quick selections.
- **Coverage at NSIDE 4096 (4 x 4 pixels).** The randoms (20 x 2500 per deg2) give about 10
  per cell: enough to tell a covered cell from a hole, noisy as a fraction. Sum 2 x 2 cells
  (NSIDE 2048, ~41 per cell) for fractions.
