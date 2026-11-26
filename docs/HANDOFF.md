# Brief for a new repository: Legacy Surveys and DESI sources on the SPHEREx pixel grid

Written 2026-11-22 from the repository `SourceLessPhotoZ` (tomographic ILC), for an agent starting
in an empty repository. Move this file there. Everything marked "verified" was checked on NERSC
on 2026-11-22; everything marked "not checked" is for you to check before relying on it.

## 1. Why this exists

The parent project builds maps of large-scale structure in redshift slices from photometric data
without a source catalogue with redshifts: linear combinations of input maps, with weights fitted
against a spectroscopic sample (DESI DR1) on part of the sky. On Legacy Surveys galaxy counts in
colour cells this works (held-out correlation with the DESI LRG targets 0.83, kernels that follow
the target redshift).

On SPHEREx DR1 (102 spectral channels, 0.75-5.0 micron) every linear variant failed to localise
in redshift: output maps correlate with DESI at 0.1-0.3 but their redshift kernel is flat over
the whole LRG range. Summary: `SUMMARY.md` of the parent repository
(`/home/anze/Dropbox/work/SourceLessPhotoZ` locally, `$PROJ_DIR/SourceLessPhotoZ_pca` on NERSC).
The interpretation is that a linear combination of intensity channels has a kernel set by the
mean galaxy spectrum, which is smooth, and that localisation needs a non-linear step on the
spectrum of each pixel.

**The plan for the new repository** is a local non-linear model on the full-resolution SPHEREx
data: a network that takes a pixel and its neighbours (about 16 x 16 pixels x 100 channels) and
predicts the density of galaxies per redshift bin, and of stars. It must respect translation and
rotation symmetry and is trained on the overlap with DESI DR1, with Legacy Surveys for stars.
The architecture discussed with the user (nothing built):

- per pixel: 100 fluxes and validity, asinh-scaled by a robust scatter per channel;
- spectral encoder shared by all pixels: 1D residual CNN along wavelength, about 32 features;
- three or four group-equivariant (D4 or steerable) spatial convolutions, receptive field about
  16 pixels, no positional input, pooled over the group;
- heads: a non-negative rate per redshift bin and one for stars;
- loss: Poisson point-process likelihood of catalogue positions given rate times completeness;
- evaluation: rates summed to NSIDE-2048 maps, kernel measured on held-out sky with
  spectroscopic slices, as in the parent project.

Suggested first experiment once the table of this brief exists: take the SPHEREx spectrum at the
position of each DESI galaxy and fit a simple redshift regressor on those spectra alone. That
bounds what any local model can reach, before a network is built.

## 2. The task of this brief

For every full-resolution SPHEREx pixel inside the Legacy Surveys area (north or south), store:

- the number of Legacy Surveys sources in the pixel;
- for each source: band fluxes, the Legacy Surveys photometric redshift, and the DESI DR1
  spectroscopic redshift where there is one;

in a format that gives quick access by SPHEREx tile and pixel, on `$PSCRATCH` at NERSC.
This is the label and auxiliary data for the model above, so the access pattern to optimise is:
"give me everything in tile i" and "give me the sources of pixel (y, x) of tile i", read
together with the SPHEREx cube of that tile.

## 3. Inputs (verified unless noted)

**SPHEREx full-resolution cube** (HiPS, order 5). Project storage of `cosmo` since 2026-11-26; the v1 product was
made from a copy on another user's scratch (`/pscratch/sd/j/jeanchdj/spherex/dr1/...`) that no longer exists.

- Root `/global/cfs/cdirs/cosmo/staging/spherex/dr1/hips5_cube/hips_20261026/Norder5`.
- Tile i: `Dir{(i // 10000) * 10000}/Npix{i}_cube.fits`, i = 0..12287: tile i is the NESTED
  HEALPix pixel i of NSIDE 32. All 12,288 files exist; 321 MB each.
- HDUs: `IMAGE` [102, 512, 512] float32, MJy/sr, NaN where there is no data; `NHITS` [102, 512,
  512] int32 (0-30, median 9 in the tile looked at); `FLAGS` [102, 512, 512] int32 bit mask
  (meaning of the bits not checked); `SPECTRAL_CHANNELS` table (DETECTOR, SUBCHAN, WAVELENGTH,
  WL_MIN, WL_MAX, R, ...); `WCS-WAVE`.
- Image pixels are the NESTED pixels of NSIDE 16384 (12.9 arcsec; 77,900 per deg2; a tile is
  3.36 deg2). WCS is `RA---HPX`, `DEC--HPX`.
- Channels 50 and 51 (0-based; 2.399 and 2.445 micron, the edge between detectors 3 and 4) are
  blank everywhere. The parent project ignored NHITS and FLAGS and used
  `valid = isfinite(IMAGE).all(axis=0)` over the 100 usable channels.
- An all-sky cube at NSIDE 2048 is in `$PROJ_DIR/SphereX_DR1/allsky_nside2048` (not needed here).

**Legacy Surveys** under `$CFS/cosmo/data/legacysurvey` (`L` below).

- DR11: `L/dr11/{north,south}/sweep/11.0/sweep-*.fits`; north 526 files (183 GB), south 1,600
  files (1.8 TB). Row-matched photometric redshifts in `.../sweep/11.0-photo-z/<name>-pz.fits`.
  Sample files have 1.2 and 2.3 million rows. The brick summaries
  (`L/dr11/{north,south}/survey-bricks-dr11-{north,south}.fits.gz`, column `nobjs`) give 405
  million objects in the north and 3,555 million in the south, before the north-south overlap
  is resolved.
- DR11 against DR9 (same brick summaries): nearly a superset, not strictly. North: the same
  92,519 bricks, the same number of exposures per band in more than 99.5% of them, fewer in
  0.1-0.5%. South: 421,361 bricks with data against 250,289 (2 DR9 bricks are missing); in the
  common bricks 37-40% have more exposures per band and 1-2.4% have fewer.
- Sweep columns (130 in the south; the north has no i band, 115): RELEASE, BRICKID, OBJID, TYPE,
  RA, DEC, EBV, FLUX_{G,R,I,Z,W1,W2,W3,W4}, FLUX_IVAR_*, MW_TRANSMISSION_*, NOBS_*, FRACFLUX_*,
  ANYMASK_*, PSFDEPTH_*, GALDEPTH_*, SHAPE_R, SERSIC, FIBERFLUX_*, MASKBITS, FITBITS, REF_CAT,
  GAIA_PHOT_G_MEAN_MAG, PARALLAX, PMRA, PMDEC, and more. Fluxes in nanomaggies.
- Photo-z columns: LS_ID_DR11, RELEASE, BRICKID, OBJID, Z_SPEC, SURVEY, SURVEY_BITMASK,
  Z_PHOT_MEAN, Z_PHOT_MEDIAN, Z_PHOT_STD, Z_PHOT_L68, Z_PHOT_U68, Z_PHOT_L95, Z_PHOT_U95,
  TRAINING, KFOLD, and in the south the same with suffix `_I` (computed with the i band).
  Z_SPEC is the spectroscopic compilation the photo-z was trained on.
- DR9 also has north and south sweeps with photo-z (`sweep/9.0`, `sweep/9.1-photo-z`; 283 and
  455 files); DR10 has the south only. Randoms: `L/dr11/randoms/randoms-1-*.fits`.

**DESI DR1** under `$CFS/desi/public/dr1`.

- All redshifts: `spectro/redux/iron/zcatalog/v1/zall-pix-iron.fits` (22 GB, 28.4 million rows).
  Columns include TARGETID, SURVEY, PROGRAM, Z, ZERR, ZWARN, SPECTYPE, DELTACHI2, TARGET_RA,
  TARGET_DEC, RELEASE, BRICKID, BRICK_OBJID, DESI_TARGET, BGS_TARGET, MWS_TARGET, PHOTSYS,
  ZCAT_NSPEC, ZCAT_PRIMARY. Take rows with ZCAT_PRIMARY.
- Clustering catalogues with weights and randoms (what the parent project used as targets):
  `survey/catalogs/dr1/LSS/iron/LSScats/v1.5/{tracer}_{NGC,SGC}_clustering.dat.fits` and
  `{tracer}_{NGC,SGC}_{0..17}_clustering.ran.fits`. Tracer names other than LRG and BGS_BRIGHT
  not checked.
- DESI targets were selected from DR9. RELEASE, BRICKID, BRICK_OBJID in the redshift catalogue
  identify the DR9 source, not a DR11 one.

## 4. Pixel conventions

- Full-resolution pixel: `p = healpy.ang2pix(16384, ra, dec, nest=True, lonlat=True)`;
  tile `i = p >> 18`; index inside the tile `rel = p & (2**18 - 1)`.
- Position in the tile image: the map from image (y, x) to `rel` is the same for every tile. The
  parent repository derives it from a tile's WCS and checks that it is a permutation:
  `tomoilc/spherex_tiles.py`, `tile_layout(path, i)` returns `rel[y, x]`; the inverse is
  `inv[rel] = y * 512 + x`. Tiles on the longitude seam give undefined WCS coordinates, so take
  the layout from another tile. Save this array once with the product.
- A SPHEREx pixel is 12.9 arcsec and the instrument's own pixel is about 6 arcsec, so a galaxy
  is one to a few pixels and a source near a pixel edge spills into the neighbour. Keep RA and
  Dec of every source so that later code can redistribute it.

## 5. Output (recommended; change it if you have a reason and say so)

Root `$PSCRATCH/spherex_ls/<version>/`, one file per SPHEREx tile with the tile's number, only
for tiles that contain Legacy Surveys sources, plus one index file.

Per tile, sources sorted by flat image index `k = y * 512 + x`, stored as columns:

- `offsets` uint32 [262145]: the sources of pixel k are rows `offsets[k]:offsets[k+1]`; the
  count per pixel is the difference (the dense count map the user asked for).
- identity: RELEASE, BRICKID, OBJID, region (north or south), RA, DEC (float64);
- photometry: FLUX and FLUX_IVAR in g, r, i, z, W1, W2 (i absent in the north), MW_TRANSMISSION
  or EBV, TYPE as a small integer code, SHAPE_R, MASKBITS, NOBS in g, r, z, Gaia G magnitude
  (stars);
- photo-z: Z_PHOT_MEDIAN, Z_PHOT_STD, Z_PHOT_L68, Z_PHOT_U68 (and the `_I` versions in the
  south), Z_SPEC and SURVEY of the training compilation;
- DESI: Z, ZERR, ZWARN, SPECTYPE code, DELTACHI2, TARGETID, DESI_TARGET, BGS_TARGET, and a
  bit mask saying in which clustering catalogues (LRG, ELG, QSO, BGS) the object is; a sentinel
  where there is no DESI spectrum;
- a second small table per tile for DESI objects with no Legacy Surveys match (same pixel
  indexing), so that every DESI redshift can be found by pixel.

Format: something memory-mappable or chunk-free and columnar (uncompressed HDF5 datasets, or a
directory of `.npy` per tile). Not FITS tables, not one file for the sky. The index file lists
per tile the number of sources, of DESI matches, and the fraction of the tile inside the
footprint. Record the code version and the input paths in it.

Coverage: a pixel with no source is different from a pixel outside the survey. The randoms are
too sparse for a per-pixel mask at 12.9 arcsec (not checked: I assume 2,500 per deg2 per file as
in DR9). Store a coarser coverage map per tile (for example 64 x 64 or 128 x 128 from the
randoms: fraction observed in g, r, z, MASKBITS fractions) and say what resolution you used.

## 6. How to do it

- North and south overlap. Keep one: the DESI convention is north for Dec > 32.375 deg in the
  north Galactic cap, south elsewhere (`in_region` in `tomoilc/legacy.py` of the parent
  repository). Store the region with each source: the photometric systems differ.
- Two passes. First over sweep files in parallel (read only the needed columns with `fitsio`,
  compute `p`, split by tile, write shards). Then over tiles in parallel (concatenate the
  shards, sort by `k`, write). A tile receives sources from several sweep files.
- DESI match: by position against DR11 (nearest within about 1 arcsec; look at how
  `tomoilc/legacy.py` matches DESI to sweeps), done before or across tile edges so that pairs
  split by a tile boundary are not lost. Report the matched fraction per tracer.
- Scale (estimates): about 4 billion sources at 80-100 bytes is 300-400 GB. One or a few nodes
  for an hour or two. Measure on five sweep files in the debug queue first, then size the job.
- In the parent project a pool of 100 worker processes took 12-20 minutes to start (Python
  imports from CFS), then ran at 25 tiles per second. Expect the same.

## 7. Checks before calling it done

- Round trip on a few tiles: recompute `p` from RA, Dec of stored sources and compare with the
  pixel they are filed under; counts per tile equal the sweep rows inside the tile.
- No duplicates across the north-south boundary or across sweep files.
- Bright Legacy Surveys sources sit on bright SPHEREx pixels: correlate the count or summed
  W1 flux per pixel with the SPHEREx 3.4 micron channel in one tile. This checks the layout
  (a transposed or flipped layout shows up here and nowhere else).
- DESI matched fraction per tracer, and the distribution of match distances.
- A read benchmark: time to load one tile's table, and the sources of 1,000 random pixels.

## 8. Decisions to confirm with the user (defaults in brackets)

1. Legacy Surveys release [DR11: north and south, deeper, i band in the south, same release as
   the parent project's fiducial run]. DR9 instead gives an exact join with DESI by RELEASE,
   BRICKID, OBJID and no positional match.
2. Which sources [all rows of the sweeps, no magnitude cut].
3. The column list of Section 5 [as written].
4. Area [every tile with Legacy Surveys sources, regardless of the SPHEREx sky cut used in the
   parent project (E(B-V) < 0.15, stellar density below 2500 per deg2)].
5. Whether to copy the SPHEREx tiles of that area out of the other user's scratch [not part of
   this task; ask, the tiles are 321 MB each].

## 9. Working on NERSC

- Use the `nersc` skill and follow it: host alias `nersc` only, check the connection with
  `ssh -O check nersc-ctrl`, never authenticate yourself, short ssh calls, heavy work through
  `sbatch` (account `m4895`), debug queue for runs under 30 minutes, few large short jobs.
- `$PROJ_DIR` = `/global/cfs/cdirs/m4895/users/anze` for code and environments; `$PSCRATCH`
  for the product (purged; tell the user if it should be copied to CFS).
- Python with numpy, scipy, healpy, fitsio, astropy, NaMaster:
  `$PROJ_DIR/envs/tomoilc/bin/python`. h5py and a deep-learning framework not checked; make a
  new environment for the new repository rather than changing this one.
- Python passed inline through ssh breaks on quoting: write a script, `scp` it, run it. Login
  nodes are slow for more than a few minutes of CPU.
- Do not change a code directory on NERSC while a job runs from it.

## 10. Code worth reading in the parent repository (read, do not import)

- `tomoilc/spherex_tiles.py`: `tile_path`, `tile_layout`, star masks from Gaia DR3
  (`$CFS/cosmo/data/gaia/dr3/healpix/healpix-{i:05d}.fits`, one file per NESTED NSIDE-32 pixel,
  the same numbering as the tiles), including stars of neighbouring tiles, and the pattern of
  one parallel pass over the tiles.
- `tomoilc/legacy.py`: reading sweeps, the region rule, the photo-z file of a sweep, MASKBITS
  handling, DESI clustering catalogues and their match to the sweeps.
- `scripts/nersc_job.sh`, `scripts/spherex_bins_job.sh`: job scripts that work on Perlmutter.
- `SUMMARY.md`, `reports/spherex/*/report.md`: what was tried and what the data look like
  (flux distributions, stripes, the noisiest channels, the fraction of pixels near stars).
