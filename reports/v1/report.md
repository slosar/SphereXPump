# Product v1: Legacy Surveys DR11 and DESI DR1 on the SPHEREx pixel grid

Built 2026-11-22 on Perlmutter (code commit in `index.h5` attribute `git`), product at
`/pscratch/sd/a/anze/spherex_ls/v1/`. Format: `docs/DATA_FORMAT.md`. Numbers below are from
`data/` (copies of `resolve.json`, `checks.json`, `stats.npz`, ...) and the plots in this
directory (`scripts/make_plots.py`).

## Contents

| | |
|---|---|
| SPHEREx tiles with sources | 9,596 of 12,288 |
| DR11 sweep rows read | 3,967,618,454 (526 north + 1,600 south files) |
| sources kept (one region per position) | **3,920,661,806** (north 379 M, south 3,542 M) |
| DESI DR1 primary redshifts | 22,234,743; 22,121,314 in product tiles |
| ... matched to a DR11 source (≤ 1") | 21,746,440 (97.8%); 256,093 lose to a closer DESI object; 232,210 no source |
| size | 579 GiB of tile files (median 55 MB, 343 k sources per tile; ~160 bytes per source) |
| footprint / clean area (randoms) | 29,270 / 23,797 deg² (north 5,083 / 4,273; south 24,187 / 19,524) |
| wall time | 10 min prep + randoms (1 node), 20 min the rest (4 nodes) |

Footprint pixels: their 8 x 8 block has at least half the expected randoms, and most of those
randoms are observed in g, r and z. Clean pixels: footprint, and no random in the block is
unobserved in grz or in the BRIGHT, GALAXY or CLUSTER masks (`spherexpump/stats.py`).

## Checks (brief Section 7), all passed

On 24 tiles (12 random, 12 spread over at least three sweep files):

- **Round trip**: the pixel recomputed from RA, Dec of every stored source equals the pixel it is
  filed under.
- **Recount**: the sources of each tile, counted again directly from the sweep FITS files,
  match the stored ones in number and in the (BRICKID, OBJID) set.
- **Duplicates**: no repeated (REGION, BRICKID, OBJID) in any of the 9,596 tiles. A duplicate
  would sit in the same pixel, so this covers the whole sky. There are no north and south
  sources within 1" of each other in the test tiles. Bricks on a sweep-box edge are split
  over two files (11,700 north, 46,705 south). That is expected and creates no duplicates.
- **Layout**: the summed W1 flux per pixel correlates with the SPHEREx 3.38 µm channel at
  r = 0.52–0.63. The transposed and flipped layouts give |r| ≤ 0.09 (`11_spherex_vs_ls_w1.png`).
- **DESI links**: `src.DESI_ROW` and `desi.LS_ROW` point at each other in every tile. 82
  matches cross a tile edge: the DESI object is filed with its DR11 source.
- **Read benchmark** (PSCRATCH, cold): median 0.10 s for a whole tile table (max 0.30 s), and
  0.04 s for the sources of 1,000 random pixels.

## Sources per SPHEREx pixel (`01`, `02`, `03`)

| clean pixels | north | south |
|---|---|---|
| mean, variance of N (all sources) | 0.93, 1.01 | 1.65, 2.24 |
| P(N = 0), P(1), P(2) | 0.41, 0.36, 0.16 | 0.23, 0.31, 0.23 |
| P(N ≥ 5) | 0.005 | 0.045 |
| galaxies (REX/EXP/DEV/SER) per pixel | 0.51 | 0.79 |
| galaxies z < 21 / 22 / 23 per pixel | 0.105 / 0.23 / 0.43 | 0.12 / 0.28 / 0.51 |
| PSF sources per pixel | 0.42 | 0.86 |
| DESI DR1 redshifts per pixel | 0.014 | 0.009 |
| pixels with ≥ 2 galaxies with z < 22 | 2.7% | 3.8% |

- Counts are over-dispersed with respect to Poisson in the south (variance/mean = 1.36),
  from stars and clustering. The north is nearly Poisson.
- The south is deeper (DECam), and its footprint includes low Galactic latitudes. The
  "footprint" distribution of the south has a tail to N ≈ 80 in crowded fields.
- Blending at the SPHEREx resolution matters. 25% (north) and 31% (south) of z < 22 galaxies
  share their pixel with another z < 22 galaxy, and more with fainter sources. Only about 3%
  of DESI objects share a pixel with another DESI object.
- A galaxy brighter than z = 22 sits in 20% (north) and 23% (south) of clean pixels
  (`03_pixel_occupancy_vs_mag.png`).
- Over the whole product, 56% of sources are PSF type, 32% REX, 6% EXP, 4% DEV, 2% SER
  (`06_types.png`).
- `08_sky_maps.png`: in the Magellanic Clouds and at low Galactic latitude, "galaxies" are
  dominated by misclassified stars. Restrict galaxy samples by Gaia, stellar density or
  latitude there.

## DESI (`07_desi.png`)

- Match fractions to DR11 within 1": LRG 99.97%, ELG_LOPnotqso 99.88%, QSO 99.44%,
  BGS_BRIGHT 99.79%, BGS_ANY 99.83%, ZWARN = 0 galaxies 99.41%, QSOs 99.36%, stars 94.5%.
- Match distances: median 0.008", 99% within 0.16", 99.9% within 0.70".
- Stars show a second peak at ~0.7", probably proper motion between the DR9 target epoch and
  the DR11 position. That is why their match fraction is lower.
- 256 k DESI objects have a DR11 source within 1" that is already matched to a closer DESI
  object. These are deblending differences between DR9 and DR11, or two targets on one object.
  They are in `/desi` with MATCH_STATUS 2, filed by their own position.

## SPHEREx side (32 sample tiles, half north and half south, `10`, `11`, `12`)

- **Per-pixel noise** (robust σ of pixels with no LS source, away from Gaia stars):
  0.005–0.008 MJy/sr from 0.75 to 3.8 µm. It jumps to 0.010 at 3.8 µm (the detector boundary)
  and rises to 0.023 at 5 µm.
- **Signal of one source**: the median pixel with one LS source is 0.002 MJy/sr above an empty
  one. That is S/N ≈ 0.3 per channel per pixel for a typical source. For a typical LS source,
  the information is in the sum over ~100 channels and over neighbouring pixels.
- **Noisy channels**: channels 15 and 16 (1.075 and 1.102 µm) have about 30 times the
  background and 30–60 times the noise of their neighbours, and channel 14 (1.05 µm) twice the
  noise. This is probably He I 1.083 µm emission. Channels 50 and 51 are blank, as known.
- **Layout check** (`11`): pixel-level W1 flux of the sources against SPHEREx 3.38 µm follows the
  one-to-one line for bright sources, at roughly half to two thirds of the flux. The rest is spill-over into
  neighbouring pixels: the 3 x 3 sum lies above the line.
- **NHITS**: median 9 exposures per pixel and channel. The 5–95% range is 5–19.
- **DESI galaxies** (`12_spherex_desi_stacks.png`): 146,713 spectra of DESI objects with
  ZWARN = 0 on clean pixels. The 55,729 galaxies with W1 < 19.2 are stacked after subtracting
  the tile's empty-pixel background and dividing by the LS W1 flux. The 1.6 µm stellar bump
  follows (1+z) from z = 0 to 1.2. A local model therefore has redshift information to use:
  this is the per-pixel, non-linear signal that the linear combinations of the parent project
  averaged away. Stars peak at 1.6 µm rest frame, as expected.

## Notes for users

- Photometric systems differ between north and south: select or correct by REGION.
- The extinction coefficients `R_b` are exactly constant per region (resolve.json). North
  g, r, z, W1, W2: 3.214, 2.165, 1.211, 0.184, 0.113. South: the same, and i 1.592.
- Photo-z sentinels: Z_PHOT_* = -99 and Z_SPEC = -99 where undefined.
- The SURVEY_BITMASK codes of the photo-z training set (resolve.json):
  DESI 1, SDSS 4, BOSS 8, eBOSS-LRG 16, eBOSS-ELG 32, DEEP2+3 64, DEEP2 128, AGES 256,
  WiggleZ 2048, GAMA 3072, OzDES 4096, 2dFLenS 8192, C3R2 16384, VVDS 32768, VIPERS 33280,
  COSMOS2015 65536, DESI-COSMOS 65538, SDSS-QSO 131072. These come from pairs observed in the
  data, and some values combine bits.
- Intermediate files in `v1/work/` (shards 578 GiB) are not needed by the reader. Only
  `work/layout.npz` is used, and only before `index.h5` exists.
- The SPHEREx cubes were read from another user's scratch
  (`/pscratch/sd/j/jeanchdj/...`). That copy disappeared on 2026-11-25; the same files are now on
  project storage, `/global/cfs/cdirs/cosmo/staging/spherex/dr1/hips5_cube/hips_20261026/Norder5`.
