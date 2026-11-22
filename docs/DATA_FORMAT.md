# Data format

Product root: `$PSCRATCH/spherex_ls/<version>/` (version `v1`: `/pscratch/sd/a/anze/spherex_ls/v1`).

```
index.h5               per-tile summary, image layout, inputs, diagnostics
checks.json            validation results (stage 'checks')
tiles/tile_NNNNN.h5    one file per SPHEREx tile with at least one Legacy Surveys source
stats/stats.npz        histograms for the plots (stage 'stats')
stats/spx_sample.npz   SPHEREx statistics on a sample of tiles, incl. spectra at DESI objects
work/                  intermediate files of the pipeline (can be deleted, except as noted)
```

## Pixels

- Tile `i` (0..12287) is the NESTED HEALPix pixel `i` of NSIDE 32, the HiPS order-5 tile
  `Norder5/Dir{(i//10000)*10000}/Npix{i}_cube.fits` of the SPHEREx DR1 cube.
- A SPHEREx pixel is a NESTED pixel `p` of NSIDE 16384 (12.9 arcsec):
  `p = healpy.ang2pix(16384, ra, dec, nest=True, lonlat=True)`, tile `p >> 18`, index inside the
  tile `rel = p & (2**18 - 1)`.
- Image position: `index.h5:/layout/rel[y, x]` is `rel` of image pixel `(y, x)` and
  `/layout/inv[rel] = y * 512 + x`. `(y, x)` index the cube as `IMAGE[channel, y, x]` (numpy
  order of the FITS array). The layout is the same for every tile; it was derived from the WCS of
  tiles 1000 and 5000 and checked to be a permutation. Every table is sorted by the flat image
  index `k = y * 512 + x`.
- Coverage maps are on NSIDE-4096 cells, which are exactly the aligned 4 x 4 image blocks:
  `cov[..., Y, X]` covers image pixels `y // 4 == Y, x // 4 == X` (checked in `geometry.layout_products`).

## Tile file `tiles/tile_NNNNN.h5`

All datasets are contiguous and uncompressed (memory-mappable at `dataset.id.get_offset()`).

Attributes: `tile, n_src, n_desi, n_desi_matched, n_src_north, n_pix_occupied, frac_rand,
frac_grz, frac_grz_clean, max_per_pixel, n_dup` (duplicate REGION, BRICKID, OBJID; 0), `t_sec,
version, git`. `frac_*` are the mean over the tile of the coverage counts divided by the
expected number of randoms per cell.

### `/src`: Legacy Surveys DR11 sources

`offsets` (uint32, 262145): the sources of image pixel `k` are rows `offsets[k]:offsets[k+1]`;
`np.diff(offsets).reshape(512, 512)` is the count map. Within a pixel the order is by sweep file
and then by full-resolution pixel. Columns (one dataset each, one row per source):

| column | type | content |
|---|---|---|
| RA, DEC | f8 | DR11 position (deg) |
| RELEASE, BRICKID, OBJID | i2, i4, i4 | DR11 identity |
| REGION | u1 | 0 north (BASS/MzLS), 1 south (DECam); see below |
| TYPE | u1 | 1 PSF, 2 REX, 3 EXP, 4 DEV, 5 SER, 6 DUP, 0 other |
| FLUX_{G,R,I,Z,W1,W2} | f4 | nanomaggies, not corrected for extinction; FLUX_I is NaN in the north |
| FLUX_IVAR_{G,R,I,Z,W1,W2} | f4 | inverse variance; 0 for FLUX_I in the north |
| EBV | f4 | SFD E(B-V); extinction `A_b = R_b * EBV`, `R_b` in index.h5 diagnostics `resolve.ext_coeff` (exact per region) |
| SHAPE_R | f4 | half-light radius (arcsec), 0 for PSF |
| MASKBITS | i4 | DR11 MASKBITS |
| NOBS_{G,R,I,Z} | i2 | number of exposures; NOBS_I = 0 in the north |
| GAIA_PHOT_G_MEAN_MAG | f4 | Gaia G (0 if no Gaia source) |
| Z_PHOT_{MEDIAN,STD,L68,U68} | f4 | DR11 photo-z (g, r, z, W1, W2), as released (-99 where undefined) |
| Z_PHOT_{MEDIAN,STD,L68,U68}_I | f4 | the photo-z that also uses the i band (south only; NaN in the north) |
| Z_SPEC | f4 | spectroscopic redshift of the photo-z training compilation (-99 if none) |
| SURVEY_BITMASK | i4 | spectroscopic survey(s) of Z_SPEC; bit meaning in index.h5 diagnostics `resolve.photoz_survey_bitmask` |
| TRAINING | u1 | bit 0: used to train the photo-z; bit 1: used to train the `_I` photo-z |
| Z_DESI | f4 | DESI DR1 redshift of the matched DESI object (NaN if none) |
| DESI_ROW | i4 | row of that object in `/desi` of the same file (-1 if none) |
| DESI_FLAG | u1 | bit 0 matched; 1 ZWARN == 0; 2..6 in clustering catalogue LRG, ELG_LOPnotqso, QSO, BGS_BRIGHT, BGS_ANY; 7 SPECTYPE STAR |

No row selection was applied: every row of the DR11 sweeps of the region is present (including
DUP, masked and Gaia sources).

**Region.** North and south imaging overlap. A source is taken from the north sweeps if
`is_north(ra, dec)` (Dec >= 32.375 deg and north of the Galactic plane, the DESI convention) and
from the south sweeps otherwise. North and south photometry are different systems; select or
correct by REGION.

### `/desi`: DESI DR1 redshifts filed under this tile

Every DESI DR1 primary redshift (`zall-pix-iron`, `ZCAT_PRIMARY`, `OBJTYPE == 'TGT'`) whose
filing pixel is in this tile. `offsets` as above. A matched object (MATCH_STATUS 1) is filed
under the pixel of its DR11 source; the others under their own pixel (`P_OWN`).

| column | type | content |
|---|---|---|
| TARGETID, TARGET_RA, TARGET_DEC | i8, f8, f8 | DESI target |
| Z, ZERR, ZWARN, DELTACHI2 | f8, f4, i8, f4 | Redrock |
| SPECTYPE | u1 | 0 GALAXY, 1 QSO, 2 STAR |
| COADD_FIBERSTATUS, ZCAT_NSPEC | i4, i2 | as in zall |
| SURVEY | u1 | 0 cmx, 1 sv1, 2 sv2, 3 sv3, 4 main, 5 special |
| PROGRAM | u1 | 0 backup, 1 bright, 2 dark, 3 other |
| DESI_TARGET, BGS_TARGET, MWS_TARGET, SCND_TARGET | i8 | main-survey target bits |
| SV1_DESI_TARGET, SV3_DESI_TARGET | i8 | SV target bits |
| DR9_RELEASE, DR9_BRICKID, DR9_OBJID | i2, i4, i4 | the DR9 source DESI targeted (zall RELEASE, BRICKID, BRICK_OBJID) |
| CLUSTERING | u1 | bit j: in the LSS v1.5 clustering catalogue TRACERS[j] = LRG, ELG_LOPnotqso, QSO, BGS_BRIGHT, BGS_ANY |
| Z_LSS | f4 | redshift in the clustering catalogue (differs from Z for QSOs); NaN if in none |
| WEIGHT_{tracer} | f4 | clustering WEIGHT in that catalogue (0 if not in it) |
| P_OWN | i8 | full-resolution pixel of TARGET_RA, TARGET_DEC (may be in a neighbouring tile) |
| MATCH_STATUS | u1 | 0 no DR11 source within 1"; 1 matched; 2 nearest DR11 source within 1" is matched to a closer DESI object |
| MATCH_DIST | f4 | distance to the nearest DR11 source in arcsec if < 2", else NaN (any status) |
| LS_ROW | i4 | row of the matched source in `/src` (-1 if none) |

### `/cov`: coverage from the DR11 randoms

`counts` (uint8, [32, 128, 128]) and `means` (float32, [7, 128, 128]) on the NSIDE-4096 cells
(4 x 4 image pixels), from all 20 `randoms-1-*.fits` files (2500 per deg2 each: about 10.2
randoms expected per cell; sum 2 x 2 cells for about 41). Names in the attributes
`count_names`, `mean_names`:

- `N_RAND`: randoms in the cell (randoms exist only on DR11 bricks), region rule as the sources;
- `N_OBS_{G,R,I,Z}`: with NOBS >= 1 in the band; `N_OBS_GRZ`: in all of g, r, z;
- `N_GRZ_CLEAN`: N_OBS_GRZ and MASKBITS has none of BRIGHT (1), GALAXY (12), CLUSTER (13);
- `N_MASKBIT_b` (b = 0..23): randoms with MASKBITS bit b set; `N_MASKBIT_HIGHER`: any bit > 23;
- means: `GALDEPTH_{G,R,I,Z}` over randoms observed in the band, `PSFDEPTH_W1`, `PSFDEPTH_W2`,
  `EBV` over all randoms; NaN without randoms.

Fraction of a cell observed: `N_OBS_GRZ / expected`, `expected` in `index.h5` diagnostics
`randoms.expected_per_cell`. A pixel with no source in a cell with randoms is empty sky; a cell
with `N_RAND == 0` is outside DR11 (or a hole in it).

## `index.h5`

- `/tiles/<name>`: one entry per tile file, the tile attributes listed above.
- `/layout/rel`, `/layout/inv`, `/layout/cov_rel`.
- attributes: `version`, `git` (code version), `inputs` (JSON: every input path),
  `diagnostics` (JSON: `resolve` (row counts, duplicate bricks, extinction coefficients, photo-z
  survey codes, DESI match statistics), `desi_prep`, `randoms`), the column lists and the codes
  of TYPE, SPECTYPE, SURVEY, PROGRAM, REGION.

## Reading

```python
import sys; sys.path.insert(0, "/global/cfs/cdirs/m4895/users/anze/SphereXPump")
from spherexpump.reader import Product
P = Product("/pscratch/sd/a/anze/spherex_ls/v1")
with P.tile(6000) as t:
    n = t.counts()                         # [512, 512]
    s = t.pixel(200, 300)                  # dict of columns, sources of one pixel
    many = t.pixels(ys, xs, ["Z_DESI"])    # many pixels; many["PIX"] says which
    w1 = t.memmap("FLUX_W1")               # zero-copy column
    cov = t.cov()
tile, y, x = P.locate(ra, dec)
```
