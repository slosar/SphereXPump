# Local network on the SPHEREx cube, trained against DESI in harmonic space

After an interruption start from `docs/NN_STATE.md` (where code and data are, how to run every
step again, what is in flight).

Code: `spherexpump/nn/`. Results: `reports/nn_z0500/report.md`.

## Idea

Every full-resolution SPHEREx pixel (12.9") goes through a small CNN along wavelength. The
8 x 8 pixels of one NSIDE-2048 pixel (a "block", 1.7') are then combined with a few auxiliary
values into one number. The numbers form an NSIDE-2048 map. The weights are trained by
backpropagation so that the spherical harmonic coefficients of this map correlate with those
of a DESI map in a narrow redshift window, for multipoles up to `kmax * chi(z0)`. No catalogue
enters the inputs: the Legacy Surveys product is used only for a smooth stellar density map
and for a reference curve.

## Training set (`$PSCRATCH/spherex_ls/nn/lrg/`, 178 GiB)

Built by `scripts/nn_prep.sh` (2 CPU nodes, 4 min). Stages of `spherexpump.cli`:

| stage | output | content |
|---|---|---|
| `nn-target` | `blocks.npz` | `b`: the NESTED NSIDE-2048 pixels that contain a random of the LRG clustering catalogue (9,739,242 blocks, 7,983 deg², 3,665 tiles), sorted, so contiguous per tile (`tiles`, `tile_start`, `tile_nb`); `ring`; `cell = b >> 16` (NSIDE 8); `split` 0 train, 1 validation, 2 test |
| | `target_z0500.npz` | `t = (D - R) / Rbar`, `comp = R / Rbar` (from NSIDE 512), `nvar` (shot-noise variance of `t`), `info` (lmax, chi, effective number) |
| `nn-aux` | `stars.npy`, `photoz_z0500.npy` | log10 Gaia density (12 < G < 20, counted on NSIDE 128, interpolated); reference maps: LS galaxies with z < 21 and z < 22 weighted by the window in photo-z |
| `nn-sigma` | `sigma.npz` | noise per channel (1.4826 MAD, median of 64 tiles), wavelengths |
| `nn-cache` | `spec/tile_NNNNN.npy` | float16 `[nb, 8, 8, 102]`: (I - background) / sigma, 0 where invalid |
| | `aux/tile_NNNNN.npy` | uint8 `[nb, 8, 8, 102]`: bits 0-5 min(NHITS, 63), 0 = no data; bit 6 outlier |
| `nn-collect` | `baux.npy` | `[NB, 4]`: log10 stellar density, valid fraction, mean NHITS, outlier fraction (the last only with `--outlier 1`) |

- **Blocks.** `b = p >> 6` for a SPHEREx pixel `p`; tile `b >> 12`. An aligned 8 x 8 block of
  the tile image is exactly one block (checked in `cache.run`). `[8, 8]` is `(y, x)` in the image.
- **Target.** `D` is the sum of `WEIGHT * W(z)` over the galaxies of `LRG_{NGC,SGC}_clustering`
  (LSS catalogues v1.5), `W` a Gaussian of width 0.05 around `z0`; `R` the same sum over the 18
  random files per cap, scaled per cap to the data. At z0 = 0.5: effective number 362,118
  (45 per deg²), chi = 1,316 Mpc/h, lmax = 526.
- **Split.** NSIDE-8 cells (54 deg²) are drawn at random (seed 1): test until it has 20% of
  the blocks, then validation 10%, the rest training. Result: 70.3 / 10.0 / 19.7%.
- **Brightness inputs.** In the production cache each channel loses its median in
  each aligned 64 × 64 cell (13.7 arcmin). Adding a constant to the cell leaves
  the residuals identical. Diffuse extragalactic structure and zodiacal emission
  both lose their cell offsets. Spatial variations in the abundance of compact
  sources still produce large-scale fluctuations in the output map.
  With `nn-sigma --input-mode brightness` on a new set, the model receives the
  calibrated surface brightness before median subtraction. Both modes use the
  same validity rule (at least 400 usable pixels per cell and channel), and divide
  by one survey-wide constant per channel. This scale is 1.4826 times the median
  absolute residual in a tile, then the median over 64 tiles. The estimate includes
  sky fluctuations as well as instrumental noise. It preserves brightness ratios
  within each wavelength channel before the asinh compression. Whole-sky inference
  reads the input mode from `cache.json`. Earlier caches use the production mode.
- **Flags.** The cache keeps one "outlier" bit: OUTLIER (bit 19) or bit 1, the only flags
  besides SOURCE that occur on pixels with data (the others only occur where NHITS = 0).
  SOURCE (bit 21) is not stored. Neither OUTLIER nor SOURCE may be fed to a network that is
  meant to use SPHEREx measurements only (next section); `--outlier 1` feeds the stored bit
  and exists for comparison. The default is `--outlier 0` since 2026-11-23; every run of the
  report made before that date fed the bit unless its name says otherwise (`cnn`, `shuffle`).
  In the set `lrg` the background and `sigma.npz` leave out the OUTLIER / OVERFLOW pixels. Since 2026-11-26 this is a
  parameter of a set: `cache.json` in the set directory holds the mask of FLAGS bits that is left out of background and
  noise and marked in bit 6 (`flag_mask`; `nn-sigma` / `nn-cache --flag-mask`). A new set uses 0, no pipeline flag at
  all; `lrg` was made before and is recorded as 524290 (bits 19 and 1). A set keeps its mask: asking for another one is
  an error, so that files of a set are never mixed. `sky.py` and `patches.py` read the mask of the set they work on.
- Channels 14-16 (He I airglow) and 50-51 (blank) are masked inside the model.

## The SPHEREx SOURCE and OUTLIER flags

As given by the user on 2026-11-23 from the SPHEREx documentation (Explanatory Supplement of
November 2026, section 3.2.9, page 38; the Reference Catalog is described in "The SPHEREx Sky
Simulator: Science Data Modeling for the First All-sky Near-infrared Spectral Survey",
section 4.3).

**SOURCE** is made from the SPHEREx Reference Catalog, a compilation of external surveys with
about 5.8 billion sources:

| catalogue | contributes |
|---|---|
| Gaia (including DR3) | stellar positions, proper motions, optical photometry |
| Pan-STARRS1 | optical photometry (grizy) |
| DESI Legacy Imaging Surveys | optical photometry (grz) and galaxy information |
| 2MASS | near-infrared photometry (JHKs) |
| AllWISE | infrared detections and photometry |
| CatWISE | further infrared source information |

1. For every exposure a mini-catalogue is made from the Reference Catalog and a catalogue of
   known Solar System objects.
2. Only objects with `spherex_class` ≤ 7 are masked.
3. The masking radius follows the predicted brightness in the SPHEREx band.
4. A pixel gets SOURCE if at least 20% of its area is inside the circular mask.
5. Sources fainter than AB magnitude 19 are not masked by default.

Only unresolved sources (stars, compact galaxies) are included; large resolved galaxies and
planetary nebulae are not handled.

**OUTLIER** (Detect Outliers): (1) median-filter the calibrated spectral image, (2) mask the
bad pixels and the SOURCE pixels, (3) look at the residual in the remaining pixels, (4) find
those above a significance threshold given the variance map, (5) set OUTLIER there. It is an
internal detection, but it is only run where SOURCE is not set.

Consequence: the Legacy Surveys, from which the DESI targets are selected, are an input of
SOURCE, and the OUTLIER pattern shows the SOURCE mask as holes (measured: report, "Own flags
from the cube"). Both flags carry the external catalogue with a selection that cannot be
modelled. Neither is a legitimate input.

**Own flags (`--own 2,3,5`).** Flags made here from the cube alone, proposed by the user as a
replacement: for every tile and channel the noise is 1.4826 x the median of |flux| over the
valid pixels of the tile's blocks (`model.local_sigma`; the flux is already background-
subtracted), and a channel-pixel gets one flag per threshold k if its flux exceeds k times
that noise. Each threshold is one more input of the spectral CNN along the 102 channels. The
flags are computed when the data are loaded; the cache is unchanged. A channel with fewer than
4,096 valid pixels in the tile uses the all-sky noise. In training the noise comes from the
tile's blocks inside the set, in `sky.py` from all 4,096 blocks of the tile. Result (report,
"Own flags from the cube"): no gain over the network without flags (validation 0.7458 ± 0.0065
against 0.7495 ± 0.0009, three seeds each), because the flux in units of the noise is already
an input. The option is kept for the record.

**Per-pixel chi2 (`--chi2 3,10,30,100`).** A statistic over all channels of a pixel, proposed
by the user: chi2 = sum over the N valid channels of (flux / tile noise)^2 and
z = (chi2 - N) / sqrt(2N). Inputs, the same value in every channel of the pixel: asinh(z / 3)
and one flag z > k per threshold. Computed in the forward pass from the same `local_sigma`.
On three tiles 22 to 30% of the pixels have z > 3 and 7 to 11% have z > 100.
Result (2026-11-24, report "Own flags from the cube"): worse than no flags, validation 0.703,
0.732, 0.529 against 0.7495 ± 0.0009, and the train score is lower by the same amount. The
inputs slow the optimisation (validation 0.34 to 0.54 at step 100 against 0.70); 300 steps are
not enough. Not shown: that the statistic is useless if fed differently (after the
convolutions, or scaled to unit variance). The option is kept for the record; do not use it as it is.

## Model (`model.py`, 29,489 parameters with the OUTLIER bit; 29,377 without)

1. `SpecNet`, per pixel. Inputs along the 102 channels: asinh(flux / 3 sigma), sqrt(NHITS / 9),
   valid, log wavelength, with `--outlier 1` the outlier bit, with `--own` the own flags. Four 1-D convolutions (widths 16, 32, 32, 32; kernels 5, 5,
   5, 3; strides 1, 2, 2, 2), then a linear layer on the flattened 13 x 32 values to 16 features.
   The flattening (rather than pooling over wavelength) keeps the position of a feature, which
   is where the redshift is.
2. `BlockNet`, per block. Three 2 x 2 stride-2 convolutions (8 -> 4 -> 2 -> 1, width 32), three
   block-level values appended (log stellar density, valid fraction, mean NHITS, outlier
   fraction), a 36 -> 32 -> 1 MLP.

Nothing reaches across blocks, so there are no tile-edge effects.

**Fiducial since 2026-11-23** (`--block conv3 --nfeat 32 --width 32,64,64,64 --stars 0 --outlier 0`,
90,209 parameters; runs `wc_nobit_s*`). Diagram: `reports/nn_z0500/nn_15_architecture.png`, drawn
by `scripts/make_arch_plot.py <out dir>` (the script computes the parameter counts from the layer
sizes and checks the total).

| stage | layer | output | parameters |
|---|---|---|---|
| spectral, per pixel | inputs: asinh(flux / 3), sqrt(NHITS / 9), valid, log wavelength | 4 x 102 | |
| | conv 5, stride 1, GELU | 32 x 102 | 672 |
| | conv 5, stride 2, GELU | 64 x 51 | 10,304 |
| | conv 5, stride 2, GELU | 64 x 26 | 20,544 |
| | conv 3, stride 2, GELU | 64 x 13 | 12,352 |
| | flatten, linear, GELU | 32 | 26,656 |
| block, per NSIDE-2048 pixel | conv 3 x 3, zero padding, GELU | 8 x 8 x 32 | 9,248 |
| | conv 3 x 3, zero padding, GELU | 8 x 8 x 32 | 9,248 |
| | mean over the 64 pixels; append stellar density (set to 0), valid fraction, mean NHITS / 10 | 35 | |
| | linear, GELU | 32 | 1,152 |
| | linear | 1 | 33 |

Variants:

- `--block conv3`: block network with two 3 x 3 convolutions on the per-pixel features
  (zero padding at the block edge) and the mean over the 64 pixels in place of the 2 x 2
  tree (33,041 parameters).
- `--nfeat`, `--width`: size of the spectral CNN; `--fscale s`: flux input asinh(flux / s);
  `--stars 0`: stellar density input set to zero. Results of these: report, "Architecture
  tests".

- `--lmax L`: loss and scores up to multipole L in place of the target's own lmax (0.4 h/Mpc x distance: 333, 526,
  776 for z = 0.3, 0.5, 0.8). Stored as `info.lmax` in the run's `config.json` (`info.lmax_target` keeps the
  original). Scores of runs with different lmax are on different bands: compare them with
  `python -m spherexpump.nn.bandeval --runs ... --lmax 0,800` (`scripts/nn_bandeval.sh`), which evaluates
  train and validation only. Result (report, "More features and a higher ℓmax"): neither `--nfeat 48` nor
  `--lmax 800` gains on the bands of the targets; the fiducial stays.
- `scripts/nn_train3.sh`: the seeds of one configuration side by side in one job (8 nodes each).
  `scripts/nn_multi.sh`: runs with different options side by side.
- `--off a,b,... --lam L` (2026-11-25): off-target penalty. `a`, `b` name further target files of the set
  (`target_<a>.npz`; made with `nn-target --tag`, e.g. `target_z0700_w05.npz`). For each such window o and each band,
  o is split into its regression on the target t and the rest, o_perp = o - (<o, t> / <t, t>) t, and
  leak_b = <m, o_perp> / sqrt(<m, m> <o_perp, o_perp>), which is zero for a map proportional to the target. The loss
  is `-sum_b w_b r_b + L sum_o sum_b w_b leak_b^2`. The kept step is the one with the best validation score minus
  L x penalty (`obj` in `history.json`; `leak` there is the weighted band mean per window). No extra transforms
  per step: the a_lm of the windows are computed once. The same numbers for maps that exist:
  `bandeval --off a,b,...` (`OFF=... sbatch scripts/nn_bandeval.sh`). Result at z = 0.5 (report, "Off-window
  penalty"; figure by `scripts/make_pen_plot.py`): L = 3 takes the kernel fraction above z = 0.7 from 0.106 to 0.033
  and the fraction at 0.4 < z < 0.6 from 0.752 to 0.874 on validation, for 0.007 (seed 0) and 0.014 (seed 1) in the
  score; L = 10 and 30 only cost more, L = 0.3 and 1 leave the shoulder at z = 0.6 to 0.7.
- `--test 1`: evaluate and print the test area at the end of a run. Off by default since 2026-11-25.

- `--kind linear`: one linear weight per channel, averaged over the block (103 parameters).
- `--kind null`: an ablation, the network with the flux input set to zero. It still sees NHITS,
  the valid bit and the stellar density, and shows which inputs carry the signal.
- `--shuffle <seed>`: the null test. Every tile gets the SPHEREx data (spectra, NHITS, flags,
  block-level values) of another tile of similar coverage; target and masks stay. About 80%
  of the blocks keep data. Any correlation on held-out sky is then made by the pipeline.

## Loss (`sht.py`)

For a split with mask `s`: network map `x = c s (m - mean)`, target `x_t = s (t - c mean_t)`,
with `c = comp`. Both go through almond's adjoint synthesis `Y^T` (NSIDE 2048, lmax 526).
The loss is minus the mean over bands of width 50 from l = 30 of the correlation coefficient
`r_b = sum Re(a t*) / sqrt(sum |a|^2 sum |t|^2)`, with weights proportional to the number of
modes times `S / (S + N)` of the target in the band.

almond has no autograd. `sht.py` wraps `adjoint_device` as a `torch.autograd.Function` whose
backward is `synthesis_device` (with the factor 1/2 for m > 0), zero-copy through DLPack.
`python -m spherexpump.nn.test_sht` checks it against healpy (3e-14) and finite differences (4e-9).

## Training (`train.py`)

Since 2026-11-26 a run without options is the fiducial network: `--block conv3 --nfeat 32 --width 32,64,64,64
--stars 0 --outlier 0 --amp fp16 --conv2d 1`. The baseline of the first report needs its options spelled out:
`--block tree --nfeat 16 --width 16,32,32,32 --stars 1 --outlier 1`. Every run writes its options and the commit of
the code (`code`; `+changes` if the checkout was modified) to `config.json`.


One MPI rank per GPU. Each rank holds a contiguous share of the tiles in GPU memory. The loss
is global, but the map is linear in the block outputs, so the exact gradient needs one chunk of
blocks in memory at a time:

1. pass 1: every rank computes its block outputs without gradients; rank 0 gathers the map;
2. rank 0: transform, loss, and `g = dL/dm` by backpropagation through the transform (0.04 s);
3. pass 2: every rank runs forward again chunk by chunk and backpropagates `sum(g m)`; the
   parameter gradients are summed over ranks; rank 0 takes the AdamW step.

The validation score is computed every step and selects the parameters that are kept. The test
blocks are evaluated once, after training. `--frac f` uses a random fraction of the training
blocks in pass 2 (unbiased, noisier); it was not needed.

Memory and time: the set is 178 GiB, 5.6 GiB per GPU on 32 GPUs (8 nodes with 4 A100 40 GB;
4 nodes are the minimum for memory). A step takes 4.3 s (pass 1: 1.2 s, pass 2: 3.0 s), 300 steps
22 min. Loading takes 3 s per rank.

The spectral CNN runs as channels-last 2-D convolutions under float16 autocast
(`--conv2d 1 --amp fp16`): the same network, 1.8 times faster forward and 2.7 times faster
backward than float32 1-D convolutions, with gradients equal to 1%.

## Redshift kernel (`kernel.py`)

Which redshifts a trained map responds to, from DESI galaxies in narrow Gaussian redshift
windows (the measurement of `tomoilc/kernel.py` in SourceLessPhotoZ, there with slices). The
map is fitted as `m = sum_j K_j t_j` over the modes of the training, with
`t_j = (D_j - R_j) / Rbar_j` the overdensity of the galaxies weighted with
`G_j(z) = exp(-(z - z_j)^2 / 2 sigw^2)` (randoms with their own redshifts, scaled per cap and
window): `sum_k K_k C_kj = C_mj`, with `C` the sums over modes of the products of the a_lm.
`--sigw 0.01` (default); centres 2 sigw apart, from zmin + 2 sigw to zmax - 2 sigw. Tracers:
LRG (0.4-1.1, 34 windows) and BGS Bright (0.0-0.5, 24 windows, on the part of the area it
covers), each fitted on its own.

**Changed on 2026-11-24 by the user's decision: Gaussian windows instead of top-hat slices of
width 0.02.** Files made before that (`runs/kernel_z0500_*.npz`, `runs/variants/`) hold slices
and are still read (`Kernel.gauss`); the report sections "Redshift kernel", "Planck lensing"
and "Auto-spectrum" are from those.

- **Kernel as a function of z.** With p_j(z) = n(z) G_j(z) / integral, the response of the map
  per unit galaxy overdensity per unit z is k(z) = sum_j K_j p_j(z). `Kernel.projection`
  gives P[j, bin], the part of p_j inside regular bins of the window spacing (0.02), and
  `fit_all` stores `K @ P`: the kernel integrated over the bins. This has the same form as
  the old slice kernels, so plots and predictions read both. The window coefficients are
  kept as `_Kw`, `_Jw`.
- **Response to matter.** k(z) b(z), with b from `bias.py` (`<tracer>_bias` in the fit file,
  written if `spherexpump/nn/desi_bias.json` exists; rerun `--fit` locally after the bias fit).
- **Two conventions** (`Kernel.fit(shot=...)`): spectra as measured, shot noise included
  (exact for a map made of the catalogue galaxies; the target map then returns its own
  weights, which checks the code), or shot noise subtracted (clustering redshifts; exact for
  a map that follows the same density through other objects). Neighbouring windows share
  galaxies, so the shot noise of every pair of windows is subtracted: `shot_pairs` sums
  w^2 G_k G_j / (Rbar_k Rbar_j) over the galaxies of every NSIDE-8 cell (`<split>_Q`,
  `<split>_Qc`). Subtracting only the diagonal is wrong for overlapping windows.
- **Synthetic check (2026-11-24).** Known response to matter, galaxies with b = 2 and shot
  noise equal to 0.67 of the signal, 34 windows: with the full shot matrix the integral of
  the kernel comes back to 0.7% and the rms difference is 0.8% of the peak; with nothing
  subtracted the integral is 0.59 of the truth, with only the diagonal 0.76.
- The GPU job stores, per split and per NSIDE-8 cell, the sums over modes of all pairs of
  fields in the ten bands (`runs/<out>/kernel_<ztag>_<tracer>.npz`). Every delete-one-cell
  jackknife sample, with its own mean subtraction, follows from these matrices without further
  transforms. `--fit` writes `kernel_fit_<ztag>.npz`: `K` and its jackknife samples for every
  map, every split, both conventions. `K` is in the units of the map.
- `OUT=<dir> RUNS=... SPLITS=train,val sbatch --export=ALL scripts/nn_kernel.sh`.

Bins that reach beyond the first or last usable window centre are flagged not usable
(`<tracer>_ok`): the windows cover them only partly, sum_j K_j p_j(z) cannot follow the kernel
there, and it comes out low (seen on 2026-11-24: the BGS bin at 0.49 and the LRG bin at 0.41
made the two tracers disagree by 20% in the overlap; without them 6 ± 3%).

## Whole sky and Planck lensing (`sky.py`, `lensing.py`)

`scripts/nn_sky.sh` (8 GPU nodes, 10 min) applies trained networks to every SPHEREx tile with
pixels inside the Planck PR4 lensing mask and measures the cross-spectra with the lensing map,
as in `tomoilc/apply.py` of SourceLessPhotoZ. The part files of `apply` are named after the list of runs (or `--tag`),
`sky/part_<ztag>_<tag>_<rank>_of_<ranks>.npz`; `collect` refuses an incomplete or mixed set of parts.

- `sky prep`: PR4 `klm` rotated to equatorial (l <= 1024), the mask sampled at the rotated
  pixel centres and cut at 0.9, the tiles with any pixel inside, and a Gaia DR3 star map
  (12 < G < 20, NSIDE 128) for the stellar density input outside the Legacy Surveys area. On
  the training blocks it equals the training input to 0.001 dex.
- `sky apply`: one rank per GPU; CPU workers prepare whole tiles as `nn-cache` does and the
  GPU applies the networks; nothing is cached (150 tiles per minute per GPU with 24 workers).
  Blocks of the training set get the stellar density they were trained with.
- `sky collect`: `sky/map_<ztag>_<run>.npy`, `valid.npy`, `nhits.npy`, full-sky NESTED
  NSIDE-2048 arrays (NaN where not computed), and `collect_<ztag>.json` with the comparison
  against the maps of the training (must agree to float16 precision).
- `lensing`: binary masks (valid fraction >= 0.5 inside the lensing mask), means subtracted
  per domain. Domains: `train`, `heldout` (validation + test), `outside` (not in the DESI
  set), `rest` (= heldout + outside), `outside_ls` / `outside_nols` (with / without Legacy
  Surveys imaging). Same stored sums and jackknife as the kernel (`kernel.ModeSums`, `Sums`).
  `scripts/nn_lensing.sh` reruns this step alone (1 GPU, 3 min).
- Prediction (`lensing.predict`, needs CAMB, run locally by the plot script):
  `C^{kappa m} = sum_j K_j b_j L_cmb(z_j) C^th_j`, with `b_j^2` the shot-subtracted slice
  auto-spectrum over `C^th_j` (Limber, top-hat slice, non-linear P(k), no RSD) and the
  cosmology of SourceLessPhotoZ. The fitted amplitude uses diagonal jackknife errors and a
  fixed prediction.

- Auto-spectrum model (`lensing.shells`, `limber_nz`, `fit_auto`; figure 7 of the plot script):
  `C^mm = b^2 sum_j p_j^2 C^th_j + N` with `p` the measured kernel normalised to sum 1 as
  n(z), fitted for `b^2` and a white noise `N`; the lensing prediction is then
  `b sum_j p_j L_cmb,j C^th_j`. The map amplitude then comes from the map itself, not from
  the DESI slices.

## Diagnostics of anomalous sky (`scripts/nn_patch_coarse.py`, `scripts/nn_patch_tile.py`)

Short scripts for a login node. The first writes, per NSIDE-64 pixel of the set, the input
statistics (median block scatter, NHITS, OUTLIER fraction, stellar density) and the mean and
scatter of the output of several runs. The second dumps one tile: header, per-bit flag
fractions, NHITS, band images, and per-channel level and scatter per quarter of the tile. They
identified the two bad test patches as IRC+10216 and Jupiter (report, "The anomalous patches").
The first one uses only the blocks of the training set, which lack the blocks nearest to the
brightest stars (Mira's pixel: 696 of 1,021 blocks, median scatter 2.84 against 4.12 over all
blocks); the whole-sky list of the next section uses all blocks.

## List of anomalous patches (`patches.py`, `scripts/nn_patches.sh`)

A list of places where the SPHEREx data are dominated by a very bright or very extended object,
made from the cubes alone (no catalogue). Two stages:

- `scan`: for every tile, the per-block flux scatter (the `rms` of nn-cache: rms over the 8 x 8
  pixels and the good channels of (I − background) / σ_channel, clipped at ±10, pixels without
  data counted as 0), with the valid and OUTLIER fractions. 12,288 tiles take 2.5 minutes on
  4 CPU nodes. On the blocks of the training set the result equals `rms.npy` exactly.
- `list`: per NSIDE-64 pixel (a quarter of a tile image, 1,024 blocks, 0.84 deg²), the median
  scatter over the blocks with valid fraction ≥ 0.5 (at least 256 of them), divided by the
  median of the same quantity over the pixels within 4° (`--radius`). A pixel is bad if this
  ratio exceeds `--thr` (default 1.2). Bad pixels that touch (8 neighbours) form a group.

Why a ratio to the surroundings: the scatter of ordinary sky follows the stellar density
(correlation 0.96 with the Gaia density over the training set; 1.4 at the poles, 3 at
|b| = 20°, 7 in the plane), so a fixed cut selects low latitudes. The local median follows
that trend without a star catalogue. The ratio has a robust scatter of 2.2% (3.2% at
|b| > 40°), and no pixel of the sky is below 1/1.2.

Outputs in `<set>/patches/`: `block_stat.npy` [12288, 3, 4096] (scatter, valid fraction,
OUTLIER fraction; NESTED block order inside the tile), `pixels.npz` (every NSIDE-64 pixel:
`med`, `ref`, `ratio`, `bad`, position, blocks of the training set per split, blocks inside
the lensing mask), `bad_patches.csv`, `bad_mask_nside64.npy` (bool, NESTED; block `b` is bad
if `mask[b >> 10]`), `summary.json` (areas for several thresholds).
`scripts/nn_patch_identify.py` checks the list against 2MASS (`bad_groups.csv`); the list
itself does not use it. The mask is not applied anywhere yet. The statistic saturates in the
Galactic plane (median scatter 7 against the clip at 10), so the list is not complete at
|b| < 10°.

## Bias of the DESI tracers (`bias.py`, `scripts/nn_bias.sh`, `scripts/make_bias_plots.py`)

Needed for targets whose window straddles tracers, and to turn a slice kernel into a response
to matter. Asked for by the user on 2026-11-24.

**Windows.** Gaussian in redshift, G_j(z) = exp(-(z - z_j)^2 / 2 sigma^2), cut at 5 sigma.
Centres 2 sigma apart and at least 2 sigma inside the redshift limits of the catalogue
(`bias.windows`):

| tracer | catalogue | sigma | centres |
|---|---|---|---|
| BGS_BRIGHT | 0.01 < z < 0.5 | 0.03 | 7, from 0.070 to 0.440 |
| LRG | 0.4 < z < 1.1 | 0.03 | 11, from 0.460 to 1.040 |
| ELG_LOPnotqso | 0.8 < z < 1.6 | 0.04 | 9, from 0.88 to 1.52 |
| QSO | 0.8 < z < 2.1 | 0.06 | 10, from 0.92 to 1.98 |

Gaussian windows and not top-hat slices by the user's decision of 2026-11-24: a hard edge
rings in l, the Limber approximation converges slowly for it, and CAMB did not give a stable
answer for it (below). The first version of this code used top-hat slices; nothing was
measured with it. Neighbouring windows overlap (their product integrates to exp(-1) = 0.37 of
a window's own), so the b values of neighbouring windows are correlated and the chi2 of the
smooth fit is only indicative.

**Measurement (GPU, `bias run`).** Each tracer on its own footprint (NSIDE-2048 pixels with
randoms, both caps). Window field t_j = (D_j - R_j) / Rbar_j, D the sum of WEIGHT x G_j over
the galaxies, R the same over the randoms, scaled to the galaxies per cap and window. Bands of
20 in l from 20 to 0.4 h/Mpc x chi(zmax). The sums over modes and the delete-one-cell
jackknife (NSIDE-8 cells) are those of `kernel.ModeSums`.

    C_j = (sum |a_j|^2 / modes - Q_j / 4 pi) x 4 pi Omega_pix / W_j
    Q_j = sum over pixels of (sum (w G)^2 galaxies + alpha^2 sum (w G)^2 randoms) / Rbar_j^2      shot noise
    W_j = sum over pixels of (R_j^2 - alpha^2 sum (w G)^2 randoms) / Rbar_j^2                     sum of c^2

W_j is the sum of the squared completeness without the Poisson term of the randoms (there are
only a few randoms per pixel and window). No deconvolution of the mask. Output:
`<set>/bias/bias_<tracer>.npz` (also the n(z) histogram of the tracer in cells of 0.005).

**Fit (local, needs CAMB, `bias fit <dir>`).** Model per band: b^2 A + b B + C0 + s N. A is the
spectrum of the matter seen through n(z) G_j(z) with the halofit P(k); B and C0 are the cross
and auto terms of the redshift-space distortion. All three come from CAMB source windows
(counts, no Limber approximation at low l), from three runs: density only at b = 1, density +
distortion at b = 1 and at b = 2. CAMB gets n(z) G_j(z) on the 0.005 cells as a spline; where
a window is cut by a redshift limit of the catalogue the table is closed with one zero a cell
outside. No magnification. The measured spectrum is divided by the squared pixel window.
Cosmology: `lensing.COSMO`. CAMB's counts follow cold dark matter + baryons, so b is relative
to that field; the older Limber code (`lensing.shells`) uses total matter, 0.9% lower in
power.

Checks of the theory (2026-11-24, sigma = 0.03):
- CAMB against a direct Limber integral with the cdm + baryon halofit spectrum: equal to 0.3%
  for l >= 150, 2% lower at l = 30 to 60 (the non-Limber part), the same for CAMB's own
  Gaussian window and for a spline of it at steps from 0.01 to 0.0005.
- A window cut at 2.5, 2 and 1.5 sigma by a catalogue limit: equal to 0.2, 0.1 and 0.3% at
  high l.
- For top-hat windows of width 0.1 CAMB and the Limber integral of the same window disagree
  by a factor that grows with l (1.05 at l = 200, 1.6 at l = 1000) when the table has zeros
  beyond the edge, for edge ramps of 0.005 and of 0.0005 alike, but agree to 1.5% when the
  table ends with a single zero. At l = 1000 the slice is 90 wavelengths thick and Limber
  cannot be wrong by 60%, so this is CAMB's integration of such a window. Not understood
  further; top-hats are not used.
- The distortion terms are small for these windows: B / A is 0.02 to 0.13 at l = 110 for
  sigma = 0.03 between z = 0.46 and 1.04 (0.07 to 0.4 for top-hats of width 0.05 to 0.1).

**White term.** The model has one more term, s x N, with N the Poisson shot noise that was
subtracted (per band) and s free. It takes up shot noise that is not Poisson (fibre
assignment, completeness weights) and the part of the galaxy power that halofit times a
constant bias does not describe (one-halo term). Added on 2026-11-24 after the first fits:
with s = 0 the ELG spectra fall below the model at high l and the LRG spectra lie above it,
and b for k < 0.4 and k < 0.15 differ by 3 to 5% in opposite directions for the two. s has a
Gaussian prior of width 0.2 (`SHOT_PRIOR`) around 0, which only matters where the data do not
constrain it (BGS at low z, where the shot noise is a few % of the signal).

The fits, per window, errors diagonal from the jackknife, bands with l <= kmax x chi(z_window):

| key | range | white term |
|---|---|---|
| `b` (and `shot`) | k <= 0.4 h/Mpc (the range of the training loss and of the kernel) | fitted with b |
| `b_lin` | k <= 0.15 h/Mpc | held at the value of the first fit (also per jackknife sample) |
| `b0`, `b0_lin` | the same two ranges | none (Poisson), kept for comparison |

The redshift of a window is the mean weighted by (n G)^2. The error of b is the jackknife
scatter of the refitted b. Windows with an effective number below 20,000 or fewer than two
bands are left out. Then a quadratic in z per tracer, weights 1 / error^2 (`b_fit`,
`b_lin_fit`, `b0_fit`, `b0_lin_fit`).

The jackknife errors of the bands are larger than the Gaussian expectation
sqrt(2 / ((2l + 1) dl f_sky)) (C + N) by 1.05 (QSO), 1.2 (LRG), 1.3 (ELG) and 1.15 to 1.9
(BGS, largest at low z); chi2 per degree of freedom of the fits is 0.6 to 0.75. So the errors
are probably too large by about 20% and a chi2 near the number of bands is not a good fit by
this measure.

Output: `spherexpump/nn/desi_bias.json` (everything: spectra, errors, A, B, C0, the shot
noise per band `shot_cl`, b per window, the fits). `bias.bias_of(tracer, z)` returns the
smooth b(z) of `b_fit`, NaN outside the measured range (`key="b_lin_fit"` for the other).

**Use.** (1) Kernel: the slice kernel K_j with the slice shot noise subtracted is the
response of the map per unit galaxy overdensity of slice j; the response to matter is
K_j b(z_j). (2) Targets that straddle tracers: not implemented yet (NN_TODO.md).

**Plots** (`scripts/make_bias_plots.py <json> <out dir> [kernel_fit file]`): `nn_12_bias.png`
(b(z) with the fits, and the white term), `nn_12_bias_cl_<tracer>.png` (one panel per window: spectrum, the two
fitted models, residuals), `nn_13_kernel_bias.png` (kernels of a map times b(z)).

## Running it

Tests: `python -m pytest` locally (CPU, no data needed), `sbatch scripts/nn_selftest.sh` on NERSC (the same plus the
GPU check of the almond transform, `python -m spherexpump.nn.test_sht`).

```bash
cd $PROJ_DIR/SphereXPump
sbatch scripts/nn_selftest.sh                               # tests: 1 GPU, 2 min
sbatch scripts/nn_prep.sh                                   # training set: 2 CPU nodes, 4 min
RUN=fid sbatch --export=ALL scripts/nn_train3.sh            # three seeds of the fiducial: 24 GPU nodes, 38 min
RUN=cnn KIND=cnn STEPS=300 MIN=25 sbatch -N 8 --export=ALL scripts/nn_train.sh        # one run: 8 GPU nodes
RUN=shuffle KIND=cnn EXTRA="--shuffle 1" sbatch -N 8 --export=ALL scripts/nn_train.sh   # null test
RUNS=cnn,shuffle,linear sbatch --export=ALL scripts/nn_analyze.sh                     # 1 GPU, 1 min
sbatch scripts/nn_kernel.sh                                 # redshift kernels: 2 GPUs, 4 min
sbatch scripts/nn_sky.sh                                    # whole sky + Planck lensing: 8 GPU nodes, 10 min
sbatch scripts/nn_patches.sh                                # list of anomalous patches: 4 CPU nodes, 4 min
sbatch scripts/nn_bias.sh                                   # slice spectra of the DESI tracers: 1 GPU node
python scripts/make_nn_plots.py <copy of runs/> reports/nn_z0500/     # locally
```

Environment: `$PROJ_DIR/envs/spxnn`, a venv on top of the NERSC `pytorch/2.8.0` module with
cupy, healpy, fitsio and almond (`$PROJ_DIR/almond`). GPU account `m4895_g`.

Another window or tracer on the same blocks: `TRACER=BGS_BRIGHT Z0=0.3 SIGMA=0.05 sbatch
--export=ALL scripts/nn_target.sh` (1 CPU node, 1 min) writes `target_z0300.npz`, then train
with `Z0=0.3`. The blocks and the split of the set stay; where the other tracer has no randoms
the completeness is 0 and the block does not count (BGS Bright covers 72% of the LRG blocks).
`lmax = 0.4 h/Mpc x chi(z0)`. One target per `z0` value; each window gets its own network.
