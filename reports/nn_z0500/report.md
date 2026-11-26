# Local network on SPHEREx spectra against DESI LRG, z0 = 0.5

Run on Perlmutter on 2026-11-22 and 23. Method and data format: `docs/NN.md`. Numbers below are
from `data/` (`analysis_z0500.json`, the `history.json` and `final.json` of every run,
`flagcheck.npz`, `kernel_fit_z0500.npz`, `lensing_z0500.npz` and the two `*_summary_*.json`);
plots from `scripts/make_nn_plots.py`.

## Result

A network of 29,489 parameters that sees only SPHEREx data of one 8 x 8 pixel block at a time
(spectra, NHITS and the OUTLIER flag bit) gives an NSIDE-2048 map whose correlation with the
DESI LRG map at z = 0.5 ± 0.05 is **0.71 ± 0.02 on the held-out 20% of the sky** (band average
over 30 ≤ ℓ ≤ 526, k ≤ 0.4 h/Mpc). Without the flag bit it is 0.61 ± 0.09. A map of Legacy
Surveys galaxy counts selected by photo-z gives 0.67 ± 0.02 on the same area. With the tiles
shuffled the network gives 0.002 ± 0.011.

**Status of the flag bit (2026-11-23, later).** The OUTLIER bit carries the external reference
catalogue and is withdrawn as an input (section "Own flags from the cube"). In the chosen
configuration it is worth 0.006 on validation (0.7550 with it, 0.7495 without), so the numbers
of this report that were made with the bit overstate the clean network by about that much on
validation. The lensing, kernel and whole-sky results below have not been redone without it.

- Its redshift kernel, measured with DESI slices of width 0.02, peaks at the target redshift
  with 82% inside z0 ± 2σ (target 97%) (section "Redshift kernel").
- Its cross-correlation with Planck PR4 lensing is detected on the training area and, at the
  same amplitude, on the other 22,181 deg² of sky inside the lensing mask, where it was never
  trained (section "Planck lensing").
- With the bias taken from the map's own auto-spectrum, the lensing amplitude is 0.79 ± 0.07
  of the prediction on the training area and 0.86 ± 0.04 on the rest; the DESI target map
  gives 0.85 ± 0.10 in the same model (section "Auto-spectrum").

| map | train | validation | test |
|---|---|---|---|
| network + OUTLIER flag bit (main model) | 0.767 | 0.737 | **0.713 ± 0.023** |
| network (spectra, NHITS) | 0.731 | 0.713 | 0.612 ± 0.087 |
| null: network, tiles shuffled | 0.071 | 0.051 | −0.006 ± 0.019 |
| null: network + OUTLIER bit, tiles shuffled | 0.038 | 0.042 | 0.002 ± 0.011 |
| ablation: spectra zeroed | 0.046 | 0.015 | 0.013 ± 0.013 |
| ablation: spectra zeroed, OUTLIER bit kept | 0.466 | 0.429 | 0.402 ± 0.018 |
| linear in the spectrum (103 parameters) | 0.288 | 0.285 | 0.130 ± 0.112 |
| reference: LS photo-z counts, z < 21 | 0.679 | 0.682 | 0.668 ± 0.015 |
| reference: LS photo-z counts, z < 22 | 0.627 | 0.637 | 0.600 ± 0.017 |

- The score is the mean of the correlation coefficient over ten bands of width 50, weighted
  by modes x S / (S + N) of the target. Train and validation are at the kept step (the one
  with the best validation score); the test area was evaluated once per run, afterwards.
- Errors are delete-one jackknife over the 59 NSIDE-8 cells of the test area.
- `nn_02_correlation_z0500.png`: per band, the network falls from 0.78 at ℓ ≈ 55 to 0.55 at
  ℓ ≈ 500, the photo-z reference from 0.83 to 0.56. The dashed line is what a noiseless tracer
  of the LRG density field would reach given the shot noise of the target (0.91 to 0.56).
  Maps that contain the target galaxies themselves can exceed it; the photo-z reference and
  the network with the OUTLIER bit do so at ℓ > 300.
- `nn_03_maps_z0500.png`: a 40 x 24 degree piece of both maps, smoothed to 0.7 degrees.
- `nn_01_training_z0500.png`: score against step for every run.

## Setup

| | |
|---|---|
| target | DESI DR1 LRG clustering catalogue, Gaussian window z0 = 0.5, σz = 0.05; effective number 362,118 (45 per deg²) |
| area | 9,739,242 NSIDE-2048 blocks (7,983 deg², every pixel with an LRG random), 6.2 x 10⁸ SPHEREx pixels in 3,665 tiles |
| split | NSIDE-8 cells: 211 train (70.3%), 29 validation (10.0%), 59 test (19.7%) |
| modes | ℓ = 30 to 526 (χ = 1,316 Mpc/h), 276,829 modes in ten bands |
| training | 300 full-batch AdamW steps, learning rate 2 x 10⁻³ with warm-up and cosine decay, one seed |
| cost per run | 8 GPU nodes (32 A100), 4.3 s per step, 22 min; data 178 GiB in GPU memory |

## Redshift kernel from fine DESI slices

`nn_05_pz_z0500.png`, numbers in `data/kernel_summary_z0500.json` (run on 2026-11-23, 4 min
on two GPUs). The map is fitted as a linear combination of DESI overdensity maps in slices of
width 0.02, over the same modes as the training (30 ≤ ℓ ≤ 526): `m = sum_j K_j t_j`. `K_j` is
the kernel; it is divided by its sum over the LRG slices (0.4 < z < 1.1) and compared with the
target n(z), the LRG dN/dz times the window. This is the measurement of `tomoilc/kernel.py`
in SourceLessPhotoZ, as a joint fit over all slices.

| map (test area) | mean z | inside z0 ± 2σ (0.4–0.6) | above z = 0.7 | BGS slices, z < 0.36 |
|---|---|---|---|---|
| target n(z) | 0.509 | 0.968 | 0.000 | |
| network | 0.554 ± 0.005 | 0.781 ± 0.015 | 0.084 ± 0.016 | 0.041 ± 0.029 |
| network, training area | 0.542 ± 0.004 | 0.807 ± 0.009 | 0.060 ± 0.009 | |
| network + OUTLIER bit | 0.548 ± 0.005 | 0.821 ± 0.013 | 0.072 ± 0.012 | 0.055 ± 0.027 |
| LS photo-z counts, z < 21 | 0.530 ± 0.006 | 0.872 ± 0.015 | 0.052 ± 0.015 | 0.212 ± 0.034 |
| LS photo-z counts, z < 22 | 0.538 ± 0.007 | 0.834 ± 0.013 | 0.055 ± 0.019 | 0.455 ± 0.054 |
| linear in the spectrum | 0.656 ± 0.013 | 0.437 ± 0.025 | 0.394 ± 0.015 | 0.714 ± 0.080 |

Columns 2 to 4 are fractions of the kernel over the LRG slices. The last column is the sum
over the BGS Bright slices at 0.02 < z < 0.36 in the same units.

- **The network selects the right redshift, with a wider kernel than the target.** The
  kernel peaks at z = 0.51–0.53, at 5.3 per unit z where the target has 8.3. 78% of it lies
  inside z0 ± 2σ (target: 97%). The excess is on the high side: a tail to z ≈ 0.7, and 8 ± 2%
  spread at a low level over 0.7 < z < 1.1. The mean is 0.045 above that of the target.
- **Training and test area agree** (0.807 against 0.781 inside the window).
- **Little below z = 0.36.** On the BGS Bright slices the sum over 0.02 < z < 0.36 is
  0.041 ± 0.029 of the integral over the LRG range (0.055 ± 0.027 with the OUTLIER bit). The
  photo-z counts have 0.21 there (z < 21) and 0.46 (z < 22). The two tracers are not on one
  scale: in the overlap 0.40 < z < 0.48 the BGS slices give 0.170 ± 0.008 and the LRG slices
  0.245, a ratio of 0.7. (A first version of these numbers divided by the map rms over each
  tracer's own area, which made the two look equal; the values here are in map units.)
- **The OUTLIER bit narrows the kernel a little** (82% inside the window).
- **The linear model has almost no redshift selection**: 44% inside the window, 39% above 0.7.
- **Checks.** The target map through the same fit returns its own slice weights to 0.001 (peak
  0.159). The two shuffled runs give χ² = 39.2 and 35.1 for 35 slices, so zero. With the shot
  noise of the slices subtracted (the clustering-redshift convention) the network has
  0.799 ± 0.022 inside the window and 0.080 ± 0.023 above 0.7: the same shape.

What the kernel is not: it is the response of the map to the overdensity of the DESI tracer in
each slice, not a redshift distribution of objects. Other galaxies at the same redshift
contribute, the evolution of the LRG bias is not divided out, and the BGS values are per unit
BGS overdensity (BGS Bright and LRG have different bias and shot noise). Magnification is not
corrected.

## Planck lensing

`nn_06_lensing_z0500.png`, numbers in `data/lensing_summary_z0500.json`. Both networks were
applied to every SPHEREx tile with pixels inside the Planck PR4 lensing mask (8,797 of 12,288
tiles, 3 min on 32 GPUs). Outside the Legacy Surveys area the stellar density input comes
from Gaia DR3 directly; on the training blocks it agrees with the training input to 0.001 dex.
On the training set the new maps reproduce the maps of the training (correlation 0.99999998).

The cross-spectrum with the PR4 convergence is measured as in `tomoilc/apply.py` of
SourceLessPhotoZ: on the training area and on the rest of the sky, inside the lensing mask
(mask > 0.9), with jackknife errors over NSIDE-8 cells, and fitted with one amplitude A to the
prediction from the redshift kernel, `sum_j K_j b_j L_cmb(z_j) C^th_j`. K is the kernel of the
training area on the LRG slices, b_j the slice bias from the slice auto-spectrum, C^th the
Limber spectrum of a slice (CAMB, non-linear, no RSD). The map is not rescaled between areas.

| area | deg² | network + OUTLIER bit | network |
|---|---|---|---|
| training area | 5,372 | 1.05 ± 0.09 | 1.04 ± 0.09 |
| everything else | 22,181 | 1.17 ± 0.06 | 1.17 ± 0.06 |
| — held-out DESI area (validation + test) | 2,204 | 1.04 ± 0.16 | 1.01 ± 0.15 |
| — outside the DESI area | 19,976 | 1.17 ± 0.06 | 1.16 ± 0.06 |
| —— of which with Legacy Surveys imaging | 18,998 | 1.17 ± 0.06 | 1.18 ± 0.07 |
| —— of which without Legacy Surveys imaging | 979 | 0.95 ± 0.22 | 0.95 ± 0.19 |

- **The lensing signal is there at the same amplitude on sky the network never saw.**
  Training area against everything else: 1.05 ± 0.09 and 1.17 ± 0.06, a difference of 1.2σ.
  Outside the DESI area the detection is 19σ; on the 979 deg² without Legacy Surveys imaging
  it is 4 to 5σ.
- **The two networks give the same amplitudes**; the map errors are dominated by the lensing
  noise.
- **The absolute amplitude depends on the kernel convention.** A above uses the kernel fitted
  with the slice shot noise included. With the shot noise subtracted the kernel is 1.9 times
  larger and all amplitudes fall to 0.55 (training) and 0.62 (rest). The truth lies between:
  the first is exact if the map is made of the DESI galaxies themselves, the second if it
  follows the density through other objects. The comparison between areas does not depend
  on this.
- **Check of the prediction.** The DESI target map, whose kernel is known exactly, gives
  A = 0.85 ± 0.10 on the training area and 0.90 ± 0.16 on the held-out area. The photo-z
  counts (other objects, so shot noise subtracted) give 0.85 ± 0.06 and 0.65 ± 0.09. So maps
  with a known kernel come out 10 to 15% below the prediction (1 to 1.5σ), and the network
  sits at 1.2 times the target with the first convention and 0.65 times with the second.

Not included: magnification, the kernel below z = 0.4 (BGS slices; small), the error of
the kernel and of the slice bias. The slice bias comes out at 1.7 to 2.3 over 0.4 < z < 1.1.

## Auto-spectrum and the lensing amplitude it predicts

`nn_07_auto_lensing_z0500.png`, numbers in `data/auto_summary_z0500.json`. The auto-spectrum
of the map (same masks and bands as the lensing measurement) is fitted with two numbers,

    C^mm = b² T + N,     T = sum_j p_j² C^th_j,

with p_j the measured kernel on the LRG slices of the training area, normalised to sum 1 (the
best guess of n(z)), C^th_j the Limber spectrum of the matter in slice j with the halofit
P(k), and N a white noise. The lensing prediction is then `b sum_j p_j L_cmb,j C^th_j` and A
is the measured cross-spectrum over it. b and the cross-spectrum come from the same jackknife
sample. The map amplitude no longer comes from the DESI slices, only the shape of n(z) does.

| map, area | b (map units) | signal / total, ℓ = 55 to 500 | χ² (8 dof) | lensing A |
|---|---|---|---|---|
| network + OUTLIER bit, training area | 0.0177 ± 0.0003 | 0.91 to 0.37 | 3.2 | **0.79 ± 0.07** |
| network + OUTLIER bit, everything else | 0.0184 ± 0.0002 | 0.86 to 0.33 | 5.6 | **0.86 ± 0.04** |
| — held-out DESI area | 0.0168 ± 0.0004 | 1.03 to 0.33 | 10.9 | 0.83 ± 0.13 |
| — outside DESI, with LS imaging | 0.0183 ± 0.0002 | 0.85 to 0.33 | 4.6 | 0.86 ± 0.04 |
| — outside DESI, no LS imaging | 0.0164 ± 0.0008 | 0.94 to 0.27 | 2.4 | 0.78 ± 0.18 |
| network, training area | 0.0984 ± 0.0016 | 0.92 to 0.38 | 2.2 | 0.76 ± 0.07 |
| network, everything else | 0.0998 ± 0.0014 | 0.86 to 0.25 | 1.1 | 0.84 ± 0.04 |
| DESI target map, training area | 1.81 ± 0.04 | 0.84 to 0.28 | 3.0 | 0.85 ± 0.10 |
| DESI target map, held-out area | 1.70 ± 0.06 | 0.96 to 0.25 | 3.9 | 0.96 ± 0.18 |
| LS photo-z counts z < 21, training area | | 0.92 to 0.79 | 2.8 | 0.91 ± 0.06 |
| LS photo-z counts z < 21, held-out area | | 1.05 to 0.72 | 5.3 | 0.73 ± 0.10 |

- **The two-parameter model fits the auto-spectrum** on every area (χ² between 1 and 11 for
  8 degrees of freedom, diagonal jackknife errors).
- **The lensing amplitude is 0.8 to 0.86 of what the auto-spectrum predicts**: 0.79 ± 0.07
  on the training area and 0.86 ± 0.04 on the rest (3σ below 1 in both).
- **The DESI target map gives the same in the same model**: 0.85 ± 0.10 on the training area,
  with b = 1.81 and a noise equal to its shot noise (6.3 x 10⁻⁶ against 6.7 x 10⁻⁶ expected). So
  the network map is as consistent with lensing as the DESI galaxies it was trained on. Whether
  the common 15% is in the model (fiducial amplitude, linear bias with halofit to
  k = 0.4 h/Mpc, no magnification) or in the data was not investigated.
- **b is the same within 4% on the training area and on the rest** (0.0177 and 0.0184, 2σ):
  the map responds to the matter outside the training area as inside. The noise is 20%
  higher outside.
- **This settles the amplitude between the two kernel conventions** of the previous section:
  the b of the auto-spectrum is 1.32 times the kernel with shot noise and 0.70 times the
  kernel with the shot noise subtracted.
- **Signal against noise.** N / b² is 0.9 x 10⁻⁶ for the network with the OUTLIER bit on the
  training area and 1.9 x 10⁻⁶ for the DESI target, so per unit of bias the network map is less
  noisy than the target map; its kernel is wider.
- **Sensitivity to n(z).** Adding the BGS slices below z = 0.4 to n(z) lowers A by 0.035 to
  0.045. The kernel with shot noise subtracted as n(z) changes A by 0.003.

A below 1 can also mean that part of the map power counted as b² T is not matter (anything
with a similar spectrum); the comparison with the DESI target does not exclude this.

## Null test: shuffled tiles

Every tile receives the spectra, NHITS, flags and block values of another tile of similar
coverage (79.5% of the blocks keep data); target and masks stay. Both configurations give zero
on the test area (−0.006 ± 0.019 and 0.002 ± 0.011), so masks, mean subtraction and the
transform make no correlation of their own.

The shuffled runs also show how much the network can memorise. By step 300 the training score
reaches 0.46 (0.36 with the OUTLIER bit) while validation stays at 0.00 (0.02). The kept
steps (57 and 44) have validation scores of 0.05 and 0.04, which is the selection bias of
picking the best of a noisy curve; the test area shows the true value, zero. In the real runs
the gap between train and validation at the end is 0.018 (0.030 with the OUTLIER bit).

## The OUTLIER flag

The first runs fed the OUTLIER bit (FLAGS bit 19) as a data-quality input. The ablation with
the spectra zeroed then still reached 0.40 on test, and 0.013 once the bit was removed, so
the bit alone carries a correlation of 0.40. What was measured about it:

- At pixels that hold a DESI LRG with 0.45 < z < 0.55 (3,628 pixels in 24 tiles) the bit is set
  in 0.3% of the channels between 2.4 and 4.4 µm, against 12–15% for all pixels. At LRG pixels
  with 0.65 < z < 0.85 it is set in 41% of the channels between 1.6 and 2.4 µm, against 17%.
- Against the flux of the same pixel and channel the rate rises from 5–7% at negative flux to
  22–34% at 1–3σ and falls to 0.1–2% above 8σ.
- In one tile the rate is 6–8% where the SOURCE bit is set and 20–28% where it is not.
- The fraction of flagged channels per block, as a map, has no correlation with the target
  (−0.004 ± 0.009): the information is in the pattern over channels and pixels.

**Decision, later withdrawn (see "Own flags from the cube")** (user, 2026-11-23, after checking the SPHEREx flag definitions): OUTLIER is
internal to SPHEREx, a source detection, so OUTLIER and OVERFLOW (bits 19 and 1) are
legitimate inputs. SOURCE (bit 21) involves external catalogues and must not be used; it
was never fed or stored. The network with the bit is therefore the main model and
`--outlier 1` is now the default. With it the network is better (0.713 against 0.612 on
test) and more uniform over the sky (`nn_04_outlier_flag_z0500.png`). The measurements above
stand; my first reading of them (that the bit follows the reference-catalogue source mask)
was wrong.

## The test area and one bad patch

The network without the bit scores 0.10 lower on test than on validation, and its jackknife
error is four times that of the other maps. One test cell explains both:

- Leaving out cell 68 (RA 146°, Dec +14°) raises the test score from 0.612 to 0.695. This cell
  gives 90% of the jackknife variance. The number 0.695 is a post-hoc diagnostic, not a result.
- Inside the cell, one NSIDE-64 pixel (0.84 deg²) at RA 146.95°, Dec +13.25° carries 61% of the
  cell's map variance. The network output there is offset by 6.6 times the rms of the map.
  The flux scatter per block has a median of 4.9 there (sky median 1.9, 99th percentile 4.7).
- The patch lies on the ecliptic. Its cause is the carbon star IRC+10216 (next section).
- The linear model has the same problem with another patch on the ecliptic (RA 115.3°,
  Dec +21.4°, test cell 74): leaving that cell out raises its test score from 0.130 to 0.243.
- The photo-z reference and the network with the OUTLIER bit are much less affected
  (0.003 and 0.016 for cell 68).

## The anomalous patches: IRC+10216 and Jupiter (2026-11-23)

`nn_10_patches_z0500.png`; `scripts/nn_patch_coarse.py`, `scripts/nn_patch_tile.py`; data in
`data/patch_coarse_z0500.npz` and `data/patches_z0500.npz`. Over the whole training set
(11,524 pixels of NSIDE 64, 0.84 deg² each) the two pixels that move the test scores are also
the two with the largest flux scatter: median block scatter 4.90 and 4.57, where the 99.9th
percentile of all pixels is 3.26. Both hold a very bright object.

| | test cell 68 | test cell 74 |
|---|---|---|
| NSIDE-64 pixel, centre | 4365, RA 146.95°, Dec +13.25° | 4783, RA 115.31°, Dec +21.38° |
| object | IRC+10216 (CW Leo, RA 146.989°, Dec +13.279°), carbon star in a dust shell, the brightest object in the sky near 5 µm outside the solar system | Jupiter, inside this pixel from 9 to 21 October 2025 (JPL Horizons), at solar elongation 82° to 93°; the tile was first observed on 7 October 2025 |
| what the images show | halo, diffraction spikes and ghost rings over the whole pixel at 4.4–5 µm; 96% of its image pixels are above twice the tile median (3 to 14% in the other quarters of the tile) | arcs of scattered light along the track of the planet; 72% of the image pixels above twice the tile median at 0.75–1.1 µm |
| raw surface brightness | 10 times the surroundings at 4–5 µm, equal below 1.6 µm | 5 times at 0.75–1.1 µm, with the methane-window spectrum of Jupiter (peaks at 0.9, 1.25, 1.6, 2.7 and 5 µm) |
| scatter after background subtraction | 1σ below 1.6 µm, rising to 13–20σ at 4–5 µm | 7–16σ at 0.75–1.1 µm, 3–8σ at 1.1–1.65 µm, about 1.5σ elsewhere |
| flags | SOURCE on 100% of the channel-pixels, OUTLIER on none (sky: 15%) | as the surroundings; NHITS 8.7 (surroundings 8.6 to 9.5) |
| network output, mean over the pixel, in units of the map rms | −6.6 (first network without the flag), −2.3 (with the flag), −0.3, +0.5, +1.5 (three seeds of wide + 3 x 3) | −1.2, −0.1, +0.3 (three seeds of wide + 3 x 3); +0.2 to +0.6 for the others |

- **In what sense anomalous.** The inputs are outside anything in the training area: surface
  brightness and residual structure 10 or more times the noise over a square degree, in a
  band of wavelengths set by the spectrum of the object, and (for IRC+10216) no OUTLIER flag
  at all. The typical scatter of the mean network output between 0.84 deg² pixels is 0.085 map
  rms, so offsets of 1 to 7 map rms over a whole pixel are 14 to 64 times that, and coherent
  over a degree, which is where the test score is measured.
- **The sign and size of the response differ between networks and seeds** (−6.6 to +1.5 on
  IRC+10216), as expected for extrapolation. That is why one seed of three is unaffected
  and why the test scores scatter while the validation scores do not: the validation area
  happens to hold no such object.
- **Neighbouring pixels of the Jupiter patch are affected too** (scatter 3.0 to 3.5 in four of
  them): the planet moved on into the next tile after 21 October, and its scattered light
  reaches about a degree.
- **Other objects of this kind.** Jupiter in April 2026 (RA 107°, Dec +22.9°) is outside the
  DESI area but inside the whole-sky maps. Saturn in December 2025 (RA 356.2° to 356.8°,
  Dec −4°) is in test cell 271; the linear model reacts there (−0.7 map rms), the networks stay within 0.25. The red supergiant α Her
  (RA 258.7°, Dec +14.4°) gives the fourth-largest scatter and the only other pixel with
  almost no OUTLIER flags; it is in the training area and the networks' output there is
  normal.

**The OUTLIER flag and the SOURCE flag are not independent.** In four tiles, on valid
channel-pixels, OUTLIER is set on 5–7% where SOURCE is set and on 21–22% where it is not,
in every wavelength band; where SOURCE covers everything (IRC+10216) OUTLIER is never set
(0 of 4.7 million channel-pixels). SOURCE is set on 42 to 71% of the channel-pixels. So the
OUTLIER bit, whatever its definition, carries part of the SOURCE mask, which is built from
external catalogues.

**What the pipeline does (user, 2026-11-23, from the SPHEREx documentation).** Detect Outliers
(1) median-filters the calibrated spectral image, (2) masks the pixels already flagged as bad
and the pixels of known astrophysical sources (the SOURCE mask), (3) looks at the residual in
the remaining pixels, (4) finds those above a significance threshold given the variance map,
and (5) sets OUTLIER there. So OUTLIER is a source detection internal to SPHEREx, but it is
only run where SOURCE is not set: step 2 is the cause of the dependence measured above. SOURCE
means a match to a known source, and which catalogues were used is outside our control. The
pattern of OUTLIER bits therefore shows where the catalogue sources are (as holes). The user's
words: "Since we have no control over what source catalogs were used, this is bad." The
network without the bit (`--outlier 0`) is the one that uses SPHEREx measurements only. The
user then looked up how SOURCE is made and withdrew the bit as an input; see "Own flags from
the cube" below.

## List of anomalous patches over the whole sky (2026-11-23)

`nn_11_badpatches.png`; `spherexpump/nn/patches.py`, `scripts/nn_patches.sh`; the list is
`data/bad_patches.csv` (one line per pixel), `data/bad_groups.csv` (one line per group) and
`data/bad_pixels.npz` (the statistic for every pixel); on NERSC
`$PSCRATCH/spherex_ls/nn/lrg/patches/`, with the mask `bad_mask_nside64.npy`.

**Criterion, from the SPHEREx cubes alone.** For each NSIDE-64 pixel (0.84 deg², a quarter of
a tile image): the median over its blocks of the block flux scatter, divided by the median of
the same quantity over the pixels within 4°. A pixel is bad if the ratio is above 1.2.

This is not the fixed cut (scatter above 3.3) proposed in the previous section. Over the
training set the scatter follows the stellar density (correlation 0.96 with the Gaia density),
so a fixed cut mostly selects ordinary sky at |b| ≈ 20° and misses Mira, whose pixel has a
scatter of 2.8 in surroundings of 1.6. The ratio to the surroundings removes the trend and
needs no star catalogue. It has a robust scatter of 2.2% over the sky (3.2% at |b| > 40°), so
1.2 is 6 to 9 times that, and the distribution is one-sided: no pixel is below 1/1.2. The
tail above 1.1 is continuous, so the threshold is a choice; the table gives the cost of others.

All 12,288 tiles were scanned (49,124 pixels with data, 41,225 deg²). On the blocks of the
training set the scan reproduces the scatter stored with the set exactly.

| threshold | pixels | whole sky, deg² | training set, deg² | lensing area, deg² | pixels below 1/threshold |
|---|---|---|---|---|---|
| 1.15 | 474 | 397.5 (0.96%) | 79.6 (1.00%) | 306.0 (1.11%) | 3 |
| **1.2** | **267** | **224.0 (0.54%)** | **41.9 (0.52%)** | **163.9 (0.59%)** | 0 |
| 1.25 | 178 | 149.3 (0.36%) | 22.7 (0.28%) | 101.0 (0.37%) | 0 |
| 1.3 | 124 | 104.0 (0.25%) | 13.3 (0.17%) | 65.5 (0.24%) | 0 |
| 1.5 | 53 | 44.4 (0.11%) | 4.0 (0.05%) | 23.9 (0.09%) | 0 |
| 2.0 | 15 | 12.6 (0.03%) | 1.2 (0.01%) | 5.7 (0.02%) | 0 |

Areas count the blocks with data in the bad pixels: of the whole sky, of the DESI training
set (7,982 deg²), and of the area of the lensing cross-spectra (27,553 deg²). At 1.2 the
training set loses 27.6 deg² of the train part (0.49%, 55 pixels), 3.8 deg² of validation
(0.47%, 9 pixels) and 10.5 deg² of test (0.67%, 19 pixels).

**What is on the list (threshold 1.2).** 267 pixels in 168 groups of touching pixels: 136
single pixels, 19 pairs, and 13 larger groups. 237 pixels are at |b| ≥ 20°. 68 groups touch
the training set.

**Check against 2MASS (not used for the list; `scripts/nn_patch_identify.py`).**

| K magnitude of a star (|b| ≥ 20°) | stars | its pixel is on the list | median ratio |
|---|---|---|---|
| below −2 | 13 | 92% | 2.10 |
| −2 to −1 | 29 | 83% | 1.37 |
| −1 to 0 | 95 | 52% | 1.20 |
| 0 to 1 | 264 | 13% | 1.11 |
| 1 to 2 | 819 | 2.8% | 1.06 |
| 2 to 3 | 2,015 | 1.2% | 1.03 |

In the other direction, of the 151 groups at |b| ≥ 20°, 118 have a 2MASS star with K < 1 within
0.9° of one of their pixels and 133 one with K < 2. The first groups are β Gru, Arcturus,
IRC+10216 (joined with R Leo, 1.8° away, in one group), the SMC, Mira, Aldebaran, R Dor, the
Orion Nebula, β Peg, W Hya (names are my identification from the 2MASS position). Of the 18
groups without a K < 2 star, six are identified: the LMC, the SMC, M31, the Fornax dwarf
galaxy, Jupiter in October 2025 and Saturn. One (group 125) belongs to the ten-pixel
structure described below. The other eleven are single pixels or small groups with ratios
1.20 to 1.28 and are not identified.

- The two patches that moved the test scores are groups 3 (IRC+10216, ratio 3.11, four
  pixels) and 23 (Jupiter in October 2025, ratio 1.62, three pixels). Jupiter's April 2026
  position is group 29 (ratio 1.50, two pixels), outside the training set.
- Saturn at its June 2025 quadrature is on the list: group 59 (pixel 18082, RA 2.11°,
  Dec −1.19°, ratio 1.33, 923 blocks of the train part, no 2MASS star with K < 4). JPL
  Horizons puts Saturn 0.31° to 0.45° from the pixel centre from 19 June to 10 July 2025, at
  elongation 87° to 106°. Saturn in December 2025 (test cell 271) is just below the threshold
  (ratios 1.19 and 1.18); a threshold of 1.15 includes it.
- The largest groups are galaxies and nebulae, not instrumental: the Large Magellanic Cloud
  (27 pixels), the Small Magellanic Cloud (18), M31 (5), the Orion Nebula (5). They are
  outside the training set.
- One group of ten pixels at RA 221°, Dec +14.4° (b = +61°, ratios 1.21 to 1.35; group 125
  next to it belongs to the same structure) is not explained. It holds a 2MASS star with
  K = −0.68 (RA 221.53°, Dec +15.13°), which by the table above accounts for one pixel at a
  ratio near 1.2, not for ten; the ecliptic is 30° away. Its coverage is normal (NHITS
  10.4 against 10.4 around it). In three of the four quarters of its central tile the rms of
  the background-subtracted flux is 20 to 50% above that of the neighbouring tile from 0.75
  to 3.8 µm. Only 334 of its blocks are in the training set.
- The bad pixels are not places of low coverage: over the 35,160 pixels with an NHITS map the
  correlation between the scatter ratio and the NHITS ratio (same local normalisation) is
  −0.03, and no bad pixel has NHITS below 0.9 of its surroundings.
- At |b| < 10° the list is not complete: the scatter there (median 5.4 to 7.1) is close to the
  clip at 10, and only 10 pixels are flagged.

The mask is not applied anywhere yet: no run was retrained or re-evaluated with it.

## Own flags from the cube (2026-11-23)

Numbers in `data/own_flags.json`; code `--own` in `train.py`, `local_sigma` in `model.py`.

**What SOURCE is (user, from the SPHEREx Explanatory Supplement of November 2026, section
3.2.9).** SOURCE is made from the SPHEREx Reference Catalog, about 5.8 billion sources
compiled from Gaia, Pan-STARRS1, the DESI Legacy Imaging Surveys, 2MASS, AllWISE and CatWISE,
plus known Solar System objects. Unresolved objects brighter than AB 19 in the band are masked
with a radius set by their predicted brightness; a pixel gets the flag if 20% of its area is
inside a mask. The full description is in `docs/NN.md`. The Legacy Surveys are the parent
catalogue of the DESI targets. The user's conclusion: "OUTLIER and SOURCE flags carry external
infromation with a totally insane selection function. Not good. But it is also clear they
help." The user then proposed flags made from the cube itself: per tile and channel a median
and an rms, and a flag for what sticks out, at several thresholds.

**What the two flags look like in the cube** (three tiles of the training set, good channels,
flux minus the cell median in units of the tile's noise in that channel):

| | tile 1933 | tile 4512 | tile 6824 |
|---|---|---|---|
| SOURCE set, fraction of channel-pixels | 0.572 | 0.414 | 0.574 |
| OUTLIER set | 0.144 | 0.150 | 0.146 |
| OUTLIER where SOURCE is set / not set | 0.072 / 0.241 | 0.066 / 0.209 | 0.072 / 0.246 |
| flux of the OUTLIER channel-pixels, median (5th to 95th percentile) | 0.35 (−0.86 to 2.22) | 0.50 (−0.87 to 2.29) | 0.35 (−0.88 to 2.12) |
| flux above 3σ, fraction of channel-pixels (below −3σ) | 0.098 (0.0015) | 0.056 (0.0012) | 0.092 (0.0009) |
| of those above 3σ: SOURCE set / OUTLIER set | 0.981 / 0.028 | 0.963 / 0.049 | 0.984 / 0.025 |
| OUTLIER channel-pixels above 3σ | 0.019 | 0.018 | 0.016 |
| pixels above 3σ in at least one channel | 0.402 | 0.280 | 0.354 |
| pixels with OUTLIER in at least one channel | 0.832 | 0.895 | 0.830 |

- **OUTLIER does not mark what is bright in the cube.** Its channel-pixels have a median flux of
  0.35 to 0.5σ, and 2% of them are above 3σ. With about 10 exposures per channel-pixel, a rate
  of 21 to 25% outside SOURCE is what a cut near 2σ on single exposures gives from noise alone
  (1 − 0.977¹⁰ = 0.21); that reading is mine and is not checked against the pipeline.
- **What is bright in the cube lies under SOURCE**: 96 to 98% of the channel-pixels above 3σ.
- **OUTLIER gives SOURCE away.** A pixel with no OUTLIER bit in a whole band of 17 channels is
  under SOURCE (more than half of the band) in 86 to 98% of the cases, against 21 to 44% for
  the other pixels (18 band-tile cases). From the density of the bit in 5 x 5 pixels x 9
  channels, SOURCE is predicted per channel-pixel with an area under the ROC curve of 0.79 to
  0.82; where that density is below 0.05, SOURCE is set in 98.5 to 99.0% of the cases.
- This also explains the measurement of the section "The OUTLIER flag": at the pixels of DESI
  LRGs at z ≈ 0.5 the bit is set in 0.3% of the channels between 2.4 and 4.4 µm against 12 to
  15% elsewhere. Those galaxies are in the Reference Catalog and masked there.

**Can the network find such pixels without a flag?** Its flux input is already the flux minus
the median of the 13.7' cell, in units of the all-sky noise of the channel, so a threshold on
it is something the spectral CNN can form. What it does not have is the noise of the tile:
the ratio of tile noise to all-sky noise is 0.73 to 1.66 over the 64 sample tiles (median over
channels), so 3σ of the tile is 2.2 to 5.0 in the units of the input. The own flags supply
that and nothing else. A per-pixel flag "above 2σ in at least one channel" is of no use: with
96 channels noise alone sets it on 89% of the pixels (measured: 62 to 67%).

**Test.** Chosen configuration (wide + 3 x 3, no stellar density), z = 0.5, 300 steps, three
seeds each. Own flags: flux above 2, 3 and 5 times the tile's noise in that channel, three
more inputs along the 102 channels (set on 9 to 13%, 5.5 to 9% and 3.4 to 6% of the
channel-pixels). Validation score:

| inputs | parameters | three seeds | mean ± scatter |
|---|---|---|---|
| spectra, NHITS, OUTLIER bit (runs `wc_s*`, from before) | 90,401 | 0.7581, 0.7556, 0.7513 | 0.7550 ± 0.0034 |
| spectra, NHITS (`wc_nobit_s*`) | 90,209 | 0.7487, 0.7494, 0.7505 | **0.7495 ± 0.0009** |
| spectra, NHITS, own flags (`wc_own_s*`) | 90,689 | 0.7517, 0.7388, 0.7470 | 0.7458 ± 0.0065 |

- **The OUTLIER bit is worth 0.0055 ± 0.0020 on validation in this configuration.** The
  baseline network gained 0.024 from it (0.713 to 0.737, one seed each), and the 0.10 on test
  was mostly the IRC+10216 patch. The wider network gets most of it from the spectra.
- **The own flags do not help**: −0.0037 ± 0.0038 against no flag. They slow the start of the
  training (validation 0.47 at step 50 against 0.55), and the seed scatter is 0.0065 against 0.0009. This is as
  expected if the flags are a function of an input the network already has.
- The network without any flag is the clean one: 0.7495 on validation, seed scatter 0.0009.
- The test area was not looked at for these runs.

**Per-pixel χ² over all channels (2026-11-24; runs `wc_chi2_s*`, jobs 61910422 to 61910424).**
The user's second proposal: one statistic per pixel from all its channels,
z = (χ² − N) / sqrt(2N) with χ² the sum of (flux / tile noise)² over the N valid channels.
It is fed to the spectral CNN as five more inputs with the same value in all 102 channels:
asinh(z / 3) and the flags z > 3, 10, 30, 100 (`--chi2 3,10,30,100`). The flags are set on 23 to
39%, 16 to 29%, 11 to 21% and 7 to 11% of the pixels (first 20,000 blocks of five GPU ranks, printed by the runs).
`nn_14_flag_inputs.png`, histories in `data/chi2/histories.json`.

| inputs | parameters | validation, three seeds | mean ± scatter | train, three seeds |
|---|---|---|---|---|
| spectra, NHITS (`wc_nobit_s*`) | 90,209 | 0.7487, 0.7494, 0.7505 | 0.7495 ± 0.0009 | 0.759, 0.764, 0.768 |
| spectra, NHITS, own flags (`wc_own_s*`) | 90,689 | 0.7517, 0.7388, 0.7470 | 0.7458 ± 0.0065 | 0.762, 0.749, 0.759 |
| spectra, NHITS, χ² inputs (`wc_chi2_s*`) | 91,009 | 0.7029, 0.7323, 0.5290 | 0.655 ± 0.110 | 0.717, 0.742, 0.551 |

- **The χ² inputs make the result worse**: all three seeds are below every seed without flags,
  by 0.017, 0.047 and 0.221 against the mean without flags.
- **It is the optimisation that suffers, not the generalisation.** The train score is lower by
  the same amount (train − validation is 0.009 to 0.022, as for the other two sets). At step 50
  the validation score is 0.20 to 0.30 against 0.53 to 0.57 without flags, and at step 100 it is
  0.34 to 0.54 against 0.70. The gradient norm between steps 100 and 200 is 7,800 to 10,000
  (median) against 600 to 1,350.
- **So this run does not show that the statistic carries no information**; it shows that these
  five inputs, fed this way, slow the training so much that 300 steps with the cosine schedule
  are not enough. Seed 2 was still gaining 0.006 in its last 20 steps (the others 0.001; no
  flags 0.0004).
- Likely cause (mine, not tested): the inputs are constant along wavelength and large
  (asinh(z / 3) is above 4.2 on 7 to 11% of the pixels, where all four flags are also 1), so
  at the start they dominate the output of the convolutions over the flux, which is of order
  0.3 per channel.
- A fairer test would give the statistic to the network after the convolutions (appended to
  the 32 features per pixel) or as one input of unit variance. Not run. The expected gain is
  small: the own flags, which add the same missing piece (the noise of the tile), gave none.
- Each step takes 8.27 s against 7.38 s without flags; the own-flag runs, which need the same
  tile noise per pixel, take 8.03 s.
- The test area was not used for these runs. The log of each run prints its test score, and I
  saw those lines when collecting; they played no part in anything written here.

**Not clean yet.** The background (median of the non-OUTLIER pixels of each 13.7' cell) and
the all-sky noise per channel are computed leaving out the OUTLIER pixels, in `cache.py`. With
a background from all valid pixels and one 3σ clip the level moves by −0.06 to +0.02σ (median
over a tile, three tiles). Removing this use needs a rebuild of the cache; it has not been
done.

## Bias of the DESI tracers (2026-11-24)

Needed for targets whose redshift window straddles tracers, and to turn a kernel measured
against galaxies into a response to matter. Method: `docs/NN.md`, "Bias of the DESI tracers".

**Measurement.** Auto-spectra of each tracer in Gaussian redshift windows (σ = 0.03 for BGS
Bright and LRG, 0.04 for ELG, 0.06 for QSO; centres 2σ apart), on the tracer's own footprint
(8,000 to 8,900 deg²), bands of 20 in ℓ, errors from 299 to 321 jackknife cells. Theory from
CAMB with the window n(z)G(z): matter with halofit, redshift-space distortion, no
magnification. Fit per window of b and of a white term s × (Poisson shot noise) for
k ≤ 0.4 h/Mpc; then b alone for k ≤ 0.15 h/Mpc with that white term.

![bias](nn_12_bias.png)

*Filled: with the white term. Open: Poisson shot noise only. Right: the fitted white term.*

**Smooth b(z)** (quadratic in z per tracer, k ≤ 0.4 h/Mpc with the white term; this is what
`bias_of` returns):

| tracer | measured range | b at | | | | error of one window |
|---|---|---|---|---|---|---|
| BGS Bright | 0.08 to 0.43 | z = 0.1: 1.03 | 0.2: 1.14 | 0.3: 1.31 | 0.4: 1.55 | 0.02 to 0.04 |
| LRG | 0.46 to 1.03 | z = 0.5: 1.70 | 0.7: 1.90 | 0.9: 2.03 | 1.0: 2.07 | 0.02 to 0.05 |
| ELG | 0.88 to 1.51 | z = 0.9: 1.02 | 1.1: 1.17 | 1.3: 1.32 | 1.5: 1.49 | 0.02 to 0.03 |
| QSO | 0.93 to 1.98 | z = 1.0: 1.60 | 1.2: 1.80 | 1.5: 2.10 | 1.8: 2.40 | 0.05 to 0.06 |

The fit for k ≤ 0.15 h/Mpc gives the same b to 1.4% in every window of every tracer.

**Goodness of fit.** One figure per tracer, one panel per window, both fits and the
residuals:

![BGS](nn_12_bias_cl_BGS_BRIGHT.png)
![LRG](nn_12_bias_cl_LRG.png)
![ELG](nn_12_bias_cl_ELG_LOPnotqso.png)
![QSO](nn_12_bias_cl_QSO.png)

| tracer | χ² / dof, k ≤ 0.4, white term fitted | same, Poisson shot noise only | χ² / dof, k ≤ 0.15 | white term s |
|---|---|---|---|---|
| BGS Bright | 44 / 74 | 50 / 81 | 12 / 21 | −0.16 ± 0.07 at z = 0.31; elsewhere consistent with 0 (errors 0.02 to 0.10) |
| LRG | 239 / 365 | 468 / 376 | 93 / 124 | +0.03 to +0.10 (each 2 to 6σ) |
| ELG | 326 / 435 | 508 / 444 | 131 / 152 | −0.04 to −0.01 (each 2 to 6σ) |
| QSO | 384 / 550 | 389 / 560 | 136 / 193 | 0.000 ± 0.004 |

- **The white term matters for LRG and ELG.** Without it b for k ≤ 0.4 is 3 to 5% higher for
  LRG and 3 to 8% lower for ELG, and the two ranges of k disagree. With it they agree.
  For LRG the sign is that of a one-halo term. For ELG the shot noise is 1 to 4% below
  Poisson; I have not looked for the cause (fibre assignment and the completeness weights are
  candidates).
- **The errors are probably about 20% too large.** χ² per degree of freedom is 0.6 to 0.75 for
  all four tracers, and the jackknife errors of the bands are 1.05 (QSO) to 1.3 (ELG) times
  the Gaussian expectation. I did not rescale them.
- **Scatter around the quadratic.** Largest deviations: ELG at z = 1.36 (2.9σ low) and QSO at
  z = 1.16 (2.3σ low). Neighbouring windows overlap, so these χ² (in the legend of the first
  figure) are only indicative.
- **Where tracers overlap in redshift** the biases differ by up to a factor of two: at z = 0.9
  to 1.0, LRG 2.03 to 2.07, QSO 1.50 to 1.60, ELG 1.02 to 1.09. BGS Bright (1.65 ± 0.03 at
  z = 0.43) and LRG (1.67 ± 0.03 at z = 0.46) happen to meet.
- **Not included:** magnification bias (matters most for QSO and for the highest windows),
  scale-dependent bias beyond the white term, and the mask is not deconvolved. b is relative
  to cold dark matter + baryons in the Planck 2018 cosmology of `lensing.COSMO`.

Data: `spherexpump/nn/desi_bias.json`; measured spectra in `data/bias/`.

## Redshift kernel of the no-flag network, Gaussian windows, times b(z) (2026-11-24)

First kernel of the network without any flag input (`wc_nobit`, seeds 0 to 2), and the first
with Gaussian redshift windows (σ = 0.01, centres 0.02 apart; 34 LRG windows from 0.42 to
1.08, 24 BGS Bright windows from 0.02 to 0.48). Train and validation areas only; the test
area was not looked at. Method: `docs/NN.md`, "Redshift kernel".

![kernel](nn_13_kernel_bias.png)

*Mean of the three seeds, each in units of its own kernel summed over the LRG bins; training
area. Left: per unit galaxy overdensity. Right: times b(z) of the tracer.*

Kernel times b(z), BGS Bright below z = 0.42 and LRG above, bins from 0.02 to 1.08:

| | train | validation |
|---|---|---|
| mean z | 0.543 ± 0.007 | 0.544 ± 0.015 |
| rms width | 0.120 ± 0.011 | 0.130 ± 0.021 |
| fraction at z < 0.4 | 0.029 ± 0.008 | 0.049 ± 0.020 |
| fraction at 0.4 < z < 0.6 | 0.787 ± 0.015 | 0.759 ± 0.033 |
| fraction at z > 0.6 | 0.184 ± 0.015 | 0.192 ± 0.031 |
| fraction at z > 0.7 | 0.088 ± 0.015 | 0.102 ± 0.032 |

- **The low-redshift side is clean.** Nothing below z = 0.35; this side was not measured
  before (BGS windows).
- **There is a tail above z = 0.65**: 9 to 10% of the response to matter lies above z = 0.7,
  at 0.5 to 1.5% per bin out to z = 1. The target has 4% above 0.6 in this measurement.
- **The bias correction changes little for this target**: the mean redshift moves by +0.006
  and the fraction inside 0.4 to 0.6 drops by 0.02, because b of LRG rises only from 1.6 to
  2.1 across the window and its tail.
- **BGS Bright and LRG agree where both measure** (bins at 0.43, 0.45, 0.47): ratio of the
  kernels BGS / LRG 0.913 ± 0.029 as measured, 0.944 ± 0.030 times b(z) on the training area,
  and 1.02 ± 0.08 on validation. The three seeds give the same ratio to 0.01. The b(z) used
  here is the end of each quadratic (BGS is measured to 0.43, LRG from 0.46), so the 3% the
  correction contributes is not well determined.
- **Bins beyond the first or last window centre are not used.** There the windows cover a bin
  only partly and the kernel comes out low (the first version of this comparison included
  them and gave a ratio of 0.80).
- **Check of the shot noise**: the pair shot noise from the catalogue equals the pixel sums on
  the diagonal to 5 × 10⁻⁸.

This kernel is against galaxies of the same catalogue the network was trained on (LRG), so
any response to individual LRGs beyond the linear matter term is in it. The agreement with BGS
Bright within 6 ± 3% limits that only in three bins.

The kernel, lensing and auto-spectrum sections above are from the network with the OUTLIER
bit and top-hat slices; they are not redone.

Data: `data/gauss/` (`kernel_fit_z0500.npz`, `kernel_summary.json`).

## Why it works (not tested)

At pixels holding a z ≈ 0.5 LRG the mean flux is 3.4σ per channel (0.9σ for all pixels, 1.9σ for
LRGs at 0.65 < z < 0.85), so such a galaxy is detected at high significance in the sum over
channels and its spectrum has a shape to recognise. The network reaches nearly the level of
counts of catalogued galaxies selected by photo-z, which suggests that it finds individual
bright galaxies near z = 0.5. This was not checked. The check would be the mean network output
at the positions of DESI objects as a function of their redshift.

## Architecture tests (2026-11-23)

The six items of `NN_TODO.md`, nine runs, all with the OUTLIER bit. `nn_08_variants_z0500.png`,
numbers in `data/variants_z0500.json`. Compared on the validation area only (10% of the sky);
the test scores of these runs were not looked at. The kernel column is the fraction of the
redshift kernel inside z0 ± 2σ on the validation area (LRG slices).

| run | parameters | validation | train − validation | kernel inside 0.4–0.6 |
|---|---|---|---|---|
| baseline, seed 0 (first run) | 29,489 | 0.7373 | 0.030 | 0.810 ± 0.013 |
| baseline, seed 0 again (code of today) | 29,489 | 0.7370 | 0.025 | |
| baseline, seed 1 | 29,489 | 0.7213 | 0.026 | 0.794 ± 0.014 |
| baseline, seed 2 | 29,489 | 0.7112 | 0.023 | 0.779 ± 0.015 |
| 600 steps (kept step 249) | 29,489 | 0.7391 | 0.033 | 0.817 ± 0.014 |
| 3 x 3 pixel context, mean pooling | 33,041 | 0.7381 | 0.012 | 0.805 ± 0.018 |
| spectral CNN twice as wide | 84,289 | **0.7461** | 0.024 | 0.817 ± 0.016 |
| no stellar density input | 29,489 | 0.7356 | 0.039 | 0.813 ± 0.016 |
| flux scale 1σ | 29,489 | 0.7231 | 0.020 | 0.804 ± 0.014 |
| flux scale 10σ | 29,489 | 0.7313 | 0.028 | 0.797 ± 0.014 |

1. **Seeds.** Three seeds of the baseline give 0.7370, 0.7213 and 0.7112: mean 0.7232, scatter
   0.013. The same seed run twice agrees to 0.0003. Every variant below is one run, so only
   differences well above 0.013 count. The runs of this report used seed 0, the best of the
   three.
2. **Longer training does not help.** With 600 steps the validation score peaks at step 249
   (0.7391) and falls to 0.718 at step 600 while the training score rises to 0.811. The network
   is not under-trained; beyond 250 steps it memorises.
3. **3 x 3 pixel context**: 0.7381, equal to the baseline of the same seed number, with the
   smallest gap between training and validation (0.012 against 0.023–0.030). Not better on
   validation, but it overfits least.
4. **Wider spectral CNN**: 0.7461, the best run, 0.009 above the best baseline seed and 1.8
   scatters above the seed mean. Not established with one seed. Its redshift kernel is not
   narrower (0.817 ± 0.016 inside the window against 0.810 ± 0.013), so the width of the
   kernel is not a capacity limit of the spectral part. A step takes 7.6 s instead of 4.6 s.
5. **Stellar density input**: without it 0.7356 against 0.7370 (same initial weights). It can
   be dropped.
6. **Flux scale**: 0.7231 (1σ) and 0.7313 (10σ) against 0.7370 at 3σ (same initial weights).
   No gain from either.

No variant is separated from the baseline by more than two seed scatters. The two candidates
are the wider spectral CNN and the 3 x 3 block network; deciding between them, or combining
them, needs about two more seeds each.

## Architecture decision on three targets (2026-11-23)

`nn_15_architecture.png` (`scripts/make_arch_plot.py`): the chosen network as it is implemented,
without any flag input (90,209 parameters: 70,528 in the spectral network per pixel, 19,681 in
the block network), and the loss. Layer table in `docs/NN.md`, section "Model".

`nn_09_configs.png`, numbers in `data/configs.json`. Four configurations, three seeds each,
on three targets: the z = 0.5 target of this report, DESI LRG at z = 0.8 ± 0.06
(effective number 721,141, ℓmax 776) and DESI BGS Bright at z = 0.3 ± 0.05 (876,243, ℓmax
333). The new targets are defined on the same blocks and split; BGS Bright has randoms on 72%
of the blocks, the rest do not count, and 30% of the BGS footprint lies outside the block set.
Validation score, mean ± scatter over the seeds:

| configuration | parameters | LRG z = 0.5 | LRG z = 0.8 | BGS z = 0.3 |
|---|---|---|---|---|
| baseline | 29,489 | 0.7232 ± 0.0130 | 0.6727 ± 0.0104 | 0.8806 ± 0.0098 |
| 3 x 3 pixel context (`--block conv3`) | 33,041 | 0.7386 ± 0.0103 | 0.6868 ± 0.0030 | 0.8907 ± 0.0032 |
| wide spectral CNN (`--nfeat 32 --width 32,64,64,64`) | 84,289 | 0.7415 ± 0.0063 | 0.6877 ± 0.0027 | 0.8669 ± 0.0422 |
| **wide + 3 x 3** | 90,401 | **0.7550 ± 0.0034** | **0.7007 ± 0.0056** | **0.8978 ± 0.0049** |
| wide + 3 x 3 minus baseline | | +0.032 ± 0.008 | +0.028 ± 0.007 | +0.017 ± 0.006 |

All runs are without the stellar density input, except the baseline at z = 0.5 and the seed-0
runs of the two single changes at z = 0.5.

- **The combination wins on all three targets**, by 4.1σ, 4.1σ and 2.7σ over the baseline. At
  z = 0.5 and 0.8 every seed of it is above every seed of the other configurations.
- **The two changes add**: +0.015 (3 x 3) and +0.018 (wide) give +0.032 together at z = 0.5;
  +0.014 and +0.015 give +0.028 at z = 0.8.
- **The 3 x 3 context makes training more repeatable**: the seed scatter falls from 0.010 to
  0.003 on the two new targets, and the gap between training and validation is halved.
- **One wide run failed to train**: seed 2 at z = 0.3 lost 0.27 in validation at step 26 and
  had not recovered at step 300 (0.818). Without it the wide configuration is at 0.891 there.
  None of the nine runs with the combination did this.
- **Levels on the new targets.** With the combination the validation correlation per band goes
  from 0.89 to 0.60 at z = 0.8 (noiseless-tracer ceiling 0.95 to 0.55) and from 0.95 to 0.86
  at z = 0.3 (ceiling 0.98 to 0.82): above the ceiling at high ℓ on both, as at z = 0.5.
- **Averaging the maps of the three seeds** (z = 0.5) gains 0.006 to 0.010 over the mean seed:
  0.7336, 0.7472, 0.7501 and 0.7608 for the four configurations.

**Test area for the chosen configuration** (wide + 3 x 3), looked at after the choice:

| target | test, three seeds | validation, three seeds |
|---|---|---|
| LRG z = 0.5 | 0.707 ± 0.043, 0.745 ± 0.013, 0.596 ± 0.150 | 0.758, 0.756, 0.751 |
| LRG z = 0.5, mean map of the seeds | 0.734 ± 0.025 | 0.761 |
| LRG z = 0.8 | 0.645, 0.639, 0.594 | 0.707, 0.698, 0.697 |
| BGS z = 0.3 | 0.893, 0.896, 0.890 | 0.901, 0.900, 0.892 |

The scatter on test at z = 0.5 is one cell: without test cell 74 (RA 118°, Dec +19°, the patch
that also hit the linear model) the three seeds score 0.745, 0.747 and 0.744, and the mean
map 0.753. Two of the three seeds react to the patch, one does not. The z = 0.8 test
scores are 0.06 to 0.10 below validation, probably for the same reason (no jackknife was run
there). So the validation gains are real, but a map for use needs the bad patches masked
before the test numbers mean much. BGS at z = 0.3 is not affected.

## More features and a higher ℓmax (2026-11-25)

Last architecture check before production, on the network without any flag input (`wc_nobit`):
48 per-pixel features instead of 32 (`--nfeat 48`, 108,145 parameters instead of 90,209), the loss
up to ℓ = 800 instead of 0.4 h/Mpc × χ(z0) (`--lmax 800`), and both. Three seeds each, 300 steps,
on the three targets. At z = 0.8 the target already goes to ℓ = 776, so only the features were
changed there. Runs with a different ℓmax are scored on different bands; all runs of a target
were therefore evaluated again on the same bands (`spherexpump/nn/bandeval.py`; it reproduces the
runs' own scores). Validation area only, mean ± scatter of the three seeds; the test area was
not looked at.

| target, bands | fiducial | 48 features | ℓ to 800 | both |
|---|---|---|---|---|
| BGS z = 0.3, ℓ ≤ 333 (its own) | 0.8987 ± 0.0017 | 0.8973 ± 0.0002 | 0.8947 ± 0.0078 | 0.9028 ± 0.0037 |
| BGS z = 0.3, ℓ ≤ 800 | 0.8175 ± 0.0006 | 0.8176 ± 0.0004 | 0.8226 ± 0.0067 | 0.8297 ± 0.0037 |
| LRG z = 0.5, ℓ ≤ 526 (its own) | 0.7495 ± 0.0009 | 0.7446 ± 0.0042 | 0.7495 ± 0.0036 | 0.7505 ± 0.0067 |
| LRG z = 0.5, ℓ ≤ 800 | 0.6969 ± 0.0014 | 0.6923 ± 0.0039 | 0.6981 ± 0.0040 | 0.6993 ± 0.0064 |
| LRG z = 0.8, ℓ ≤ 776 (its own) | 0.6940 ± 0.0057 | 0.6889 ± 0.0110 | | |

Difference from the fiducial, with the error of the difference of the two means:

| target, bands | 48 features | ℓ to 800 | both |
|---|---|---|---|
| BGS z = 0.3, ℓ ≤ 333 | −0.0015 ± 0.0010 | −0.0040 ± 0.0046 | +0.0041 ± 0.0023 |
| BGS z = 0.3, ℓ ≤ 800 | +0.0001 ± 0.0004 | +0.0051 ± 0.0039 | +0.0122 ± 0.0022 |
| LRG z = 0.5, ℓ ≤ 526 | −0.0049 ± 0.0025 | 0.0000 ± 0.0021 | +0.0010 ± 0.0039 |
| LRG z = 0.5, ℓ ≤ 800 | −0.0046 ± 0.0024 | +0.0012 ± 0.0024 | +0.0024 ± 0.0038 |
| LRG z = 0.8, ℓ ≤ 776 | −0.0051 ± 0.0072 | | |

- **48 features alone gain nothing** on any target (−0.002, −0.005, −0.005), and the seed scatter
  grows at z = 0.5 and 0.8.
- **Training to ℓ = 800 does not change the bands the target already had** (0.000 ± 0.002 at
  z = 0.5, −0.004 ± 0.005 at z = 0.3).
- **One effect is significant: at z = 0.3 the bands above ℓ = 333**, which the fiducial never
  trained on. With both changes the correlation there rises by 0.009 to 0.020 per band (from
  0.84–0.75 to 0.855–0.77), +0.012 ± 0.002 on the score to ℓ = 800, and the bands below 333 do
  not lose (+0.004 ± 0.002). With ℓ = 800 alone the gain above 333 is about half of that and the
  bands below lose 0.004.
- **At z = 0.5 the same change does nothing significant** (+0.002 ± 0.004 to ℓ = 800): there the
  fiducial trains to ℓ = 526 and the bands from 526 to 800 follow.
- ℓ = 333 to 800 at z = 0.3 is k = 0.4 to 0.96 h/Mpc. On these scales a good part of the
  correlation with the target is expected to be with its individual galaxies rather than with
  the matter field (not measured here).

So the fiducial stays: 32 features, loss to 0.4 h/Mpc × χ(z0). If the small scales at low
redshift are wanted in production, the choice to make is the k cut of the low-redshift windows
(with 48 features there), not a change of the network everywhere.

The z = 0.3 and z = 0.8 baselines here (`z0300_wc_nobit`, `z0800_wc_nobit`) are the first without
the OUTLIER bit on these targets: 0.8987 and 0.6940, against 0.8978 and 0.7007 with the bit in
the table of the previous section. The bit is worth nothing at z = 0.3 and at most 0.007 ± 0.005
at z = 0.8.

Data: `data/f48l800/` (`summary.json`, and per run and band `bandeval_<target>_*.json`).

## Off-window penalty (2026-11-26)

The kernel of the no-flag network has 9 to 10% of its response above z = 0.7. A term was added
to the loss that punishes correlation with DESI windows away from the target (`--off`, `--lam`;
`docs/NN.md`). For every off window o and every band, the part of o that is a multiple of the
target is taken out, and the map's correlation with the rest ("leak") is squared, weighted
like the score and summed; the loss is −score + λ × this sum. A map proportional to the target
has no penalty. Off windows here: BGS Bright at z = 0.3 and LRG at z = 0.65, 0.70, 0.75, 0.80,
0.90, 1.00 (σ = 0.05). No extra transforms per step; the step time is unchanged (7.4 s).

One run each for λ = 0.3, 1, 3, 10, 30 (seed 0, fiducial network, 300 steps) against
`wc_nobit_s0`, and λ = 3 with seed 1 against `wc_nobit_s1`. Validation area; the test area was
not evaluated.

![penalty](nn_16_penalty.png)

Seed 0:

| | no penalty | λ = 0.3 | λ = 1 | λ = 3 | λ = 10 | λ = 30 |
|---|---|---|---|---|---|---|
| validation score | 0.7487 | 0.7235 | 0.7391 | 0.7415 | 0.7248 | 0.6827 |
| leak into z = 0.65 | 0.112 | 0.096 | 0.058 | 0.037 | 0.033 | 0.027 |
| leak into z = 0.70 | 0.083 | 0.053 | 0.029 | 0.018 | 0.017 | 0.016 |
| leak into z = 0.75 | 0.073 | 0.035 | 0.023 | 0.023 | 0.021 | 0.022 |
| leak into z = 0.80 | 0.065 | 0.022 | 0.018 | 0.020 | 0.017 | 0.019 |
| leak into z = 0.90 | 0.031 | −0.005 | −0.008 | −0.010 | −0.011 | −0.013 |
| kernel × b: fraction at 0.4 < z < 0.6 | 0.752 | 0.813 | 0.853 | 0.874 | 0.875 | 0.844 |
| kernel × b: fraction at z > 0.6 | 0.195 | 0.126 | 0.098 | 0.081 | 0.079 | 0.088 |
| kernel × b: fraction at z > 0.7 | 0.106 | 0.036 | 0.032 | 0.033 | 0.033 | 0.040 |
| kernel × b: mean z | 0.544 | 0.519 | 0.516 | 0.515 | 0.514 | 0.510 |

The jackknife error of each fraction on the validation area is 0.03 to 0.05, but the runs share
the sky, so the differences are known better. Paired differences from the run without penalty:

| | fraction at 0.4 < z < 0.6 | fraction at z > 0.7 | mean z | score |
|---|---|---|---|---|
| λ = 0.3, seed 0 | +0.062 ± 0.012 | −0.070 ± 0.013 | −0.025 ± 0.007 | −0.025 |
| λ = 1, seed 0 | +0.102 ± 0.012 | −0.074 ± 0.009 | −0.027 ± 0.004 | −0.010 |
| λ = 3, seed 0 | +0.123 ± 0.017 | −0.073 ± 0.011 | −0.029 ± 0.005 | −0.007 |
| λ = 3, seed 1 | +0.106 ± 0.018 | −0.059 ± 0.010 | −0.025 ± 0.004 | −0.014 |
| λ = 3, seed 0, training area | +0.135 ± 0.006 | −0.083 ± 0.004 | −0.037 ± 0.002 | −0.001 |

- **The penalty removes the high-redshift tail, and it does so on sky it was not trained on.**
  With λ = 3 the kernel above z = 0.65 is consistent with zero per bin on the training area
  (fraction above 0.7: 0.011 ± 0.017), and on validation it is close to the kernel of the target
  itself. The fraction inside the window goes from 75% to 87%.
- **The tail above z = 0.7 goes with any weight; the shoulder at 0.6 to 0.7 needs λ ≈ 3.** Already
  λ = 0.3 brings the fraction above 0.7 from 0.106 to 0.036. The leak into the z = 0.65 window
  falls steadily with λ up to 3 (0.112, 0.096, 0.058, 0.037) and then stops.
- **The cost at λ = 3 is 0.007 (seed 0) and 0.014 (seed 1) in the score**, 1 to 2%. The fiducial
  without penalty has a seed scatter of 0.0009. In seed 0 the loss is in the bands at ℓ = 130 to
  230 (0.010, 0.021) and above ℓ = 380 (0.007 to 0.012).
- **The cost is not monotonic in λ** (0.025, 0.010, 0.007, 0.024, 0.066 for λ = 0.3 to 30), so
  part of it is the training and not the exchange itself. With the penalty the first 90 steps
  have five to nine drops of more than 0.03 in the validation score, against one or two without;
  the λ = 0.3 run was set back near step 100 (0.59 there against 0.70 for the others) and had
  not caught up at step 300. Switching the penalty on after the first 50 to 100 steps may
  recover part of the cost; not tried.
- **More weight than 3 buys nothing.** λ = 10 and 30 give the same validation leak and kernel
  as λ = 3 within the errors. On the training area the leak keeps falling with λ (0.019, 0.013,
  0.007 at z = 0.65): the extra weight fits that area only.
- **The cleaning repeats with the seed**: the leak of the two λ = 3 runs agrees to 0.003 in every
  window (0.035, 0.016, 0.020, 0.017 for seed 1 at z = 0.65 to 0.80).
- **What is left on validation** (leak 0.02 to 0.04 into each window from 0.65 to 0.80, the same
  for both seeds and for every λ ≥ 3) is the level of the validation area's own sample variance
  for these windows or a small real remainder; this test cannot tell which.
- The kernel also moves down by 0.03 in mean redshift and gains at z = 0.43 to 0.47 (the low
  side has only one off window, at z = 0.3). With λ = 30 this goes further.

Limits of this test: one or two seeds per λ; the kernel is measured against LRG, the same
tracer the off windows are made of, so it shows that the map no longer follows LRG at z > 0.65,
not yet that it does not follow other matter tracers there (the lensing cross-spectrum or ELG
windows would show that).

Data: `data/pen/` (`penalty_summary.json` for seed 0, `penalty_summary_s1.json` for seed 1,
`kernel_fit_z0500.npz`, `bandeval_z0500_pen.json`); figure: `scripts/make_pen_plot.py`.

## Limits

- One window. The headline numbers are from seed 0, the best of three seeds on validation
  (scatter 0.013); the test scores of the other seeds were not looked at.
- The background subtraction (median over 13.7' cells) removes diffuse emission, so the
  network works on sources only.
- The bad patches are the surroundings of IRC+10216 and of Jupiter. A whole-sky list of such
  places exists (267 pixels, 0.54% of the sky) but is not applied in training or evaluation yet.
- Which kernel convention applies to the network (what fraction of its signal comes from
  the DESI galaxies themselves) is open; it sets the absolute lensing amplitude.
- The target includes the edges of the DR1 footprint, where the completeness is low.

## Next steps

1. Apply the list of anomalous patches (threshold 1.2: 41.9 deg² of the training set, from
   the SPHEREx data alone) in training, in evaluation and in the lensing cross-spectra, and
   train again. This should bring the test score to the validation level.
2. Mean network output at the positions of DESI objects against their redshift: the direct
   test that the network finds individual galaxies (the kernel above is done).
3. Redshift kernels, the whole-sky maps and the lensing cross-correlation for the chosen
   configuration and for the two new targets (the kernel of the z = 0.8 and z = 0.3 maps has
   not been measured).
4. Make wide + 3 x 3 without stellar density the default of `train.py`.
5. The OUTLIER bit is withdrawn as an input (section "Own flags from the cube"). Rebuild the
   cache with a background and noise that do not use the bit, then redo the kernel, the
   whole-sky maps and the lensing cross-correlation with the network without flags.
