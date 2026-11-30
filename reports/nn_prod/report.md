# Production maps: fifteen redshift windows, without and with the off-window penalty

2026-11-26. Method: `docs/NN.md`. Earlier tests (architecture, flags, penalty at one window):
`reports/nn_z0500/report.md`. State and jobs: `NN_TODO.md`, `docs/NN_STATE.md`.

Everything here is measured on the training and validation areas. The test area has not been looked at.
Every run has one seed.

## Summary

- For every window z0 = 0.1, 0.2, ..., 1.5 there are two maps: one trained without penalty (`<ztag>_lam0ft_s0`)
  and one with the off-window penalty at λ = 3 (`<ztag>_lam3ft_s0`).
- Without penalty the validation correlation with the DESI target falls from 0.95 at z0 = 0.2 to 0.76 at 0.8 and
  0.34 at 1.5.
- The penalty lowers the rms leak into the windows at least 0.2 away to 0.01 for z0 up to 0.8 and to 0.02 to 0.04
  above. Without it the rms leak is 0.04 to 0.05 at z0 = 0.5 to 0.8 and 0.07 to 0.09 from 0.9 upwards.
- The price is small at low redshift and large at high redshift: at most 0.2% of the score up to z0 = 0.4, 0.8 to
  2.1% from 0.5 to 0.8, 4% at 0.9, and 6 to 16% from 1.0 upwards.
- A penalised run from a random start does not converge in 300 steps at high redshift. The penalised maps are
  therefore continued from the unpenalised network. The unpenalised reference is continued in the same way.

## What was made

**Set.** `prod`: 13,838,086 blocks of NSIDE 2048 (11,342 deg², 4,314 SPHEREx tiles), the union of the footprints
of the four DESI DR1 tracers BGS Bright, LRG, ELG and QSO. The split by NSIDE-8 cells is 71.1% training, 9.5%
validation, 19.4% test; 299 cells keep the split of the earlier `lrg` set and 25 are new. The spectra cache was
made without any flag of the SPHEREx pipeline (flag mask 0). The list of anomalous patches removes 72,568 blocks
(0.52%).

**Cubes.** The SPHEREx cubes are read from
`/global/cfs/cdirs/cosmo/staging/spherex/dr1/hips5_cube/hips_20261026/Norder5`. The copy used before disappeared on
2026-11-25. Four tiles of the old cache were recomputed from the new files and agree bit by bit.

**Targets.** Gaussian windows in redshift with σ_z = 0.06 (1 + z0). In a window, a galaxy of tracer T at redshift
z has the weight W(z) b_T(z) / Σ_T b_T²(z) n̄_T(z), where the sum is over the tracers present at that position on
the sky. With this weight the response of the target to matter is W(z). A window uses only the sky where the
available tracers cover at least 0.9 of W. For z0 = 0.4 and 0.5 this leaves the 6,716 deg² with all four tracers;
the other windows have 8,900 to 9,150 deg².

**Network and loss.** The fiducial network (90,209 parameters), no flag inputs. The loss is the weighted band
correlation with the target from ℓ = 30 to ℓmax = 0.4 h/Mpc × χ(z0). The penalty adds λ times the squared
correlation of the map with every other window at least 0.2 away in redshift, after the part of that window's
target that is parallel to the own target has been removed. Below, "leak" is this correlation.

**Training.** Three stages per window, 32 GPUs, about 10 s per step:

1. `lam0_s0`: 300 steps from a random start, no penalty (about 50 min).
2. `lam0ft_s0`: 120 more steps at half the learning rate, no penalty (about 20 min).
3. `lam3ft_s0`: 120 more steps from the end of stage 1 at half the learning rate, with the penalty at λ = 3.

The kept step of a run is the one with the best validation value of score − λ × penalty.

## Results

![scores](figures/prod_01_scores.png)

Validation area. "rms leak" and "largest leak" are over the windows at least 0.2 away from z0.

| z0 | sigma_z | lmax | area, deg2 | score, no penalty | score, penalty λ = 3 | score, no penalty (300 steps) | change, % | rms leak, no penalty | rms leak, penalty λ = 3 | largest leak, no penalty | largest leak, penalty λ = 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.066 | 117 | 9152 | 0.9058 | 0.9054 | 0.8930 | -0.0 | 0.019 | 0.012 | 0.043 | 0.024 |
| 0.2 | 0.072 | 228 | 9152 | 0.9503 | 0.9493 | 0.9480 | -0.1 | 0.006 | 0.007 | 0.012 | 0.014 |
| 0.3 | 0.078 | 333 | 9153 | 0.9052 | 0.9050 | 0.9009 | -0.0 | 0.014 | 0.011 | 0.035 | 0.022 |
| 0.4 | 0.084 | 433 | 6716 | 0.8460 | 0.8444 | 0.8442 | -0.2 | 0.028 | 0.010 | 0.047 | 0.016 |
| 0.5 | 0.090 | 526 | 6716 | 0.8122 | 0.8055 | 0.8099 | -0.8 | 0.040 | 0.011 | 0.085 | 0.022 |
| 0.6 | 0.096 | 615 | 8897 | 0.7967 | 0.7859 | 0.7902 | -1.4 | 0.042 | 0.010 | 0.094 | 0.023 |
| 0.7 | 0.102 | 698 | 8897 | 0.7827 | 0.7716 | 0.7788 | -1.4 | 0.044 | 0.011 | 0.089 | 0.019 |
| 0.8 | 0.108 | 776 | 8897 | 0.7619 | 0.7460 | 0.7552 | -2.1 | 0.048 | 0.013 | 0.091 | 0.025 |
| 0.9 | 0.114 | 849 | 8897 | 0.6812 | 0.6542 | 0.6788 | -4.0 | 0.066 | 0.020 | 0.158 | 0.036 |
| 1.0 | 0.120 | 918 | 8946 | 0.5365 | 0.4873 | 0.5305 | -9.2 | 0.092 | 0.027 | 0.236 | 0.064 |
| 1.1 | 0.126 | 984 | 8946 | 0.4512 | 0.3961 | 0.4479 | -12.2 | 0.092 | 0.024 | 0.224 | 0.067 |
| 1.2 | 0.132 | 1046 | 8946 | 0.4184 | 0.3503 | 0.4128 | -16.3 | 0.082 | 0.031 | 0.162 | 0.081 |
| 1.3 | 0.138 | 1104 | 8946 | 0.4003 | 0.3761 | 0.3990 | -6.0 | 0.075 | 0.039 | 0.154 | 0.094 |
| 1.4 | 0.144 | 1159 | 8946 | 0.3808 | 0.3581 | 0.3773 | -6.0 | 0.078 | 0.027 | 0.158 | 0.052 |
| 1.5 | 0.150 | 1211 | 8915 | 0.3421 | 0.2938 | 0.3379 | -14.1 | 0.084 | 0.032 | 0.165 | 0.068 |

![leak](figures/prod_02_leak.png)

What the leak profiles show:

- **z0 up to 0.3.** Both maps leak little (rms at most 0.02). The penalty changes nothing that can be read with
  one seed.
- **z0 = 0.4 to 0.8.** Without penalty the map correlates at 0.05 to 0.09 with windows 0.2 to 0.4 away. The penalty
  brings this to 0.02 for 0.2 to 2.1% of the score.
- **z0 = 0.9 to 1.1.** Without penalty the map leaks strongly into the lower windows (0.19 to 0.26 into the
  window 0.1 below, 0.16 to 0.24 into the one 0.2 below) and has a negative leak into the window 0.1 above
  (−0.04 to −0.12). So the redshift response of these maps is shifted low compared to the target. The penalty
  roughly halves the leak into the window 0.1 below (to 0.08 to 0.12), although that window is not in the
  penalty, and reduces the leak into the window 0.2 below to 0.03 to 0.07.
- **z0 = 1.2 to 1.5.** Without penalty the leak into the windows 0.1 to 0.3 below is 0.09 to 0.17. With the
  penalty it is 0.03 to 0.08. At z0 = 1.3 the penalised map still correlates at 0.09 with the window at 1.5.

## Redshift kernels from fine DESI slices

Every map was regressed on Gaussian slices of three DESI tracers (σ = 0.01 in redshift, centres 0.02 apart):
BGS Bright below z = 0.5, LRG from 0.4 to 1.1, ELG from 0.8 to 1.6 (job 62073439, `scripts/nn_prod_kernel.sh`). The
figure shows the kernel times b(z) on the training area, where the errors are smallest. The validation area gives
the same picture with errors about three times larger (`figures/prod_03_kernels_val.png`).

![kernels](figures/prod_03_kernels_train.png)

How to read it:

- The kernel is the regression on the slice maps as observed, without subtracting their shot noise. The version
  with the subtraction, used in the earlier report, fails for the ELG slices, whose power at these multipoles is
  mostly shot noise: at z0 = 1.0 it returns a constant of −130 ± 280 in units where the present kernel peaks at 1.
- Without the subtraction a kernel is damped where the slices are noisy. The signal fraction of a slice is about
  0.3 to 0.5 for LRG and 0.1 to 0.2 for ELG, so features seen in the LRG slices are drawn two to three times too
  large compared to features seen in the ELG slices. The two maps of a window can be compared tracer by
  tracer; the heights of different tracers cannot.
- Each panel is scaled to its largest unpenalised value, and each kernel is per unit rms of its map.

What it shows:

- **z0 = 0.1 to 0.8.** The kernel follows the window of the target. Without penalty there is a shoulder on the
  high-redshift side from z0 = 0.4 upwards, which the penalty removes. Summed over the LRG slices outside 2 σ_z of
  the window, the kernel falls from 2.01 ± 0.09 to 0.81 ± 0.10 at z0 = 0.5 and from 1.27 ± 0.03 to 0.73 ± 0.03 at
  0.8; inside the window it changes from 9.6 to 9.2 and from 13.5 to 12.9.
- **z0 = 0.9 to 1.1.** In the LRG slices the unpenalised kernel peaks below z0 (near 0.86 for z0 = 0.9 and 0.92
  for 1.0) and has a tail down to z = 0.5. LRGs become sparse above z = 1, which also pulls the apparent peak down.
  The penalty removes the tail and narrows the kernel from the low side.
- **z0 = 1.2 to 1.5.** The unpenalised maps respond positively to BGS galaxies at z = 0.1 to 0.4 and negatively
  to LRGs at z = 0.6 to 0.95. The penalty removes most of the BGS response (sum over the BGS slices: 4.0 ± 0.2 to
  0.9 ± 0.2 at z0 = 1.2, 3.6 ± 0.3 to 0.1 ± 0.3 at 1.5). The negative response to LRGs remains. Summed over
  the LRG slices outside the window it goes from −9.2 ± 0.6 to −4.8 ± 0.5 at z0 = 1.5, but from −0.8 ± 0.3 to
  −3.6 ± 0.4 at 1.2 and from −1.9 ± 0.5 to −6.2 ± 0.4 at 1.3. Part of that change is the loss of the positive
  response at z = 0.4 to 0.5, which is in the same sum. In the ELG slices the kernel follows the window; the penalty lowers it outside 2 σ_z (3.5 to 1.7 at
  z0 = 1.2, 5.1 to 0.8 at 1.5) and also inside (15.6 to 12.2, 16.0 to 9.7).

The numbers are sums of the plotted kernel over the slices, from `data/kern/kernel_summary_train.json`. They agree
in sign with the leak values above: at z0 = 1.5 the unpenalised map has a positive leak into the windows at 0.1 to
0.3 and a negative leak into 0.6 to 0.9.

Not understood: why the maps for z0 ≥ 1.2 respond negatively to LRGs at z = 0.6 to 0.95, and why the penalty,
which includes these windows, does not remove this. The leak into a window is measured against the
combined target of that window, the kernel against one tracer, so the two need not vanish together.

## Second round (2026-11-30): response to matter from all four tracers

The user's comments on the figure above: the LRG and ELG parts of a kernel do not join (at z0 = 1.0 the ELG part
is a factor of a few low); quasars are needed above z = 1.5; ELG and quasar slices should be wider. Code:
`spherexpump/nn/xkernel.py`, `scripts/nn_xkernel.sh`, `scripts/make_xkernel_plot.py`.

**What was wrong with the figure above.** Three things, found on the stored sums and on new measurements:

1. The estimator without noise subtraction (K0) is damped by the signal fraction of the slices, 0.3 to 0.5 for
   LRGs and 0.1 to 0.2 for ELGs. That is most of the step.
2. The estimator with Poisson subtraction (K1) cannot be used for the ELGs: summed over the slices, the
   subtracted matrix has a negative eigenvalue along the uniform direction (z0 = 1.0, training area). The ELG
   counts summed over redshift scatter less than Poisson.
3. The ELG bias from the auto-spectra (`desi_bias.json`) is too high at z = 0.9 to 1.0 (next paragraph).

**The tracers against each other.** All four tracers were put on the same Gaussian redshift windows (σ = 0.05,
centres 0.1 apart: BGS 0.1 to 0.4, LRG 0.5 to 1.0, ELG 0.9 to 1.5, quasars 0.9 to 2.9). A cross-spectrum of two
different catalogues has no shot noise. The bias ratio from the cross-spectrum, with the noise-subtracted
auto-spectrum of the partner, against the ratio of the stored biases (training area, l ≤ 918):

| ratio | z | k < 0.15 h/Mpc | all bands (k < 0.4 h/Mpc at z0 = 1.0) | from the auto-spectra |
|---|---|---|---|---|
| ELG / LRG | 0.9 | 0.424 ± 0.011 | 0.324 ± 0.010 | 0.504 |
| ELG / LRG | 1.0 | 0.447 ± 0.012 | 0.373 ± 0.011 | 0.528 |
| ELG / quasars | 0.9 | 0.558 ± 0.051 | 0.495 ± 0.055 | 0.683 |
| ELG / quasars | 1.0 | 0.571 ± 0.045 | 0.614 ± 0.064 | 0.683 |
| ELG / quasars | 1.1 to 1.5 (mean) | 0.662 ± 0.018 | 0.656 ± 0.022 | 0.696 |
| quasars / LRG | 0.9 | 0.768 ± 0.025 | 0.771 ± 0.022 | 0.738 |
| quasars / LRG | 1.0 | 0.780 ± 0.028 | 0.779 ± 0.024 | 0.773 |

- LRGs and quasars agree with their stored biases.
- On linear scales the ELG bias at z = 0.9 and 1.0 is 15 to 18% below the stored value, against both partners.
  From 1.1 to 1.5 it is 5 ± 3% below. A possible cause is excess power from imaging systematics in the ELG
  auto-spectrum at 0.8 < z < 1.1, which would raise a bias fitted to it (DESI left this bin out of its
  full-shape fits for that reason, as far as I remember; not looked up).
- Up to k = 0.4 h/Mpc the ELG × LRG cross-spectrum is a further 20% lower: ELGs and LRGs do not follow the
  same field on those scales.
- For the targets this matters little. The weight of a galaxy is W b / Σ b² n̄; with the ELG bias 16% lower the
  response of the z0 = 1.0 target to matter changes by 4% where LRGs and ELGs overlap, and nowhere in shape
  where only ELGs and quasars are left. The targets were not rebuilt.

![tracers](figures/prod_05_tracers.png)

**Response of the maps.** For a map m and window j of tracer T, in the Limber approximation, the response to
matter per unit redshift averaged over the selection of the window is b_T <m t> I / S (S: noise-subtracted
auto-spectrum of the window, I: integral of the squared selection), or, through a partner tracer T' on the same
window, b_T' <m t> I' / <t t'> with no shot noise anywhere. Used here: BGS, LRG and quasars with their own
auto-spectrum; ELGs through the quasars, which needs neither the ELG noise nor the ELG bias. Bands: for every
grid window those with l ≤ 0.15 h/Mpc × χ(z). Each map is divided by one number, its rms over all bands of the
loss. A panel is scaled so that the Gaussian fitted to the unpenalised map has height 1. (A first version of this
figure divided by the rms over the bands of each grid window, which changes with redshift and made the points far
above a low-redshift window too small by up to a third; corrected on 2026-11-30.)

![response](figures/prod_04_response_train.png)

Training area. Validation: `figures/prod_04_response_val.png`. All bands of the loss:
`figures/prod_04_response_train_all.png`. Numbers: `data/xkern/xkernel_summary_<split>.json`.

- **The parts join.** ELGs through the quasars and the quasars themselves agree in all windows (z0 = 1.0 map at
  z = 0.9, 1.0, 1.1: 0.71, 0.73, 0.61 against 0.72, 0.75, 0.64, errors 0.04 to 0.06).
- **The LRG points are upper limits.** At z = 0.9 and 1.0 they lie above the quasar points: 0.76 and 0.94 against
  0.72 and 0.75 for the z0 = 1.0 map, 0.89 and 0.75 against 0.74 and 0.51 for the z0 = 0.9 map (LRG errors 0.02).
  The excess grows with the shot noise of the LRG window (noise over signal 0.40 at z = 0.9, 0.74 at 1.0). The
  reading: the maps are partly made of the LRGs themselves, and that part adds the shot noise of the catalogue to
  the cross-spectrum. ELGs and quasars are not seen individually. Below z = 0.9 there is no second tracer, so the
  size of the excess there is not known.
- With all bands the ELG points fall below the quasar points near the window (z0 = 1.0 at z = 1.0: 0.61 ± 0.03
  against 0.89 ± 0.08), in line with the lower ELG × LRG cross-spectrum on those scales.
- **A negative floor against the quasars.** In the quasar windows far above the window the maps of z0 = 0.4 to
  0.8 show −0.07 to −0.09 of the peak (training area; before any correction), out to z = 2.9. For the two maps
  looked at band by band (z0 = 0.5 and 0.7) the correlation with the quasars above z = 2 is negative in every
  band. The DES Y6 clustering-redshift paper (arXiv:2510.23565, appendix on DESI) reports the same kind of signal
  for DESI ELGs above z = 1.

### Final response: quasars above z = 0.9, magnification taken out

Decisions of the user (2026-11-30): ELGs are not used for the redshift response (they stay in the targets of the
training); above z = 0.9 the response comes from the quasars alone; the magnification of the quasars is taken
out with one fitted coefficient. Code: `spherexpump/nn/response.py`, `scripts/make_response_plot.py`.

**Model.** As in DES Y6 (arXiv:2510.23565): the counts of the quasars in window j change by α κ, α = 5s − 2,
κ the convergence of the matter in front of them, so the measured response is d_j = R_j + α Σ_k B_jk R_k. The
matrix B (Limber, non-linear matter power, the selections of the windows, the quasar bias) is lower triangular
up to the overlap of neighbouring windows. Only this term is removed. The magnification of the sources of a map
by matter in front of them is left in: it is a response of the map to that matter and enters C^{κm} and C^{mm}
in the same way.

**The coefficient.** α is fitted on the penalised maps of z0 ≤ 0.9, whose response is taken to be zero in the
quasar windows at least 1.0 above z0.

| | training area | validation area |
|---|---|---|
| α, k < 0.15 h/Mpc | −1.61 ± 0.14 | −0.73 ± 0.28 |
| α, all bands | −1.41 ± 0.11 | −0.71 ± 0.22 |
| quasar windows 1.8 ≤ z < 2.4 (k < 0.15) | −1.70 ± 0.20 | −0.59 ± 0.53 |
| quasar windows 2.4 ≤ z < 3.0 (k < 0.15) | −1.72 ± 0.24 | −1.61 ± 0.81 |

- Used: **α = −1.43 ± 0.36** (k < 0.15 h/Mpc, the two areas combined, error scaled by the square root of χ² = 7.8
  because they differ by 2.8σ). This is a count slope s = 0.11 ± 0.07; the limit of pure dilution is α = −2.
- The difference between the two areas is not understood. The test area, twice the size of the validation area,
  could decide it; it has not been used.
- On the training area the two ranges of quasar redshift agree, as the lensing kernel predicts.
- Maps whose window lies in the BGS range (z0 ≤ 0.3) give smaller values, −0.9 to −1.3, against −1.6 to −1.9
  for z0 = 0.4 to 0.9. A response overestimated by a self-term (the maps contain the BGS galaxies) would do that.
- The anchor is at 1.0 and not 0.5 above z0 because the maps of z0 = 0.5 to 0.8 have a **negative lobe about
  0.7 above z0**: about −0.08 ± 0.03 at z = 1.2 for z0 = 0.5, −0.09 at 1.3 for 0.6, −0.11 ± 0.02 at 1.4 for 0.7,
  −0.09 at 1.4 for 0.8 (penalised maps, after the correction). It moves with z0, so it belongs to the maps and
  not to the quasar catalogue. The penalty does not remove it.
- The quasar bias above z = 2.04 was an extrapolation. It was measured to z = 3.1 (`desi_bias_qso_z35.json`,
  job 62292297) and agrees within the errors (2.96 ± 0.07 against 2.80 at z = 2.15; 4.23 ± 0.21 against 4.24 at
  z = 3.0), so nothing was changed.

![corrected](figures/prod_06_response_corrected_train.png)

Training area; validation: `figures/prod_06_response_corrected_val.png`. Numbers:
`data/xkern/response_summary_<split>.json`. The error bars hold the jackknife error and the effect of the error
of α. Sums over the grid windows in units of the peak, training area, without → with penalty:

| z0 | inside 2σ | outside, up to 0.5 away | mean beyond, before → after the correction (penalty) | height with penalty | mean z (penalty) |
|---|---|---|---|---|---|
| 0.4 | 2.13 → 2.08 | 0.56 → 0.40 | −0.090 → −0.029 | 0.99 | 0.426 |
| 0.5 | 2.60 → 2.42 | 0.19 → 0.04 | −0.086 → −0.030 | 0.97 | 0.508 |
| 0.6 | 2.76 → 2.58 | 0.19 → 0.04 | −0.077 → −0.022 | 0.98 | 0.592 |
| 0.7 | 2.94 → 2.72 | 0.26 → 0.06 | −0.077 → −0.023 | 0.98 | 0.676 |
| 0.8 | 2.89 → 2.68 | 0.41 → 0.17 | −0.079 → −0.028 | 0.97 | 0.792 |
| 0.9 | 2.65 → 2.37 | 0.51 → 0.19 | −0.058 → −0.017 | 0.86 | 0.923 |
| 1.0 | 2.71 → 2.29 | 0.79 → 0.21 | −0.027 → +0.009 | 0.71 | 1.066 |

- Errors: 0.04 to 0.10 on the sums, 0.01 on the mean beyond (plus 0.01 to 0.02 from α), 0.007 to 0.010 on the mean
  redshift (α moves it by 0.002).
- The penalty removes most of the response just outside the window at a cost of 2 to 16% of the response inside.
- The mean beyond the window that is left after the correction on the training area, −0.02 to −0.03, is what
  the difference between α of this area (−1.61) and the value used (−1.43) leaves, together with the negative
  lobe.
- For z0 = 0.9 and 1.0 the quasar points at the peak lie about 25 to 30% below the Gaussian set by the LRG points
  on the low side (read off the figure): the same LRG excess as above.

**Limits of this response.** Below z = 0.9 it rests on LRG and BGS windows, which are upper limits by an unknown
amount and are not corrected for their own magnification. The validation area alone is too noisy for quasars
(0.04 to 0.16 of the peak per window inside the window), so the response is from the training area. One
coefficient is used for all quasar redshifts.

## Checks

**Penalised run from a random start.** First form of the production runs, windows 0.5, 1.1 and 1.5 (runs
`lam3_s0`). Validation score and penalty: 0.8039 and 0.0062, 0.2836 and 0.0225, 0.2075 and 0.0363. The runs at 1.1
and 1.5 were still rising by 0.02 to 0.04 per 50 steps at the end. The continued runs reach 0.8055 and 0.0058,
0.3961 and 0.0186, 0.2938 and 0.0335: a higher score and a lower penalty at all three windows.

**Extra steps without penalty.** The unpenalised run gains from the 120 further steps: +0.013 at z0 = 0.1, +0.004
at 0.3, +0.007 at 0.8, +0.003 at 1.1. Its leak values do not change (at z0 = 1.1 the validation penalty over all
windows is 0.163 before and 0.159 after). The comparison above is therefore between two runs of equal length.

**Training against validation.** The training score is higher than the validation score by at most 0.02 for the
unpenalised maps and at most 0.03 for the penalised ones. The rms leak of the penalised maps on the training area
is 0.002 to 0.012 up to z0 = 0.8 and 0.016 to 0.034 above, so the leak that remains at high redshift is not only a
difference between the two areas.

## Limits

- One seed per run. In the earlier tests two seeds of a penalised run differed by 0.006 in validation score, so
  differences of this size between the two maps of a window are not established. The change at z0 = 1.3 and 1.4
  (−6%) against 1.2 (−16%) is of this kind: at 1.3 the kept step is step 62 of 120.
- The maps for z0 ≥ 1.2 have a negative response to LRGs at z = 0.6 to 0.95 with either training (kernel section).
  This is not understood.
- The leak is measured against the same DESI tracers that define the targets. A response to matter at a redshift
  where DESI has few galaxies is not seen by it.
- The windows are wide (σ_z = 0.09 at z0 = 0.5, 0.15 at 1.5), so neighbouring targets overlap strongly. The leak
  into a window 0.1 away is the correlation with a small orthogonal part of that target and is noisy.
- The correlation is with the DESI galaxy target, shot noise included. The network sees some of the same galaxies,
  so the score is not bounded by the signal fraction of the target and cannot be converted into a correlation with
  matter without a model.

## Where things are

| what | where |
|---|---|
| runs | `$PSCRATCH/spherex_ls/nn/prod/runs/<ztag>_<run>/` (`config.json`, `history.json`, `best_params.npy`, `map.npy`) |
| targets | `$PSCRATCH/spherex_ls/nn/prod/target_<ztag>.npz`, `target.json`, `target_kernels.npz` (copies of the two small files in `data/`) |
| evaluation | `data/bandeval/bandeval_<ztag>_prod.json`, `summary.json`, `summary.md`; controls `data/bandeval_<ztag>_ctl.json` |
| kernels | `$PSCRATCH/spherex_ls/nn/prod/runs/kern/kernel_<ztag>_<tracer>.npz`; `data/kern/kernel_fit_<ztag>.npz`, `kernel_summary_<split>.json` |
| scripts | `scripts/nn_targets.sh`, `nn_prep.sh`, `nn_prod.sh`, `nn_prod_eval.sh`, `nn_prod_kernel.sh`, `make_prod_plot.py`, `make_prod_kernel_plot.py` |
