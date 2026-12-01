# Plan: sigma_8 from the maps, CMB lensing and the redshift response

Written 2026-11-30 from the discussion with the user. State of the runs: `NN_TODO.md` ("In flight"); maps:
`reports/nn_prod/report.md`.

**2026-12-01: sections 1, 4 and 5 are implemented for the ten narrow windows below z = 1** on the training and
validation areas (`spherexpump/nn/spectra.py`, `spherexpump/nn/sigma8.py`; results `reports/nn_sigma8/report.md`).
Where this plan left a choice open the code has a switch and the report says what was used: N bounded by the
high-l plateau (`--nprior`), far tail free or cut (`--cut`), scale of the LRG and BGS windows 0.7 to 1.0. The broad
component of section 4 is a set of fixed Gaussians of width 0.25 with free amplitudes. The second route of section 6
is computed as a check. Not done: whole-sky maps, the wide windows, covariance between slices.

## 1. The measurement

For every redshift slice (one map per window) two spectra are measured:

- the cross-spectrum of the map with the CMB lensing convergence, C^{kappa m}, with Planck PR4 and with ACT DR6;
- the auto-spectrum of the map, C^{mm}.

With m = int dz R(z) delta(z) + noise and R(z) = b r(z), r the shape of the redshift response, in the Limber
approximation (w_l(z) = P(k = (l + 1/2) / chi, z) H / (c chi^2), W_cmb the lensing kernel per unit z):

    C^{kappa m}_l = b   sigma_8^2  int dz r(z) W_cmb(z) w_l(z)
    C^{mm}_l      = b^2 sigma_8^2  int dz r(z)^2 w_l(z)  +  N

Per slice the fit has the parameters b ("bias": the amplitude of the response of the map), sigma_8 and N. The
shape r(z) is an input with an uncertainty.

Decisions of the user:

- sigma_8 per slice from the combination of the two spectra (2026-11-30).
- White noise N is a free parameter of the auto-spectrum; it can be quoted as an effective number density. Only
  b^2 n_eff is defined, so quote that or n_eff at a stated b (2026-11-30).
- Scales: the user cares about linear scales; the loss of the networks goes to k = 0.4 h/Mpc, the response is
  measured at k < 0.15 h/Mpc.
- The test area (19% of the DESI footprint) has not been looked at and is kept for the final maps (2026-11-30).

Only the shape of r(z) matters: sigma_8 depends on it through

    F = int r W_cmb w / sqrt(int r^2 w).

A factor on the whole response of a slice goes into b.

## 2. What exists

| piece | where |
|---|---|
| maps: ten narrow windows z0 = 0.1 to 1.0, sigma_z = 0.06 (1 + z0); four wide ones z0 = 1.2 to 1.8, sigma_z = 0.15 (1 + z0) (training queued on 2026-11-30); each without and with the off-window penalty | `$PSCRATCH/spherex_ls/nn/prodw/runs/` |
| lensing maps, masks, simulation pairs (ACT DR6, Planck PR4) and the transfer function per mask | `spherexpump/nn/kappa.py`, `docs/NN_STATE.md` section 3 |
| response on a redshift grid from DESI (windows of sigma 0.05, centres 0.1 apart) | `spherexpump/nn/xkernel.py` |
| quasar magnification taken out of the response | `spherexpump/nn/response.py` |

Not yet there: whole-sky maps of the chosen runs (`sky.py apply`; most of the ACT footprint is outside the DESI
area), and the choice between the map without and with penalty per window (the user's).

## 3. The redshift response: measurement

Decisions of the user (2026-11-30):

- BGS at z <= 0.4, LRG at 0.5 to 0.8, **quasars alone from z = 0.9**. ELGs are not used for the response (they
  stay in the targets of the training).
- The magnification of the quasars by the matter the map responds to is taken out with one coefficient
  alpha = 5s - 2 for all quasar redshifts, fitted on the penalised maps of z0 <= 0.9 with the response taken to be
  zero at least 1.0 above z0. Value in use: **alpha = -1.43 +- 0.36**. The error is inflated because the training
  area (-1.61 +- 0.14) and the validation area (-0.73 +- 0.28) differ by 2.8 sigma; the user accepts this error.
- "Good enough" is the standard for this correction.

Left in on purpose: the magnification of a map's own sources by matter in front of them. It is a response of the
map to that matter and enters C^{kappa m} and C^{mm} in the same way (my proposal; the user did not object).

Known limits of the measured response:

- LRG and BGS windows are upper limits: the maps contain these galaxies themselves, which adds shot noise to the
  cross-spectrum. At z = 0.9 and 1.0 the LRG points lie 6 to 47% above the quasar points. Below z = 0.9 the size
  of the excess is unknown.
- LRG and BGS windows are not corrected for their own magnification.
- The response is measured on the training area. The validation area alone is too noisy for quasars.
- The grid points are averages over windows of sigma = 0.05, not values of r(z).

## 4. The redshift response: smooth model (agreed with the user, 2026-11-30)

The user's argument: SPHEREx does not have much redshift selectivity, so the true response is smooth. Free values
at every grid point would treat the noise of the measurement as structure.

Model per slice:

    r(z) = Gaussian core (centre, width)  +  broad component

- The broad component may be another Gaussian, or two, or a spline with a few nodes (the user's options). It may
  be negative.
- What it has to describe, from the measurements: the response just above the window that the penalty removes,
  a negative lobe about 0.7 above z0 in the maps of z0 = 0.5 to 0.8 (-0.08 to -0.11 of the peak, about 0.3 wide),
  and the far tail.
- The model is fitted through the grid windows (the selection of every window is known), so the averaging over the
  windows is part of the fit and not a bias. The magnification term is linear in r and is part of the same fit.
- If a slice does not need the broad component, it drops out.

Why this is needed, numbers from the grid response of the penalised maps (training area, k < 0.15 h/Mpc), as
fractional changes of F and so of sigma_8:

| z0 | magnification left in | alpha +- 0.36 | noise of the grid points | alpha, r = 0 beyond z0 + 1 | noise, same cut | averaging over the grid windows |
|---|---|---|---|---|---|---|
| 0.3 | -24% | 6.1% | 5.2% | 1.9% | 4.2% | 8% |
| 0.5 | -25% | 6.5% | 5.8% | 2.6% | 4.4% | 7% |
| 0.7 | -22% | 5.7% | 4.6% | 2.6% | 3.8% | 5% |
| 0.9 | -17% | 4.1% | 4.3% | 1.8% | 3.5% | 4% |
| 1.0 | -12% | 3.0% | 3.9% | 1.4% | 3.2% | 4% |

The last column is an estimate for a Gaussian of the width of the target. The far tail carries most of the
sensitivity to alpha.

## 5. Carrying the uncertainty of r(z) into sigma_8

Agreed principle: the fit of section 1 gives an error on sigma_8 for a fixed shape; the uncertainty of the shape
enlarges it,

    sigma_total^2 = sigma_fit^2 + sigma_nz^2,

sigma_nz being the spread of the fitted sigma_8 when the shape is varied within what is known about it.

Proposed way to get sigma_nz (mine, not yet discussed in detail):

1. Draw a few hundred joint realisations of the shapes of all slices:
   - the parameters of the smooth model from their fit, with the jackknife cells resampled so that the
     correlations between redshifts and between slices are kept;
   - one alpha per draw from -1.43 +- 0.36, the same for all slices;
   - one scale per draw for the LRG part and one for the BGS part of the response (the unknown self-term).
2. Run the fit of section 1 for every realisation. The fit is small, so this is cheap.
3. sigma_nz is the scatter of the best fits. Freezing one ingredient at a time gives the error budget.

To keep in mind:

- The part from alpha moves all slices the same way. It is a common term when slices are compared or combined,
  not an independent error per slice.
- The scale of the LRG or BGS part only matters for slices whose response crosses from one tracer to the next
  (z0 near 0.9, the wide windows); inside one tracer's range it goes into b.

Alternatives not chosen now: adding a covariance of the theory vector to the data covariance (linearised, hides
the budget); a few modes of the realisations sampled as nuisance parameters, as in DES Y6 (arXiv:2510.23565 and
its companion on modes), which is the thing to do if this becomes part of a larger cosmology chain.

## 6. Not covered by the above

- Transfer of the response from the training area to the rest of the sky. Tests: validation against training,
  split by SPHEREx depth.
- The response uses DESI biases fitted in a fiducial cosmology. Only its shape enters; one iteration should do.
- Whether the noise of the auto-spectrum is white at l <= 1350: the block network mixes neighbouring pixels and the
  depth varies over the sky. Check the residuals or allow a slope.
- Transfer function of the lensing maps per analysis mask (1.00 for ACT, 0.90 to 0.94 for Planck on the
  equatorial overlap with DESI): `kappa.transfer`.
- A second route as a cross-check: sigma_8 from C^{kappa m} alone with the absolute normalisation of the response
  from DESI. It needs no auto-spectrum and no N, but depends on the DESI biases and on the self-term.

## 7. Open questions for the user

1. Far tail: with the smooth model, is the broad component free at all redshifts, or is the response set to zero
   beyond some distance above the window (z0 + 1 for the narrow windows was my suggestion)?
2. Prior on the scale of the LRG and BGS parts: 0.7 to 1.0 from the LRG excess at z = 0.9 to 1.0 is my judgement.
   The alternative is to measure the self-term from its different dependence on l (a white part in the
   cross-spectrum of a map with the tracer).
3. Which map per window, without or with the penalty.
