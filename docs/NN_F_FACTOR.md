# The factor f and the second normalisation: the argument, parked on 2026-12-03

Status: **open, to come back to.** The user does not see an "f problem" and had the second normalisation removed
from the paper (2026-12-03). f itself stays in the paper for now, as part of the kernel fit that was run. This note
records the argument of the agent so that it can be weighed later. Numbers are for the penalised maps
(`lam3ft_s0`) unless said otherwise; sources are given with each.

## 1. What f is

The redshift kernel of a map is measured from its cross-spectra with narrow DESI slices (paper, section 3.3):

    d_j = b_j C^{mj} / C^{jj} x int p_j^2 dz   ~   R averaged over slice j

The map contains the light of the DESI galaxies themselves. C^{mj} therefore holds, next to clustering, the shot
noise of the sources that map and slice share, and d_j overestimates the kernel on that slice. f <= 1 is the
factor put on the BGS and LRG slices to take this out: central value 0.85, range 0.7 to 1.0, drawn uniformly in
the kernel realisations (`spherexpump/nn/response.py`, `sigma8.py`).

Evidence that the shared term is there (`reports/nn_sigma8/report.md`, "Shared shot noise measured band by band",
2026-12-01): fitting each cross-spectrum as clustering plus the shot noise of the slice gives a shared part of 10
to 20% of the cross-spectrum at k < 0.15 h/Mpc for LRG slices (response 0.8 to 0.94 of the uncorrected one), 0 to
8% for BGS, 3 to 17% for quasars. The factors drift with k_max and are good to about 0.05.

Independent sign of the same thing (fifth pass on the paper, same report): the cross-spectrum of a map with its
own wide target has a white level of 0.22 to 0.71 of the geometric mean of the white levels of the two
auto-spectra, and it is 9 to 26% of the cross-spectrum in the last linear band for z0 >= 0.3.

## 2. Where f enters the paper as it now stands

Only the shape r(z) of the kernel is used (int r dz = 1); the bias of a map comes from its auto-spectrum together
with its lensing cross-spectrum. f changes r(z) only through the weight of the BGS and LRG slices against the ELG
and quasar slices, and its range is part of the kernel error of sigma_8 (0.03 to 0.05 per window in total; the
share of f alone has not been separated). So for the results in the paper f is a minor ingredient.

## 3. What the second normalisation was

It took the amplitude of the kernel from the DESI slices and used the lensing cross-spectrum alone:
sigma_8 from C^{kappa m} / (R measured against DESI).

Objection of the user: "Unless you bring in weak lensing you cannot possibly measure sigma8 and the only way to
measure bias is WL + auto. This transfer from DESI makes no sense since DESI bias is conditioned on s8
assumption."

The agent's reading of the algebra, in linear theory with A = sigma_8(true) / sigma_8(fiducial):

- The DESI bias is fitted to the auto-spectrum of the slice in the fiducial cosmology: b_j(measured) = A b_j(true).
- C^{mj} / C^{jj} = b_m / b_j(true), with no dependence on sigma_8. Hence d_j = A b_m: the measured kernel is the
  true one times A. This is the conditioning the user points to, and it is real.
- C^{kappa m} = A^2 b_m T(fiducial). Dividing by the measured kernel leaves A, to the first power.

So the estimator is not circular. It is

    sigma_8  ~  C^{kappa m} x sqrt(C^{jj}) / C^{mj}

that is: lensing does enter (C^{kappa m}), the bias that enters is that of the DESI slice, taken from the DESI
auto-spectrum (data, not an assumption), and the map only carries the lensing signal over to the slice through
the ratio C^{kappa m} / C^{mj}, in which its own bias cancels. It is the usual kappa x g / sqrt(gg) with g = DESI,
routed through the map. The paper applied the corresponding correction (kernel times
[w_fid / w]^{1/2} in another cosmology).

What makes it weaker than the route kept in the paper, and a fair reason to drop it:

- C^{mj} is exactly where the shared shot noise sits, so the result scales as 1 / f and f is known to 15% at best.
- It rests on the DESI bias model slice by slice and on the magnification correction of the quasar slices.
- Its errors are 0.06 to 0.15 per window against 0.03 to 0.06 for the kept route.

## 4. The numbers that made the agent call it a problem

`reports/nn_sigma8/data/sigma8_sky.json`, `s8om/s8om_sky.json`, whole sky, ACT + Planck outside ACT:

| z0 | sigma_8, auto + lensing (paper) | sigma_8, kernel amplitude from DESI, f = 0.85 | the same scaled to f = 1 (x 0.85) |
|---|---|---|---|
| 0.3 | 0.666 | 0.785 +- 0.117 | 0.667 |
| 0.4 | 0.676 | 0.736 +- 0.090 | 0.626 |
| 0.5 | 0.773 | 0.901 +- 0.114 | 0.766 |
| 0.6 | 0.833 | 0.972 +- 0.148 | 0.826 |
| 0.7 | 0.856 | 0.997 +- 0.152 | 0.847 |
| 0.8 | 0.841 | 0.980 +- 0.122 | 0.833 |
| 0.9 | 0.815 | 0.946 +- 0.083 | 0.804 |
| 1.0 | 0.749 | 0.903 +- 0.058 | 0.768 |

(The last column is the second column times 0.85, on the statement that this route scales as 1 / f; it is not a
refit.) Joint fit of the eight windows: 0.781 (0.752 to 0.819) against 0.841 (0.791 to 0.892); with the
measurement covariance alone 0.762 against 0.899.

Put the other way: the clustering part of the auto-spectrum is 1.2 to 1.45 times the square of the response
measured against DESI at f = 0.85, and 0.86 to 1.04 times at f = 1.

So the two routes agree if f = 1 and differ by a common 15% if f = 0.85. The agent saw a conflict between

- (a) f close to 1: the routes agree, sigma_8 = 0.78 +- 0.04, but then the 10 to 20% shared shot noise measured
  band by band in the LRG cross-spectra (section 1) is not there, or is absorbed by something else; and
- (b) f close to 0.85: the direct measurement of the shared term holds, and then the auto-spectra carry 20 to 45%
  more clustering-like power than the response explains, and sigma_8 of the kept route would be low by 10 to 20%.

These data did not separate (a) from (b). The agent leaned to (b) because of the band-by-band fits and because the
auto-spectra of the DESI targets themselves came out 1.0 to 1.35 times the unit-bias prediction (same report,
second pass). The user's objection to the latter stands: the white part of the target auto-spectrum is not known
(Poisson is 0.70 to 0.96 of the high-l level), and with the largest possible white part the excess is within
that uncertainty for z0 >= 0.8, and 11 to 23% for z0 <= 0.7.

## 5. What speaks for the user's view

- With a white part removed from each of the three spectra, the cross-spectrum of a map with its target equals
  the geometric mean of the auto-spectra to 2% on linear scales (0.98 to 1.01, z0 = 0.2 to 1.0). The map and the
  galaxies are the same field there, up to a constant. Nothing is missing or in excess in the map relative to the
  galaxies once the white parts are handled per spectrum.
- sigma_8 of the kept route is 0.775 +- 0.032 per-window mean and 0.78 (+0.04, -0.03) jointly, 1 sigma from the
  fiducial 0.814.
- The agreement of the two routes at f = 1 can be read as the data saying that the kernel amplitudes were right
  without the correction, that is, that the band-by-band white fits overestimate the shared term (white and
  non-linear clustering are hard to separate in a few bands; the factors drift with k_max).
- A single factor f on all BGS and LRG slices is a crude description in any case.

## 6. Ways to settle it, none done

1. Refit the kernels and sigma_8 with f fixed to 1 and see how much r(z) and sigma_8 of the kept route move. If
   little, f can leave the paper with one sentence. Local, `response.py` then `sigma8.py` and `s8om.py`.
2. Replace f by the treatment that worked for the map against its target: take the white level out of every
   C^{mj} (its own level at high l, or a fit over the bands; the band-resolved sums are in the
   `xkernel_<ztag>.npz` files on scratch) before forming d_j. Then no f is needed, and the kernel amplitude from
   DESI becomes a meaningful cross-check again.
3. If 2 is done: compare the routes once more. Agreement would close the question; a remaining common factor
   would be the thing to explain.
4. Leave as is: f stays as a shape nuisance with a wide range, and the paper says nothing more about it.
