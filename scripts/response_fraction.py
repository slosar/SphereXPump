"""Profile the Gaussian amplitudes with a bound on the matched-band response fraction."""
import numpy as np
from scipy.linalg import null_space

from shared_gaussian_z0500 import NOISE_UNIT, gaussians


class MatchedBand:
    def __init__(self, response, noise):
        # Both band powers are in units of NOISE_UNIT during optimization.
        self.response = response / NOISE_UNIT
        self.noise = noise

    def powers(self, z, pars):
        shapes = gaussians(z, pars[:, 0], pars[:, 1])
        return (NOISE_UNIT * ((self.response @ shapes) @ pars[:, 2]),
                (self.noise @ shapes) @ pars[:, 3])

    def profile(self, z, operators, data, centres, widths, has_response=None):
        hr, hn = operators
        shapes = gaussians(z, centres, widths)
        # Components with has_response False carry white cross-power only: their response columns are left out.
        cols = np.r_[np.ones(len(centres), bool) if has_response is None else np.asarray(has_response, bool),
                     np.ones(len(centres), bool)]
        design = np.column_stack((hr @ shapes, hn @ shapes))[:, cols]
        amps = np.linalg.lstsq(design, data, rcond=1e-12)[0]
        r, n = self.response @ shapes, self.noise @ shapes
        # For a positive total cross-spectrum the prior is R - N >= 0.
        # R + N >= 0 selects that physical branch and permits signed noise.
        bounds = np.stack((np.r_[r, -n], np.r_[r, n]))[:, cols]
        scale = np.max(np.abs(bounds))
        if scale:
            bounds /= scale
        multipliers = np.zeros(2)
        if np.any(bounds @ amps < 0):
            candidates = []
            # A convex least-squares optimum outside the interior must be
            # on either face or their intersection. Solve each face exactly.
            for active in ([0], [1], [0, 1]):
                basis = null_space(bounds[active], rcond=1e-13)
                candidate = basis @ np.linalg.lstsq(design @ basis, data, rcond=1e-12)[0]
                inactive = [i for i in range(2) if i not in active]
                if np.any(bounds[inactive] @ candidate < 0):
                    continue
                residual = design @ candidate - data
                candidates.append((residual @ residual, active, candidate))
            _, active, amps = min(candidates, key=lambda x: x[0])
            force = 2 * design.T @ (design @ amps - data)
            multipliers[active] = np.linalg.lstsq(bounds[active].T, force, rcond=1e-13)[0]
        residual = design @ amps - data
        amps, reduced = np.zeros(len(cols)), amps
        amps[cols] = reduced
        a, b = np.split(amps, 2)
        # Envelope derivative, including the motion of the active faces.
        delta = z[:, None] - centres
        dc = shapes * delta / widths**2
        dw = dc * delta / widths
        grad = 2 * ((residual @ hr)[:, None] * a + (residual @ hn)[:, None] * b)
        def derivative(dg):
            total = (grad * dg).sum(0)
            if np.any(multipliers):
                dr = ((self.response @ dg) / scale) * a
                dn = ((self.noise @ dg) / scale) * b
                total -= multipliers.sum() * dr + (multipliers[1] - multipliers[0]) * dn
            return total
        return residual @ residual, amps, derivative(dc), derivative(dw)
