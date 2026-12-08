"""Redshift kernels from the Gaussian response fits (scripts/select_gaussian_response.py), with the interface
of sigma8.Response, so that sigma8.py, s8om.py and gaussian_sigma8.py can use them.

A kernel is the sum of the retained Gaussians with their response amplitudes, R(z) = sum_k a_k G_k(z), and
r(z) = R / int R dz. A realisation moves the parameters of all maps together along the delete-one jackknife
samples of the fit: p = p_full + sqrt((n - 1) / n) sum_c xi_c (p_c - mean_c p), xi unit normal. Maps fitted on
the same footprint share the regions, so one xi for all of them keeps the correlation between maps.
"""
import glob
import json
import os

import numpy as np


def curve(z, pars):
    pars = np.atleast_2d(pars)
    return np.exp(-0.5 * ((z[:, None] - pars[:, 0]) / pars[:, 1])**2) @ pars[:, 2]


class GaussianResponse:
    def __init__(self, directory, th, heldout=False):
        self.th, self.maps = th, {}
        self.alpha, self.alpha_err = float("nan"), float("nan")     # magnification is fixed from the literature
        for path in sorted(glob.glob(os.path.join(directory, "z*.json"))):
            fit = json.load(open(path))
            if bool(fit["heldout_sky"]) != heldout:
                continue
            trial = fit["trials"][fit["retained"] - 1]
            z0 = int(fit["map"][1:5]) / 1000
            run = fit["map"].split("_", 1)[1]
            self.maps[run, round(z0, 3)] = dict(z0=z0, full=np.array(trial["full"]), jk=np.array(trial["deletions"]),
                                                chi2=trial["chi2"], ndata=fit["bands"], zg=np.zeros(1))
        if not self.maps:
            raise SystemExit(f"no Gaussian response fits in {directory}")
        counts = {m["jk"].shape[0] for m in self.maps.values()}
        if len(counts) != 1:
            raise SystemExit("the fits have different numbers of jackknife regions")
        self.ncell = counts.pop()

    def pars(self, key, xi=None):
        m = self.maps[key]
        if xi is None:
            return m["full"]
        n = len(m["jk"])
        return m["full"] + np.sqrt((n - 1) / n) * np.tensordot(xi, m["jk"] - m["jk"].mean(0), axes=1)

    def shape(self, key, cut=None, alpha=None, f_lrg=None, f_bgs=None, xi=None, x0=None):
        """Normalised r(z); the other arguments of sigma8.Response.shape are accepted and ignored."""
        m, th = self.maps[key], self.th
        p = self.pars(key, xi)
        R = curve(th.z, p)
        norm = R.sum() * th.dz
        k = int(np.argmax(np.abs(p[:, 2])))
        zero = np.zeros(1)
        return dict(r=R / norm, chi2=m["chi2"], ndata=m["ndata"], npar=4 * len(p), par=p[k, :2], model=zero, d=zero,
                    e=zero, norm=norm, p2_desi=float(norm**2))
