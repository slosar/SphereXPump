"""Shared pieces of the tests. Everything here runs on a CPU, without almond, MPI or SPHEREx data."""
import healpy as hp
import numpy as np
import pytest
import torch

from spherexpump.nn.sht import SHT


class HealpySHT(SHT):
    """The transform of spherexpump.nn.sht with healpy in place of almond: Y^T (map -> a_lm, no pixel
    weights) and Y (a_lm -> map), float64 on the CPU."""

    def __init__(self, nside, lmax):
        self._index(nside, lmax, "cpu")

    def _adj(self, m):
        a = hp.map2alm(m.detach().numpy(), lmax=self.lmax, iter=0, pol=False, use_pixel_weights=False) / hp.nside2pixarea(self.nside)
        return torch.from_numpy(a)

    def _syn(self, b):
        return torch.from_numpy(hp.alm2map(np.ascontiguousarray(b.detach().numpy()), self.nside, lmax=self.lmax, pol=False))


@pytest.fixture
def sht():
    return HealpySHT(16, 40)


@pytest.fixture
def rng():
    return np.random.default_rng(1)
