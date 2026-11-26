"""The loss: bands, band correlation, off-window leak, and its gradient through the transform."""
import numpy as np
import torch

from spherexpump.nn.sht import Correlator


def random_alm(sht, rng):
    n = len(sht.ell)
    a = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    a[sht.m0.numpy()] = a[sht.m0.numpy()].real                       # m = 0 modes of a real map are real
    return torch.from_numpy(a)


def test_bands_cover_every_multipole_once(sht):
    edges, idx, nmodes = sht.bands(5, 40, 10)
    assert edges[0] == 5 and edges[-1] == 41 and (np.diff(edges) > 0).all()
    ell, idx = sht.ell.numpy(), idx.numpy()
    nb = len(nmodes)
    assert ((idx == nb) == (ell < 5)).all()                          # only l < lmin is outside
    assert ((edges[idx[idx < nb]] <= ell[idx < nb]) & (ell[idx < nb] < edges[idx[idx < nb] + 1])).all()
    mult = sht.mult.numpy()
    for b in range(nb):                                              # modes counted as 2l + 1 per multipole
        assert mult[idx == b].sum() == nmodes[b] == sum(2 * l + 1 for l in range(edges[b], edges[b + 1]))


def test_short_last_band_is_merged(sht):
    edges, _, _ = sht.bands(5, 37, 10)                                # 35..37 is shorter than half a band
    assert edges.tolist() == [5, 15, 25, 38]


def test_correlation_and_leak(sht, rng):
    cor = Correlator(sht, np.arange(sht.npix), 5, 40, 10)
    t, o = random_alm(sht, rng), random_alm(sht, rng)
    off = [cor.off_window(o, t)]
    _, beta, pw = off[0]
    one = torch.ones(cor.nb, dtype=torch.float64)

    r, x, aa, _ = cor.r_bands(3.0 * t, t)                             # a map proportional to the target
    assert torch.allclose(r, one)
    assert cor.leak(3.0 * t, x, aa, off).abs().max() < 1e-12

    b_lm = torch.cat([beta, torch.zeros(1, dtype=torch.float64)])[cor.idx]   # the part of the window not along the target
    perp = o - b_lm * t
    r, x, aa, _ = cor.r_bands(perp, t)
    assert r.abs().max() < 1e-12
    assert torch.allclose(cor.leak(perp, x, aa, off), one[None])
    assert torch.allclose(cor.r_bands(perp, perp)[1], pw)

    a = random_alm(sht, rng)                                          # scale of the map does not matter, sign does
    r, x, aa, _ = cor.r_bands(a, t)
    r2, x2, aa2, _ = cor.r_bands(-7.0 * a, t)
    assert torch.allclose(r2, -r)
    assert torch.allclose(cor.leak(-7.0 * a, x2, aa2, off), -cor.leak(a, x, aa, off))
    assert cor.leak(a, x, aa, []).shape == (0, cor.nb)


def test_adjoint_is_the_transpose_of_the_synthesis(sht, rng):
    m = torch.from_numpy(rng.standard_normal(sht.npix))
    b = random_alm(sht, rng)
    lhs = (sht.mult * (sht.adjoint(m).conj() * b).real).sum()          # <Y^T m, b> over both signs of m
    rhs = (m * sht._syn(b)).sum()
    assert abs(lhs - rhs) < 1e-9 * abs(rhs)


def test_gradient_of_loss_with_penalty(sht, rng):
    """Autograd through the transform against finite differences, masked maps, with an off window."""
    ring = np.sort(rng.choice(sht.npix, 2000, replace=False))
    cor = Correlator(sht, ring, 5, 40, 10)
    w = torch.from_numpy(rng.uniform(0.5, 1.0, len(ring)))
    tv, ov = torch.from_numpy(rng.standard_normal(len(ring))), torch.from_numpy(rng.standard_normal(len(ring)))
    t = cor.alm(tv, w, c=torch.ones_like(w))
    off = [cor.off_window(cor.alm(ov, w, c=torch.ones_like(w)), t)]
    wb = torch.from_numpy(cor.nmodes / cor.nmodes.sum())

    def loss(v):
        a = cor.alm(v, w)
        r, x, aa, _ = cor.r_bands(a, t)
        return 3.0 * (wb * cor.leak(a, x, aa, off) ** 2).sum() - (wb * r).sum()

    v = (0.3 * tv + 0.3 * ov + torch.from_numpy(rng.standard_normal(len(ring)))).requires_grad_(True)
    loss(v).backward()
    for _ in range(3):
        d = torch.from_numpy(rng.standard_normal(len(ring)))
        eps = 1e-5
        fd = (loss(v.detach() + eps * d) - loss(v.detach() - eps * d)) / (2 * eps)
        an = (v.grad * d).sum()
        assert abs(fd - an) < 1e-6 * abs(an)
