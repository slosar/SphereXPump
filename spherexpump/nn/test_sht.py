"""Gradient check of the almond wrapper and of the correlation loss:
python -m spherexpump.nn.test_sht  (needs a GPU)."""
import healpy as hp
import numpy as np
import torch

from .sht import SHT, Correlator


def main():
    torch.manual_seed(0)
    nside, lmax = 64, 100
    sht = SHT(nside, lmax)
    rng = np.random.default_rng(0)
    m = rng.standard_normal(12 * nside ** 2)
    a = sht.adjoint(torch.tensor(m, device="cuda")).cpu().numpy()
    ref = hp.map2alm(m, lmax=lmax, iter=0, pol=False, use_pixel_weights=False) / hp.nside2pixarea(nside)
    print("adjoint vs healpy map2alm (iter 0): max rel diff", np.abs(a - ref).max() / np.abs(ref).max())
    # masked band-correlation loss: autograd against finite differences
    ring = np.sort(rng.choice(12 * nside ** 2, 20000, replace=False))
    cor = Correlator(sht, ring, 10, lmax, 20)
    w = torch.tensor(rng.uniform(0.5, 1.0, len(ring)), device="cuda")
    tv = torch.tensor(rng.standard_normal(len(ring)), device="cuda")
    t = cor.alm(tv, w, c=torch.ones_like(w))
    wb = torch.tensor(cor.nmodes / cor.nmodes.sum(), device="cuda")

    def loss(v):
        return -(wb * cor.r_bands(cor.alm(v, w), t)[0]).sum()

    v = (0.3 * tv + torch.tensor(rng.standard_normal(len(ring)), device="cuda")).requires_grad_(True)
    L = loss(v)
    L.backward()
    g = v.grad.clone()
    worst = 0.0
    for k in range(5):
        d = torch.tensor(rng.standard_normal(len(ring)), device="cuda")
        eps = 1e-5
        fd = (loss(v.detach() + eps * d) - loss(v.detach() - eps * d)) / (2 * eps)
        an = (g * d).sum()
        worst = max(worst, abs(fd.item() - an.item()) / abs(an.item()))
        print(f"direction {k}: finite difference {fd.item():+.8e}  autograd {an.item():+.8e}")
    print("loss", L.item(), "worst relative difference", worst)
    assert worst < 1e-5
    print("OK")


if __name__ == "__main__":
    main()
