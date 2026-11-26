"""almond spherical harmonic transform as a differentiable torch operation, and the band
correlation between two sets of a_lm.

almond gives the synthesis Y (a_lm -> map) and its exact transpose Y^T (map -> a_lm, no pixel
weights). For a real loss L and a = Y^T m, dL/dm = Y b with b_l0 = Re g_l0 and b_lm = g_lm / 2
(m > 0), where g = dL/dRe(a) + i dL/dIm(a) is what torch hands to backward(). The factor 1/2
is there because the synthesis counts the modes m > 0 twice."""
import numpy as np
import torch


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m, sht):
        ctx.sht = sht
        return sht._adj(m)

    @staticmethod
    def backward(ctx, g):
        sht = ctx.sht
        b = g * sht.half
        b = torch.where(sht.m0, b.real.to(b.dtype) * 2, b)
        return sht._syn(b), None


class SHT:
    """a_lm (healpy layout, complex128) of full-sky RING maps (float64) on one GPU."""

    def __init__(self, nside, lmax, device="cuda"):
        import almond
        import cupy as cp
        self.cp = cp
        self.plan = almond.SynthesisPlan(nside=nside, lmax=lmax)
        self._index(nside, lmax, device)

    def _index(self, nside, lmax, device):
        """Everything but the transform itself (a subclass with another transform calls only this)."""
        self.nside, self.lmax, self.device = nside, lmax, device
        self.npix = 12 * nside * nside
        mm = np.concatenate([np.full(lmax + 1 - m, m) for m in range(lmax + 1)])
        ll = np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)])
        self.ell = torch.as_tensor(ll, device=device)
        self.m0 = torch.as_tensor(mm == 0, device=device)
        self.mult = torch.as_tensor(np.where(mm == 0, 1.0, 2.0), device=device)   # modes +m and -m
        self.half = torch.tensor(0.5, dtype=torch.float64, device=device)

    def _adj(self, m):
        a = self.plan.adjoint_device(self.cp.from_dlpack(m.detach().contiguous()))
        return torch.from_dlpack(a).clone()

    def _syn(self, b):
        m = self.plan.synthesis_device(self.cp.from_dlpack(b.detach().contiguous()))
        return torch.from_dlpack(m).clone()

    def adjoint(self, m):
        return _Adjoint.apply(m, self)

    def bands(self, lmin, lmax, dl):
        """Band index of every a_lm (nb = outside), and the number of modes per band."""
        edges = np.arange(lmin, lmax + 1, dl)
        if edges[-1] < lmax + 1:
            if lmax + 1 - edges[-1] < dl // 2 and len(edges) > 1:
                edges[-1] = lmax + 1
            else:
                edges = np.append(edges, lmax + 1)
        nb = len(edges) - 1
        ell = self.ell.cpu().numpy()
        idx = np.searchsorted(edges, ell, side="right") - 1
        idx[(ell < edges[0]) | (ell >= edges[-1])] = nb
        l = np.arange(edges[0], edges[-1])
        nmodes = np.array([(2 * l[(l >= edges[i]) & (l < edges[i + 1])] + 1).sum() for i in range(nb)])
        return edges, torch.as_tensor(idx, device=self.device), nmodes

    def band_sums(self, a, t, idx, nb):
        """Sum over the modes of each band (both signs of m) of Re(a t*), |a|^2, |t|^2."""
        z = torch.zeros(nb + 1, dtype=torch.float64, device=a.device)
        x = z.index_add(0, idx, self.mult * (a.real * t.real + a.imag * t.imag))[:nb]
        aa = z.index_add(0, idx, self.mult * (a.real ** 2 + a.imag ** 2))[:nb]
        tt = z.index_add(0, idx, self.mult * (t.real ** 2 + t.imag ** 2))[:nb]
        return x, aa, tt


class Correlator:
    """Masked maps on the blocks of the training set -> a_lm -> correlation per band with a
    target. `ring` are the RING pixels of the blocks."""

    def __init__(self, sht, ring, lmin, lmax, dl):
        self.sht, self.ring = sht, torch.as_tensor(ring, device=sht.device)
        self.edges, self.idx, self.nmodes = sht.bands(lmin, lmax, dl)
        self.nb = len(self.nmodes)

    def alm(self, v, w, c=None):
        """a_lm of w * (v - mean c), the mean taken so that the masked map sums to zero.
        c = None: the field is a density contrast seen through w (network output);
        c given: v already contains the selection (target, v = (D - R) / Rbar, c = R / Rbar)."""
        if c is None:
            x = w * (v - (w * v).sum() / w.sum())
        else:
            x = w * (v - c * (w * v).sum() / (w * c).sum())
        full = torch.zeros(self.sht.npix, dtype=torch.float64, device=v.device)
        full = full.index_put((self.ring,), x)
        return self.sht.adjoint(full)

    def r_bands(self, a, t):
        x, aa, tt = self.sht.band_sums(a, t, self.idx, self.nb)
        return x / torch.sqrt(aa * tt + 1e-300), x, aa, tt

    def off_window(self, o, t):
        """An off-target window o (a_lm) against the target t: per band, o = beta t + rest. Returns o, beta
        and the band power of the rest."""
        _, x_ot, oo, tt = self.r_bands(o, t)
        beta = x_ot / tt
        return o, beta, torch.clamp(oo - beta * x_ot, min=1e-300)

    def leak(self, a, x, aa, offs):
        """Band correlation [windows, bands] of the map a with the part of every off-target window that is
        not along the target; zero for a map proportional to the target. x, aa: band sums of a with the
        target and with itself (r_bands); offs: list of off_window() results."""
        if not offs:
            return torch.zeros((0, self.nb), dtype=torch.float64, device=a.device)
        return torch.stack([(self.r_bands(a, o)[1] - beta * x) / torch.sqrt(aa * pw + 1e-300) for o, beta, pw in offs])

    def band_weights(self, t, noise_var_sum):
        """modes x S / (S + N) of the target per band; N = sum of the pixel noise variances
        / 4 pi per mode (white noise under Y^T)."""
        _, _, _, tt = self.r_bands(t, t)
        per_mode = tt.cpu().numpy() / self.nmodes
        snr = np.clip(1.0 - noise_var_sum / (4 * np.pi) / per_mode, 0.02, 1.0)
        return self.nmodes * snr, snr
