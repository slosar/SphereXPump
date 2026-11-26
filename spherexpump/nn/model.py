"""The local model: a 1-D CNN along wavelength for every full-resolution pixel, then a small
network on the 8 x 8 pixels of one NSIDE-2048 pixel together with block-level auxiliary values.
All weights are shared over the sky; nothing reaches across blocks."""
import numpy as np
import torch
import torch.nn as nn

from . import common as N

NAUX = 3   # block-level inputs: log stellar density, valid fraction, mean NHITS (+ outlier fraction if asked)
MIN_LOCAL = 4096   # valid pixels of a tile needed per channel for a local noise level


def local_sigma(spec, aux):
    """Noise level per channel of one tile, from the cube alone: 1.4826 x the median of |flux|
    over the valid pixels of the tile's blocks. spec [n, 8, 8, 102] is background-subtracted and
    in units of the all-sky channel noise, so the result is the ratio of the tile's noise to the
    all-sky one, [102] float32. Channels with fewer than MIN_LOCAL valid pixels get 1."""
    x = spec.reshape(-1, spec.shape[-1]).float().abs()
    v = (aux.reshape(-1, aux.shape[-1]) & 63) > 0
    n = v.sum(0)
    x = torch.where(v, x, torch.full_like(x, float("inf"))).sort(0).values
    s = 1.4826 * x.gather(0, (n // 2).clamp(max=len(x) - 1)[None])[0]
    s[(n < MIN_LOCAL) | ~torch.isfinite(s) | (s <= 0)] = 1.0
    return s


class SpecNet(nn.Module):
    """[n, 102] spectra (float16, background-subtracted, in units of the channel noise) and the
    packed NHITS / outlier byte -> [n, nfeat]."""

    def __init__(self, wave, width=(16, 32, 32, 32), nfeat=16, null=False, conv2d=False, outlier=False, fscale=3.0, own=(),
                 chi2=()):
        super().__init__()
        # outlier: also feed the OUTLIER / OVERFLOW flag bit of the SPHEREx pipeline. It is only computed
        #   where SOURCE (reference catalogue) is not set, so it carries the external catalogue.
        # own: thresholds k of flags made here from the cube: flux > k x the noise of the tile in that channel
        #   (local_sigma), one input per threshold.
        # chi2: one statistic per pixel over all its channels, z = (chi2 - N) / sqrt(2 N) with chi2 the sum of
        #   (flux / tile noise)^2 over the N valid channels. Inputs, the same value in every channel:
        #   asinh(z / 3) and one flag z > k per threshold k.
        # fscale: the flux enters as asinh(flux / fscale), flux in units of the channel noise.
        self.outlier = outlier
        self.own = tuple(float(k) for k in own)
        self.chi2 = tuple(float(k) for k in chi2)
        self.needs_sloc = bool(self.own or self.chi2)
        self.fscale = float(fscale)
        self.conv2d = conv2d      # same network as [n, c, 1, 102] channels-last 2-D convolutions (faster in cuDNN)
        ll = np.log(np.asarray(wave, np.float64))
        ok = np.ones(N.NCHAN, bool)
        ok[N.BAD_CHANNELS] = False
        self.register_buffer("loglam", torch.tensor(2 * (ll - ll.min()) / (ll.max() - ll.min()) - 1, dtype=torch.float32))
        self.register_buffer("chan_ok", torch.tensor(ok))
        self.null = null
        w = width
        if conv2d:
            def conv(i, o, k, s):
                return nn.Conv2d(i, o, (1, k), stride=(1, s), padding=(0, k // 2))
        else:
            def conv(i, o, k, s):
                return nn.Conv1d(i, o, k, stride=s, padding=k // 2)
        self.net = nn.Sequential(
            conv(4 + int(outlier) + len(self.own) + (1 + len(self.chi2) if self.chi2 else 0), w[0], 5, 1), nn.GELU(),
            conv(w[0], w[1], 5, 2), nn.GELU(),      # 102 -> 51
            conv(w[1], w[2], 5, 2), nn.GELU(),      # 51 -> 26
            conv(w[2], w[3], 3, 2), nn.GELU(),      # 26 -> 13
            nn.Flatten(), nn.Linear(13 * w[3], nfeat), nn.GELU())
        if conv2d:
            self.net = self.net.to(memory_format=torch.channels_last)

    def inputs(self, f, aux, dtype, sloc=None):
        nh = (aux & 63).to(dtype)
        valid = ((aux & 63) > 0) & self.chan_ok
        v = valid.to(dtype)
        x0 = torch.asinh(f.to(torch.float32) / self.fscale).to(dtype) * v
        if self.null:
            x0 = torch.zeros_like(x0)
        x = [x0, torch.sqrt(nh / 9.0) * v, v, self.loglam.to(dtype).expand_as(x0)]
        if self.outlier:
            x.insert(3, ((aux >> 6) & 1).to(dtype) * v)
        if self.needs_sloc:
            sg = f.to(torch.float32) / sloc.to(torch.float32)
        if self.own:
            x += [(sg > k).to(dtype) * v for k in self.own]
        if self.chi2:
            vf = valid.to(torch.float32)
            n = vf.sum(1, keepdim=True)
            z = (((sg * vf) ** 2).sum(1, keepdim=True) - n) / torch.sqrt(2 * n.clamp(min=1))
            x.append(torch.asinh(z / 3).to(dtype) * v)
            x += [(z > k).to(dtype) * v for k in self.chi2]
        return torch.stack(x, dim=1)

    def forward(self, f, aux, sloc=None):
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
        x = self.inputs(f, aux, dtype, sloc)
        if self.conv2d:
            x = x.unsqueeze(2).contiguous(memory_format=torch.channels_last)
        return self.net(x)


class BlockNet(nn.Module):
    def __init__(self, nfeat=16, width=32, naux=NAUX):
        super().__init__()
        self.naux = naux
        self.conv = nn.Sequential(
            nn.Conv2d(nfeat, width, 2, stride=2), nn.GELU(),      # 8 -> 4
            nn.Conv2d(width, width, 2, stride=2), nn.GELU(),      # 4 -> 2
            nn.Conv2d(width, width, 2, stride=2), nn.GELU())      # 2 -> 1
        self.head = nn.Sequential(nn.Linear(width + naux, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, feat, baux):
        nb = baux.shape[0]
        x = feat.view(nb, N.BLOCK, N.BLOCK, -1).permute(0, 3, 1, 2)
        x = self.conv(x).flatten(1)
        return self.head(torch.cat([x, baux[:, :self.naux].to(x.dtype)], 1)).squeeze(1)


class BlockNetConv(nn.Module):
    """Variant of BlockNet: two 3 x 3 convolutions on the per-pixel features (zero padding at
    the edge of the block), then the mean over the 64 pixels and the same head. Translation-
    equivariant inside the block; BlockNet's 2 x 2 tree treats a source on a 2 x 2 boundary
    differently from one inside a 2 x 2 cell."""

    def __init__(self, nfeat=16, width=32, naux=NAUX):
        super().__init__()
        self.naux = naux
        self.conv = nn.Sequential(nn.Conv2d(nfeat, width, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(width + naux, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, feat, baux):
        nb = baux.shape[0]
        x = feat.view(nb, N.BLOCK, N.BLOCK, -1).permute(0, 3, 1, 2)
        x = self.conv(x).mean((2, 3))
        return self.head(torch.cat([x, baux[:, :self.naux].to(x.dtype)], 1)).squeeze(1)


class LocalNet(nn.Module):
    """spec [nb, 8, 8, 102] float16, aux [nb, 8, 8, 102] uint8, baux [nb, NAUX] -> [nb].
    sloc [nb, 102]: noise of the block's tile relative to the all-sky noise (local_sigma), needed with own."""

    def __init__(self, wave, kind="cnn", width=(16, 32, 32, 32), nfeat=16, bwidth=32, conv2d=False, outlier=False,
                 block="tree", fscale=3.0, own=(), chi2=()):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            ok = np.ones(N.NCHAN, bool)
            ok[N.BAD_CHANNELS] = False
            self.register_buffer("chan_ok", torch.tensor(ok))
            self.lin = nn.Linear(N.NCHAN, 1)
            nn.init.normal_(self.lin.weight, std=0.01)
        else:
            self.spec = SpecNet(wave, width, nfeat, null=(kind == "null"), conv2d=conv2d, outlier=outlier, fscale=fscale, own=own,
                                chi2=chi2)
            self.block = {"tree": BlockNet, "conv3": BlockNetConv}[block](nfeat, bwidth, NAUX + int(outlier))

    def forward(self, spec, aux, baux, sloc=None):
        nb = spec.shape[0]
        f, a = spec.reshape(nb * 64, N.NCHAN), aux.reshape(nb * 64, N.NCHAN)
        if self.kind == "linear":
            v = (((a & 63) > 0) & self.chan_ok).float()
            x = torch.clamp(f.float(), -20, 20) * v
            return self.lin(x).view(nb, 64).mean(1).float()
        if sloc is not None:
            sloc = sloc[:, None, :].expand(nb, 64, N.NCHAN).reshape(nb * 64, N.NCHAN)
        return self.block(self.spec(f, a, sloc), baux).float()


def n_params(model):
    return sum(p.numel() for p in model.parameters())
