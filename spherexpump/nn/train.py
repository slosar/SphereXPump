"""Training of the local network against a DESI target map in harmonic space.

    srun -n <ranks> --gpus-per-task=1 python -m spherexpump.nn.train --name lrg --z0 0.5 --run cnn

Without further options this is the fiducial network of docs/NN.md (wide spectral CNN, 3 x 3 pixel
context, no flag inputs, no stellar density input, fp16); every run stores its options and the
commit of the code in config.json.

One MPI rank per GPU. Every rank keeps a contiguous share of the tiles in GPU memory (spectra
float16, NHITS / outlier byte uint8). The loss is global (correlation of the a_lm of the output
map with those of the target) but the map is linear in the block outputs, so the exact gradient
needs only one block chunk in memory at a time:

  pass 1  every rank: block outputs m without gradients; gathered on rank 0
  rank 0  masked map -> almond -> band correlations -> loss; g = dL/dm by backpropagation
          through the transform (one adjoint and one synthesis)
  pass 2  every rank: forward again chunk by chunk and backpropagate sum(g * m) (over all
          training blocks, or a random fraction --frac of them); the parameter gradients are
          summed over ranks; rank 0 takes the optimiser step and sends the
          parameters out.

Only the training blocks enter g. The validation score selects the parameters that are kept;
the test blocks are evaluated once, after training."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from mpi4py import MPI

from . import common as N
from .model import LocalNet, local_sigma, n_params

SPLITS = ["train", "val", "test"]


def say(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def partition(tile_nb, size):
    """Contiguous ranges of tiles with about equal numbers of blocks."""
    cum = np.cumsum(tile_nb)
    cut = [0]
    for r in range(1, size):
        cut.append(max(cut[-1], int(np.searchsorted(cum, cum[-1] * r / size)) + 1))
    cut.append(len(tile_nb))
    return [(min(cut[r], len(tile_nb)), min(cut[r + 1], len(tile_nb))) for r in range(size)]


class Root:
    """Rank 0: the spherical harmonic side."""

    def __init__(self, ring, split, comp, bvalid, t, nvar, info, device, off=(), lam=0.0):
        from .sht import SHT, Correlator
        self.dev = device
        self.sht = SHT(N.NSIDE_MAP, info["lmax"], device)
        self.cor = Correlator(self.sht, ring, info["lmin"], info["lmax"], N.DELTA_L)
        f8 = dict(dtype=torch.float64, device=device)
        comp_t, tt = torch.tensor(comp, **f8), torch.tensor(t, **f8)
        self.w, self.t, self.nmask = {}, {}, {}
        for i, s in enumerate(SPLITS):
            sel = torch.tensor(bvalid & (split == i), **f8)
            self.nmask[s] = int(sel.sum().item())
            self.w[s] = comp_t * sel
            self.t[s] = self.cor.alm(tt, sel, c=comp_t) if self.nmask[s] else None
        nsum = float((nvar * (bvalid & (split == 0))).sum())
        wb, self.snr = self.cor.band_weights(self.t["train"], nsum)
        self.wb = torch.tensor(wb / wb.sum(), **f8)
        self.gscale = None
        # off-target windows: per split and window, the a_lm of the window, its regression on the target per band
        # and the band power of what is left
        self.lam, self.off = lam, {s: [] for s in SPLITS[:2]}
        for t_o, c_o in off:
            to, co = torch.tensor(t_o, **f8), torch.tensor(c_o, **f8)
            for i, s in enumerate(SPLITS[:2]):
                if not self.nmask[s]:
                    continue
                self.off[s].append(self.cor.off_window(self.cor.alm(to, torch.tensor(bvalid & (split == i), **f8), c=co), self.t[s]))

    def metrics(self, m, s):
        """Band correlations with the target, their weighted mean, the correlation over all modes, and for
        every off-target window the band correlations of the map with the part of the window that is not
        along the target (leak, [windows, bands]; zero for a map proportional to the target)."""
        a = self.cor.alm(m, self.w[s])
        r, x, aa, tt = self.cor.r_bands(a, self.t[s])
        return r, (self.wb * r).sum(), x.sum() / torch.sqrt(aa.sum() * tt.sum() + 1e-300), self.cor.leak(a, x, aa, self.off.get(s, []))

    def penalty(self, leak):
        """Sum over the off-target windows of the weighted band mean of leak^2."""
        return (self.wb * leak ** 2).sum()

    def summary(self, r, score, rall, leak):
        pen = self.penalty(leak).item()
        return {"score": score.item(), "r_all": rall.item(), "r": r.detach().cpu().numpy().tolist(), "pen": pen,
                "obj": score.item() - self.lam * pen, "leak": (self.wb * leak).sum(-1).detach().cpu().numpy().tolist()}

    def step(self, m_np):
        m = torch.tensor(m_np, dtype=torch.float64, device=self.dev).requires_grad_(True)
        r, score, rall, leak = self.metrics(m, "train")
        (self.lam * self.penalty(leak) - score).backward()
        g = m.grad
        if self.gscale is None:                    # fixed: the loss is rescaled once, not per step
            self.gscale = float(torch.sqrt((g ** 2).sum() / max(self.nmask["train"], 1)).item()) or 1.0
        out = {"train": self.summary(r, score, rall, leak)}
        with torch.no_grad():
            out["val"] = self.evaluate(m.detach(), "val")
        return (g / self.gscale).to(torch.float32).cpu().numpy(), out

    def evaluate(self, m, s):
        if not self.nmask[s]:
            return {"score": float("nan"), "r_all": float("nan"), "r": [], "pen": 0.0, "obj": float("nan"), "leak": []}
        if not torch.is_tensor(m):
            m = torch.tensor(m, dtype=torch.float64, device=self.dev)
        with torch.no_grad():
            return self.summary(*self.metrics(m, s))


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lrg")
    ap.add_argument("--z0", type=float, default=0.5)
    ap.add_argument("--run", default="cnn")
    ap.add_argument("--kind", default="cnn", choices=["cnn", "linear", "null"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=4096, help="blocks per chunk in pass 2")
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of the training blocks used in pass 2 "
                    "(random per step; g is exact, the parameter gradient an unbiased estimate)")
    ap.add_argument("--amp", default="fp16", choices=["none", "fp16", "bf16"])
    ap.add_argument("--conv2d", type=int, default=1, help="1: spectral CNN as channels-last 2-D convolutions")
    ap.add_argument("--outlier", type=int, default=0, help="1: feed the OUTLIER / OVERFLOW flag bits (19, 1) of the SPHEREx "
                    "pipeline (computed only where SOURCE is not set, so they carry the reference catalogue); "
                    "0: spectra and NHITS only")
    ap.add_argument("--own", default="", help="thresholds, e.g. 2,3,5: feed flags made from the cube itself, flux > k x the "
                    "noise of the tile in that channel, one input per threshold")
    ap.add_argument("--block", default="conv3", choices=["tree", "conv3"], help="block network: 2 x 2 stride-2 tree, or "
                    "3 x 3 convolutions on the pixels followed by the mean over the block")
    ap.add_argument("--fscale", type=float, default=3.0, help="flux input is asinh(flux / fscale), flux in channel sigma")
    ap.add_argument("--stars", type=int, default=0, help="0: the stellar density input is set to zero")
    ap.add_argument("--width", default="32,64,64,64")
    ap.add_argument("--nfeat", type=int, default=32)
    ap.add_argument("--bwidth", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=1e9, help="stop training after this wall time")
    ap.add_argument("--tile-start", type=int, default=0)
    ap.add_argument("--max-tiles", type=int, default=0, help="pilot: only this many tiles")
    ap.add_argument("--shuffle", type=int, default=0, help="null test: seed > 0 gives every tile the SPHEREx data "
                    "(spectra, NHITS, flags, block-level values) of another tile; target and masks stay")
    ap.add_argument("--lmax", type=int, default=0, help="largest multipole of the loss and of the scores; 0: that of the "
                    "target file (KMAX x distance to z0)")
    ap.add_argument("--chi2", default="", help="thresholds, e.g. 3,10,30,100: feed a per-pixel statistic over all channels, "
                    "z = (chi2 - N) / sqrt(2N) with chi2 the sum of (flux / tile noise)^2, as asinh(z / 3) and one flag z > k "
                    "per threshold")
    ap.add_argument("--off", default="", help="off-target windows, e.g. z0650_w05,z0700_w05 (files target_<name>.npz of the set): the loss gets lam x the sum over these windows of the weighted band mean of the squared correlation of the map with the part of the window that is not along the target")
    ap.add_argument("--lam", type=float, default=0.0, help="weight of the off-target penalty; the kept step is the one with the best validation score - lam x penalty")
    ap.add_argument("--init", default="", help="start from the kept parameters (best_params.npy) of this run of the same set and window, e.g. the run without penalty before a run with it")
    ap.add_argument("--test", type=int, default=0, help="1: evaluate, print and store the test area at the end. Off by default: the test area is looked at once, for the model that is chosen")
    return ap


def main():
    a = parser().parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    t_start = time.time()
    ngpu = torch.cuda.device_count()
    dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', rank)) % ngpu}")
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    amp = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}[a.amp]

    root_dir = N.root(a.name)
    B = np.load(os.path.join(root_dir, "blocks.npz"))
    T = np.load(os.path.join(root_dir, f"target_{N.ztag(a.z0)}.npz"))
    info = json.loads(str(T["info"]))
    if a.lmax:
        info["lmax_target"], info["lmax"] = info["lmax"], int(a.lmax)      # stored in config.json with the run
    tiles, tstart, tnb = B["tiles"], B["tile_start"], B["tile_nb"]
    if a.max_tiles:
        sl = slice(a.tile_start, a.tile_start + a.max_tiles)
        tiles, tstart, tnb = tiles[sl], tstart[sl], tnb[sl]
    keep = np.concatenate([np.arange(s, s + n) for s, n in zip(tstart, tnb)])     # global block rows
    nb_all = len(keep)
    baux_raw = np.load(os.path.join(root_dir, "baux.npy"))[keep]
    # shuffle: block row -> row of the block at the same place inside the source tile (-1: none)
    off = np.concatenate([[0], np.cumsum(tnb)])
    src_tile = np.arange(len(tiles))
    src = np.arange(nb_all)
    if a.shuffle:
        src_tile, src = N.shuffle_source(B["b"][keep] & 4095, tnb, a.shuffle)
        baux_raw = np.where(src[:, None] >= 0, baux_raw[np.maximum(src, 0)], 0.0).astype(np.float32)
    baux_all = N.standardise_baux(baux_raw)
    if not a.stars:
        baux_all[:, 0] = 0.0
    bvalid = N.block_valid(root_dir)[keep]
    if a.shuffle:                                               # the data of a block came from elsewhere: both places must be good
        bvalid = bvalid & (baux_raw[:, 1] >= 0.5) & np.where(src >= 0, bvalid[np.maximum(src, 0)], False)
    split = B["split"][keep]

    # this rank's share
    parts = partition(tnb, size)
    counts = np.array([int(tnb[lo:hi].sum()) for lo, hi in parts])
    displs = np.concatenate([[0], np.cumsum(counts)[:-1]])
    lo, hi = parts[rank]
    nb = int(counts[rank])
    spec = torch.empty((nb, 8, 8, N.NCHAN), dtype=torch.float16, device=dev)
    aux = torch.empty((nb, 8, 8, N.NCHAN), dtype=torch.uint8, device=dev)
    own = tuple(float(x) for x in a.own.split(",") if x)
    chi2 = tuple(float(x) for x in a.chi2.split(",") if x)
    use_sloc = bool(own or chi2)
    sloc = torch.ones((nb, N.NCHAN), dtype=torch.float32, device=dev) if use_sloc else None
    sl_tiles = []

    def rd(i):
        t = int(tiles[src_tile[i]])
        s_ = np.load(os.path.join(root_dir, "spec", f"tile_{t:05d}.npy"))
        a_ = np.load(os.path.join(root_dir, "aux", f"tile_{t:05d}.npy"))
        if a.shuffle:
            r = src[off[i]:off[i + 1]] - off[src_tile[i]]
            so, ao = np.zeros((len(r),) + s_.shape[1:], s_.dtype), np.zeros((len(r),) + a_.shape[1:], a_.dtype)
            so[r >= 0], ao[r >= 0] = s_[r[r >= 0]], a_[r[r >= 0]]
            return so, ao
        return s_, a_

    k = 0
    with ThreadPoolExecutor(8) as ex:
        for s_, a_ in ex.map(rd, range(lo, hi)):
            n = len(s_)
            spec[k:k + n] = torch.from_numpy(s_).to(dev)
            aux[k:k + n] = torch.from_numpy(a_).to(dev)
            if use_sloc and n:
                sloc[k:k + n] = local_sigma(spec[k:k + n], aux[k:k + n])
                sl_tiles.append(sloc[k].cpu().numpy())
            k += n
    assert k == nb
    baux = torch.tensor(baux_all[displs[rank]:displs[rank] + nb], device=dev)
    t_load = time.time() - t_start
    gb = (spec.numel() * 2 + aux.numel()) / 2 ** 30
    print(f"rank {rank}/{size} {dev} tiles {lo}:{hi} blocks {nb} data {gb:.1f} GiB loaded in {t_load:.0f} s", flush=True)
    if use_sloc and sl_tiles:
        ok = np.ones(N.NCHAN, bool)
        ok[N.BAD_CHANNELS] = False
        sl = np.array(sl_tiles)[:, ok]
        with torch.no_grad():
            j = min(nb, 20000)
            vv = ((aux[:j] & 63) > 0)[..., ok]
            fr = [float((((spec[:j].float() / sloc[:j, None, None, :]) > k_)[..., ok] & vv).sum() / vv.sum().clamp(min=1)) for k_ in own]
            nn_ = vv.sum(-1).float()
            zz = ((((spec[:j].float() / sloc[:j, None, None, :])[..., ok] * vv) ** 2).sum(-1) - nn_) / torch.sqrt(2 * nn_.clamp(min=1))
            fz = [float((zz > k_).float().mean()) for k_ in chi2]
        print(f"rank {rank}: tile noise / all-sky noise, percentiles 1/50/99 {np.round(np.percentile(sl, [1, 50, 99]), 3)}; "
              f"own flags at {own} set on {np.round(fr, 4)} of the valid channel-pixels, chi2 flags at {chi2} on "
              f"{np.round(fz, 4)} of the pixels (first {j} blocks)", flush=True)

    wave = np.load(os.path.join(root_dir, "sigma.npz"))["wave"]
    torch.manual_seed(a.seed)
    model = LocalNet(wave, a.kind, tuple(int(x) for x in a.width.split(",")), a.nfeat, a.bwidth, bool(a.conv2d), bool(a.outlier),
                     a.block, a.fscale, own, chi2).to(dev)
    params = [p for p in model.parameters()]
    npar = n_params(model)

    def put(v, targets):
        """Copy a flat vector into tensors (logical order, so any memory format)."""
        v, k = torch.as_tensor(v, dtype=torch.float32, device=dev), 0
        with torch.no_grad():
            for t in targets:
                t.copy_(v[k:k + t.numel()].view(t.shape))
                k += t.numel()

    def set_flat(v):
        put(v, params)

    def get_flat():
        return torch.cat([p.detach().reshape(-1) for p in params]).cpu().numpy().astype(np.float64)

    def forward(i, j=None):
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            if j is None:
                return model(spec[i], aux[i], baux[i], sloc[i] if use_sloc else None)
            return model(spec[i:j], aux[i:j], baux[i:j], sloc[i:j] if use_sloc else None)

    def pass1():
        out = torch.empty(nb, dtype=torch.float32, device=dev)
        with torch.no_grad():
            for i in range(0, nb, 2 * a.chunk):
                out[i:i + 2 * a.chunk] = forward(i, min(i + 2 * a.chunk, nb))
        return out.cpu().numpy()

    gen = torch.Generator(device=dev)
    gen.manual_seed(1000 * a.seed + rank)

    def pass2(g):
        model.zero_grad(set_to_none=True)
        g = torch.as_tensor(g, device=dev)
        idx = torch.nonzero(g, as_tuple=False).squeeze(1)
        if a.frac < 1 and len(idx):
            n = max(1, int(round(a.frac * len(idx))))       # fixed number: fixed chunk shapes for cuDNN
            idx = idx[torch.randperm(len(idx), device=dev, generator=gen)[:n].sort().values]
            g = g * (len(g.nonzero()) / n)
        for i in range(0, len(idx), a.chunk):
            ii = idx[i:i + a.chunk]
            (forward(ii) * g[ii]).sum().backward()
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        return torch.cat([p.grad.reshape(-1) for p in params]).cpu().numpy().astype(np.float64)

    if rank == 0:
        run_dir = os.path.join(root_dir, "runs", f"{N.ztag(a.z0)}_{a.run}")
        os.makedirs(run_dir, exist_ok=True)
        off = []
        for o in [x for x in a.off.split(",") if x]:
            To = np.load(os.path.join(root_dir, f"target_{o}.npz"))
            off.append((To["t"][keep].astype(np.float64), To["comp"][keep].astype(np.float64)))
        R = Root(B["ring"][keep], split, T["comp"][keep].astype(np.float64), bvalid, T["t"][keep].astype(np.float64),
                 T["nvar"][keep].astype(np.float64), info, dev, off, a.lam)
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(a.warmup, 1)) * (
            0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps))))
        cfg = dict(vars(a), code=N.code_version(), n_params=npar, ranks=size, n_blocks=nb_all, n_tiles=int(len(tiles)), info=info,
                   edges=R.cor.edges.tolist(), nmodes=R.cor.nmodes.tolist(), band_weight=R.wb.cpu().numpy().tolist(),
                   target_snr=R.snr.tolist(), n_mask=R.nmask)
        json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=1)
        if a.shuffle:
            say(f"shuffled tiles (seed {a.shuffle}): {(src >= 0).mean():.3f} of the blocks have data")
        say(f"run {run_dir}: {a.kind}, {npar} parameters, {nb_all} blocks in {len(tiles)} tiles on {size} GPUs, "
            f"lmax {info['lmax']}, {R.cor.nb} bands, blocks train/val/test {R.nmask}")
        hist, best, m_all = [], (-np.inf, None, -1), np.empty(nb_all, np.float32)
        g_all = np.empty(nb_all, np.float32)
        if a.init:                                            # the other ranks get the parameters at step 0
            v = np.load(os.path.join(root_dir, "runs", f"{N.ztag(a.z0)}_{a.init}", "best_params.npy"))
            if len(v) != npar:
                raise SystemExit(f"--init {a.init}: {len(v)} parameters, this network has {npar}")
            set_flat(v)
            say(f"parameters of run {a.init} as the starting point")
    else:
        R = m_all = g_all = None
    g_loc, gsum, flat = np.empty(nb, np.float32), np.zeros(npar), np.empty(npar)
    ctrl = np.zeros(1, np.int64)

    step, t_loop = 0, time.time()
    while True:
        t0 = time.time()
        if rank == 0:
            flat[:] = get_flat()
            dt = (time.time() - t_loop) / step if step else 0.0
            ctrl[0] = int(step < a.steps and time.time() - t_start + 2 * dt < a.minutes * 60)
            if step == 0:
                t_loop = time.time()
        comm.Bcast(ctrl, root=0)
        comm.Bcast(flat, root=0)
        if rank:
            set_flat(flat)
        m_loc = pass1()
        comm.Gatherv(m_loc, [m_all, counts, displs, MPI.FLOAT], root=0)
        t1 = time.time()
        if rank == 0:
            if not np.isfinite(m_all).all():
                raise SystemExit("non-finite network output")
            g_all, met = R.step(m_all)
            if met["val"]["obj"] > best[0] or (np.isnan(met["val"]["obj"]) and met["train"]["obj"] > best[0]):
                sc = met["val"]["obj"] if not np.isnan(met["val"]["obj"]) else met["train"]["obj"]
                best = (sc, flat.copy(), step)
        t2 = time.time()
        if not ctrl[0]:
            break
        comm.Scatterv([g_all, counts, displs, MPI.FLOAT], g_loc, root=0)
        grad = pass2(g_loc)
        comm.Allreduce(grad, gsum, op=MPI.SUM)
        if rank == 0:
            if not np.isfinite(gsum).all():
                raise SystemExit("non-finite gradient")
            put(gsum, [p.grad for p in params])
            opt.step()
            sched.step()
            t3 = time.time()
            met.update(step=step, t_pass1=t1 - t0, t_root=t2 - t1, t_pass2=t3 - t2, lr=opt.param_groups[0]["lr"],
                       gnorm=float(np.sqrt((gsum ** 2).sum())))
            hist.append(met)
            if step % 5 == 0 or step < 5:
                say(f"step {step:4d}  train {met['train']['score']:+.4f} (all modes {met['train']['r_all']:+.4f})  "
                    f"val {met['val']['score']:+.4f} ({met['val']['r_all']:+.4f})  |g| {met['gnorm']:.3g}  "
                    f"pass1 {t1 - t0:.2f} s  sht {t2 - t1:.2f} s  pass2 {t3 - t2:.2f} s"
                    + ("  leak train " + " ".join(f"{x:+.3f}" for x in met["train"]["leak"]) + "  val "
                       + " ".join(f"{x:+.3f}" for x in met["val"]["leak"]) if a.off else ""))
            if step % 20 == 0:
                json.dump(hist, open(os.path.join(run_dir, "history.json"), "w"))
                np.save(os.path.join(run_dir, "best_params.npy"), best[1])
        step += 1

    # final: best parameters, map of all blocks, all three splits
    if rank == 0:
        flat[:] = best[1]
    comm.Bcast(flat, root=0)
    set_flat(flat)
    m_loc = pass1()
    comm.Gatherv(m_loc, [m_all, counts, displs, MPI.FLOAT], root=0)
    if rank == 0:
        final_splits = SPLITS if a.test else SPLITS[:2]
        final = {s: R.evaluate(m_all, s) for s in final_splits}
        final.update(best_step=best[2], steps=step, minutes=(time.time() - t_start) / 60, load_s=t_load,
                     s_per_step=(time.time() - t_loop) / max(step, 1),
                     pixels_per_s_per_gpu=64.0 * nb_all / size / max(np.mean([h["t_pass1"] for h in hist]) if hist else 1, 1e-9))
        json.dump(hist, open(os.path.join(run_dir, "history.json"), "w"))
        json.dump(final, open(os.path.join(run_dir, "final.json"), "w"), indent=1)
        np.save(os.path.join(run_dir, "best_params.npy"), best[1])
        np.save(os.path.join(run_dir, "map.npy"), m_all)
        np.save(os.path.join(run_dir, "rows.npy"), keep)
        torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
        say(f"finished: {step} steps, best step {best[2]}, {final['s_per_step']:.2f} s per step, "
            f"forward {final['pixels_per_s_per_gpu'] / 1e6:.1f} M pixels per s per GPU")
        for s in final_splits:
            say(f"  {s:5s} score {final[s]['score']:+.4f}  all modes {final[s]['r_all']:+.4f}  bands "
                + " ".join(f"{x:+.3f}" for x in final[s]["r"])
                + (f"  penalty {final[s]['pen']:.5f}  leak " + " ".join(f"{x:+.3f}" for x in final[s]["leak"]) if a.off else ""))


if __name__ == "__main__":
    main()
