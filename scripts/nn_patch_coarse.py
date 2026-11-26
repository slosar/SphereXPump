"""NSIDE-64 summary of the training set: input statistics and network outputs per 0.84 deg2 pixel."""
import numpy as np
root = "/pscratch/sd/a/anze/spherex_ls/nn/lrg"
B = np.load(f"{root}/blocks.npz"); b, split, cell = B["b"], B["split"], B["cell"]
baux = np.load(f"{root}/baux.npy"); rms = np.load(f"{root}/rms.npy")
ok = baux[:, 1] >= 0.5
p64 = b >> 10                       # NSIDE 2048 -> 64: 5 levels
u, inv = np.unique(p64, return_inverse=True)
n = np.bincount(inv, ok, len(u))
def mean(v): return np.bincount(inv, v * ok, len(u)) / np.maximum(n, 1)
def med(v):
    o = np.lexsort((v, inv)); vs, iv = v[o], inv[o]
    start = np.searchsorted(iv, np.arange(len(u))); cnt = np.bincount(iv, minlength=len(u))
    return vs[np.minimum(start + cnt // 2, len(vs) - 1)]
out = dict(pix=u, n=n, nall=np.bincount(inv, minlength=len(u)), split=np.round(mean(split.astype(float))).astype(int), cell=cell[np.unique(inv, return_index=True)[1]],
           rms_med=med(np.where(ok, rms, np.nan)), rms_mean=mean(rms), nhits=mean(baux[:, 2]), outlier=mean(baux[:, 3]), stars=mean(baux[:, 0]), valid=np.bincount(inv, baux[:, 1], len(u)) / np.bincount(inv, minlength=len(u)))
T = np.load(f"{root}/target_z0500.npz"); out["t"] = mean(T["t"]); out["comp"] = mean(T["comp"])
for r in ("wc_s0", "wc_s1", "wc_s2", "cnn_flag", "cnn", "base0", "seed1", "seed2", "linear"):
    m = np.load(f"{root}/runs/z0500_{r}/map.npy").astype(np.float64)
    mu, sd = m[ok].mean(), m[ok].std()
    z = (m - mu) / sd
    out[f"m_{r}"] = mean(z); out[f"s_{r}"] = np.sqrt(np.maximum(mean(z ** 2) - mean(z) ** 2, 0)); out[f"a_{r}"] = mean(np.abs(z) > 5)
print("global rms percentiles 1/50/99/99.9:", np.nanpercentile(np.where(ok, rms, np.nan), [1, 50, 99, 99.9]))
np.savez("/pscratch/sd/a/anze/spherex_ls/nn/lrg/patch_coarse.npz", **out)
print("pixels", len(u))
