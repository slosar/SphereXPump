"""Pixel-level look at one SPHEREx tile: header, flags, NHITS, raw and background-subtracted images."""
import sys, numpy as np, fitsio
sys.path.insert(0, "/global/cfs/cdirs/m4895/users/anze/SphereXPump")
from spherexpump.geometry import tile_path, load_layout
from spherexpump.nn import common as N
from spherexpump.nn.cache import _load
tile = int(sys.argv[1])
path = tile_path(tile)
out = {}
with fitsio.FITS(path) as F:
    if len(sys.argv) > 2:
        for h in F:
            print("HDU", h.get_extname(), h.get_exttype(), h.get_dims() if h.get_exttype() == "IMAGE_HDU" else h.get_nrows())
        hd = F["FLAGS"].read_header()
        for k in hd.keys():
            if k not in ("COMMENT", "HISTORY", ""): print("  FLAGS hdr", k, "=", hd[k], "/", hd.get_comment(k))
        hd = F[0].read_header()
        for k in hd.keys():
            if k not in ("COMMENT", "HISTORY", ""): print("  PRIMARY", k, "=", hd[k], "/", hd.get_comment(k))
        for rec in F[0].read_header().records():
            if rec["name"] in ("COMMENT", "HISTORY"): print("  ", rec["name"], rec.get("value", ""))
    im, nh, fl = F["IMAGE"].read(), F["NHITS"].read(), F["FLAGS"].read()
    names = [h.get_extname() for h in F]
    var = F["VARIANCE"].read() if "VARIANCE" in names else None
    wave = F["SPECTRAL_CHANNELS"].read()["WAVELENGTH"]
good = np.ones(N.NCHAN, bool); good[N.BAD_CHANNELS] = False
sig = np.load("/pscratch/sd/a/anze/spherex_ls/nn/lrg/sigma.npz")["sigma"]
from spherexpump.nn import cache                      # noqa: E402
cache.use_set("lrg")                                  # the flag mask of the set
d, nh2, valid, outl = _load(tile)                     # background-subtracted, as in the cache
rel, _, _ = load_layout(N.PRODUCT)
out["rel"] = rel
out["wave"] = wave; out["sigma"] = sig
out["nhits_mean"] = nh[good].mean(0); out["valid_frac"] = valid[good].mean(0)
bits = [b for b in range(32) if ((fl >> b) & 1).any()]
out["bits"] = np.array(bits)
out["flagfrac"] = np.array([((fl[good] >> b) & 1).mean(0) for b in bits]).astype(np.float32)          # [nbit, 512, 512]
out["flagfrac_valid"] = np.array([(((fl[good] >> b) & 1) * valid[good]).sum(0) / np.maximum(valid[good].sum(0), 1) for b in bits]).astype(np.float32)
bands = [(0.75, 1.1), (1.1, 1.65), (1.65, 2.42), (2.42, 3.82), (3.82, 4.42), (4.42, 5.0)]
raw, sub, sc = [], [], []
for lo, hi in bands:
    c = good & (wave >= lo) & (wave < hi)
    v = valid[c]
    raw.append(np.where(v, im[c], 0).sum(0) / np.maximum(v.sum(0), 1))
    x = np.where(v, d[c] / sig[c, None, None], 0)
    sub.append(x.sum(0) / np.maximum(v.sum(0), 1)); sc.append(np.sqrt((np.clip(x, -50, 50) ** 2).sum(0) / np.maximum(v.sum(0), 1)))
out["raw"], out["sub"], out["scat"] = np.array(raw, np.float32), np.array(sub, np.float32), np.array(sc, np.float32)
# per channel: medians of the raw image, scatter of the background-subtracted flux, NHITS, per quadrant (NSIDE-64 pixel)
quad = rel >> 16
out["quad"] = quad
st = np.zeros((4, N.NCHAN, 5))
for q in range(4):
    m = quad == q
    for c in range(N.NCHAN):
        v = valid[c][m]
        if v.sum() > 100:
            x = (d[c][m][v]) / sig[c]
            st[q, c] = [np.median(im[c][m][v]), 1.4826 * np.median(np.abs(x - np.median(x))), np.sqrt(np.mean(np.clip(x, -50, 50) ** 2)), nh[c][m][v].mean(), outl[c][m][v].mean()]
out["chan_stats"] = st
if var is not None:
    out["var_med"] = np.array([[np.median(var[c][quad == q]) for c in range(N.NCHAN)] for q in range(4)])
np.savez_compressed(f"/pscratch/sd/a/anze/spherex_ls/nn/lrg/patch_tile_{tile}.npz", **out)
print("tile", tile, "bits set anywhere:", bits, "HDUs", names)
