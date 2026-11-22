import json, sys, os, glob
import numpy as np, h5py
sys.path.insert(0, os.path.expandvars("$PROJ_DIR/SphereXPump"))
from spherexpump.reader import Product
V = sys.argv[1]
R = json.load(open(f"/pscratch/sd/a/anze/spherex_ls/{V}/work/resolve.json"))
print(json.dumps({k: R[k] for k in ("ext_coeff", "photoz_survey_bitmask", "duplicate_bricks_north", "duplicate_bricks_south", "n_candidates", "t_read_total_s")}, indent=0))
P = Product(f"/pscratch/sd/a/anze/spherex_ls/{V}")
i = int(P.tiles[np.argmax(P.index["n_src"])])
print("tile", i, {k: P.index[k][P.tiles == i][0] for k in P.index})
with P.tile(i) as t:
    s = t.src()
    for c in ("Z_PHOT_MEDIAN", "Z_PHOT_MEDIAN_I", "Z_SPEC", "SHAPE_R", "GAIA_PHOT_G_MEAN_MAG", "FLUX_I", "NOBS_I", "TRAINING", "DESI_FLAG"):
        v = s[c]
        print(c, v.dtype, "nan", np.isnan(v).sum() if v.dtype.kind == "f" else "-", "min", np.nanmin(v), "max", np.nanmax(v), "uniq<", np.unique(v[:100000])[:6])
    n = t.counts()
    print("counts mean", n.mean(), "max", n.max(), "hist", np.bincount(n.ravel())[:10])
    cv = t.cov()
    print("cov N_RAND mean", cv["N_RAND"].mean(), "GALDEPTH_Z", np.nanmedian(cv["GALDEPTH_Z"]))
print("size MB", os.path.getsize(P.path(i)) / 1e6, "bytes/src", os.path.getsize(P.path(i)) / s["RA"].size)
