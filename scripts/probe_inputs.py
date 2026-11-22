"""One-off probe of the input files: columns, dtypes, row counts, value sets."""
import glob, os, sys, time
import fitsio, numpy as np
L = os.path.expandvars("$CFS/cosmo/data/legacysurvey")
for reg in ("north", "south"):
    fs = sorted(glob.glob(f"{L}/dr11/{reg}/sweep/11.0/sweep-*.fits"))
    print(reg, len(fs), fs[0])
    h = fitsio.FITS(fs[0])[1]
    print(" nrows", h.get_nrows())
    for n, t in zip(h.get_colnames(), h.get_rec_dtype()[0].descr):
        print("  ", t)
    pz = fs[0].replace("11.0/", "11.0-photo-z/").replace(".fits", "-pz.fits")
    hp_ = fitsio.FITS(pz)[1]
    print(" pz nrows", hp_.get_nrows(), hp_.get_rec_dtype()[0].descr)
    d = hp_.read(columns=["SURVEY", "Z_SPEC", "Z_PHOT_MEDIAN"])
    u, c = np.unique(d["SURVEY"], return_counts=True)
    print(" SURVEY values", list(zip(u, c))[:30])
    s = h.read(columns=["TYPE", "MASKBITS", "RELEASE", "REF_CAT"], rows=np.arange(0, 200000))
    print(" TYPE", np.unique(s["TYPE"], return_counts=True))
    print(" RELEASE", np.unique(s["RELEASE"]), "REF_CAT", np.unique(s["REF_CAT"]))
R = sorted(glob.glob(f"{L}/dr11/randoms/randoms-*.fits"))
print("randoms", len(R), [os.path.basename(r) for r in R][:40])
h = fitsio.FITS(R[0])
print(h[1].get_nrows(), h[1].get_rec_dtype()[0].descr)
print(h[1].read_header())
D = os.path.expandvars("$CFS/desi/public/dr1/spectro/redux/iron/zcatalog/v1/zall-pix-iron.fits")
h = fitsio.FITS(D)[1]
print("zall", h.get_nrows())
for t in h.get_rec_dtype()[0].descr:
    print("  ", t)
d = h.read(columns=["OBJTYPE", "SURVEY", "PROGRAM", "SPECTYPE", "ZCAT_PRIMARY", "COADD_FIBERSTATUS"], rows=np.arange(0, 2000000))
for c in ("OBJTYPE", "SURVEY", "PROGRAM", "SPECTYPE", "ZCAT_PRIMARY"):
    print(c, np.unique(d[c], return_counts=True))
C = os.path.expandvars("$CFS/desi/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/LRG_NGC_clustering.dat.fits")
print(fitsio.FITS(C)[1].get_rec_dtype()[0].descr)
