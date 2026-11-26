"""Input paths, constants and the on-disk schema of the product.

Every path that the pipeline reads is defined here and recorded in the index file of the
product (index.h5, attribute ``inputs``)."""
import glob
import os

CFS = os.environ.get("CFS", "/global/cfs/cdirs")
PSCRATCH = os.environ.get("PSCRATCH", "/pscratch/sd/a/anze")

# ---------------------------------------------------------------- inputs
LS_ROOT = f"{CFS}/cosmo/data/legacysurvey/dr11"
SWEEP_DIR = {r: f"{LS_ROOT}/{r}/sweep/11.0" for r in ("north", "south")}
RANDOM_GLOB = f"{LS_ROOT}/randoms/randoms-1-*.fits"   # 20 files, 2500 / deg2 each, N/S resolved
RANDOM_DENSITY = 2500.0                               # per deg2 per file (header DENSITY)
ZALL = f"{CFS}/desi/public/dr1/spectro/redux/iron/zcatalog/v1/zall-pix-iron.fits"
LSS_DIR = f"{CFS}/desi/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5"
# clustering catalogues whose membership is recorded (bit i of CLUSTERING / DESI_FLAG >> 2)
TRACERS = ["LRG", "ELG_LOPnotqso", "QSO", "BGS_BRIGHT", "BGS_ANY"]
# SPHEREx cubes (12,288 tiles of 321 MB). Until 2026-11-25 they were read from
# /pscratch/sd/j/jeanchdj/spherex/dr1/...; that copy is gone. The files here give the same cache
# (four tiles of the set lrg compared bit by bit, 2026-11-26).
SPHEREX_ROOT = os.environ.get("SPHEREX_ROOT", f"{CFS}/cosmo/staging/spherex/dr1/hips5_cube/hips_20261026/Norder5")

OUT_ROOT = os.path.join(PSCRATCH, "spherex_ls")

# ---------------------------------------------------------------- geometry
NSIDE_TILE = 32          # tile i = NESTED pixel i of NSIDE 32 (HiPS order 5)
NSIDE_PIX = 16384        # image pixels: NESTED pixels of NSIDE 16384 (12.9 arcsec)
NTILE = 12 * NSIDE_TILE ** 2
NSIDE_IMG = 512          # image is 512 x 512
NPIX_TILE = NSIDE_IMG ** 2
TILE_SHIFT = 18          # p >> 18 = tile, p & (2**18 - 1) = index inside the tile
REL_MASK = (1 << TILE_SHIFT) - 1
NSIDE_COV = 4096         # coverage maps: NESTED NSIDE 4096 = 4 x 4 image pixels = 128 x 128 per tile
COV_SHIFT = 4            # p >> 4 = pixel of NSIDE 4096
NCOV_TILE = 128
NSIDE_DESI_SEL = 256     # NSIDE of the cells used to pick DESI objects near a sweep file
SEL_SHIFT = 12           # p >> 12 = pixel of NSIDE 256

# ---------------------------------------------------------------- matching
MATCH_CAND_ARCSEC = 2.0  # candidates kept in pass 1
MATCH_ARCSEC = 1.0       # radius of the final DESI <-> DR11 match

# ---------------------------------------------------------------- codes
BANDS = ["G", "R", "I", "Z", "W1", "W2"]
NOBS_BANDS = ["G", "R", "I", "Z"]
REGIONS = ["north", "south"]                                   # REGION code = index
TYPE_CODES = {"PSF": 1, "REX": 2, "EXP": 3, "DEV": 4, "SER": 5, "DUP": 6}   # 0 = other
SPECTYPE_CODES = {"GALAXY": 0, "QSO": 1, "STAR": 2}              # 255 = other
DESI_SURVEY_CODES = {"cmx": 0, "sv1": 1, "sv2": 2, "sv3": 3, "main": 4, "special": 5}
DESI_PROGRAM_CODES = {"backup": 0, "bright": 1, "dark": 2, "other": 3}

# DESI_FLAG of a source (uint8)
FLAG_DESI = 1            # matched to a DESI DR1 redshift
FLAG_ZWARN0 = 2          # ... with ZWARN == 0
FLAG_TRACER0 = 4         # bit 2 + j: in clustering catalogue TRACERS[j] (j = 0..4)
FLAG_STAR = 128          # ... with SPECTYPE == STAR

# ---------------------------------------------------------------- schema
# Source table (one HDF5 dataset per column in every tile file). The shard files of pass 1 have
# the same columns plus P (int64, full-resolution NESTED pixel).
SRC_COLUMNS = (
    [("RA", "f8"), ("DEC", "f8"), ("RELEASE", "i2"), ("BRICKID", "i4"), ("OBJID", "i4"),
     ("REGION", "u1"), ("TYPE", "u1")]
    + [(f"FLUX_{b}", "f4") for b in BANDS]
    + [(f"FLUX_IVAR_{b}", "f4") for b in BANDS]
    + [("EBV", "f4"), ("SHAPE_R", "f4"), ("MASKBITS", "i4")]
    + [(f"NOBS_{b}", "i2") for b in NOBS_BANDS]
    + [("GAIA_PHOT_G_MEAN_MAG", "f4")]
    + [(c + s, "f4") for s in ("", "_I") for c in ("Z_PHOT_MEDIAN", "Z_PHOT_STD", "Z_PHOT_L68", "Z_PHOT_U68")]
    + [("Z_SPEC", "f4"), ("SURVEY_BITMASK", "i4"), ("TRAINING", "u1")]
    + [("Z_DESI", "f4"), ("DESI_ROW", "i4"), ("DESI_FLAG", "u1")]
)
SHARD_DTYPE = [("P", "i8")] + SRC_COLUMNS

# DESI table: zall-pix columns kept (renamed where needed) and derived columns
ZALL_READ = ["TARGETID", "SURVEY", "PROGRAM", "Z", "ZERR", "ZWARN", "SPECTYPE", "DELTACHI2",
             "COADD_FIBERSTATUS", "TARGET_RA", "TARGET_DEC", "OBJTYPE", "RELEASE", "BRICKID",
             "BRICK_OBJID", "DESI_TARGET", "BGS_TARGET", "MWS_TARGET", "SCND_TARGET",
             "SV1_DESI_TARGET", "SV3_DESI_TARGET", "ZCAT_NSPEC", "ZCAT_PRIMARY"]
DESI_COLUMNS = (
    [("TARGETID", "i8"), ("TARGET_RA", "f8"), ("TARGET_DEC", "f8"), ("Z", "f8"), ("ZERR", "f4"),
     ("ZWARN", "i8"), ("SPECTYPE", "u1"), ("DELTACHI2", "f4"), ("COADD_FIBERSTATUS", "i4"),
     ("SURVEY", "u1"), ("PROGRAM", "u1"), ("ZCAT_NSPEC", "i2"),
     ("DESI_TARGET", "i8"), ("BGS_TARGET", "i8"), ("MWS_TARGET", "i8"), ("SCND_TARGET", "i8"),
     ("SV1_DESI_TARGET", "i8"), ("SV3_DESI_TARGET", "i8"),
     ("DR9_RELEASE", "i2"), ("DR9_BRICKID", "i4"), ("DR9_OBJID", "i4"),
     ("CLUSTERING", "u1"), ("Z_LSS", "f4")]
    + [(f"WEIGHT_{t}", "f4") for t in TRACERS]
    + [("P_OWN", "i8"), ("MATCH_STATUS", "u1"), ("MATCH_DIST", "f4"), ("LS_ROW", "i4")]
)
# MATCH_STATUS: 0 no DR11 source within MATCH_ARCSEC; 1 matched (LS_ROW is the row of the source
# in the same tile file); 2 a DR11 source within MATCH_ARCSEC exists but is matched to a closer
# DESI object. Objects with status 1 are filed under the pixel of their DR11 source, the others
# under their own pixel P_OWN.
DESI_WORK_EXTRA = [("LS_SHARD", "i4"), ("LS_SHARDROW", "i4"), ("P_FILE", "i8")]

# coverage counts per NSIDE-4096 cell (uint8 [NQ, 128, 128]); randoms of all 20 files
MASKBITS_N = 24          # bits 0..23 counted separately (DR11 uses bits above 16)
COV_COUNT_NAMES = (["N_RAND", "N_OBS_G", "N_OBS_R", "N_OBS_I", "N_OBS_Z", "N_OBS_GRZ", "N_GRZ_CLEAN"]
                   + [f"N_MASKBIT_{b}" for b in range(MASKBITS_N)] + ["N_MASKBIT_HIGHER"])
# N_GRZ_CLEAN: NOBS_G,R,Z >= 1 and MASKBITS & (BRIGHT | GALAXY | CLUSTER) == 0 (bits 1, 12, 13)
CLEAN_MASK = (1 << 1) | (1 << 12) | (1 << 13)
# mean of random-catalogue quantities per cell (float32 [NM, 128, 128], NaN without randoms);
# depths averaged over randoms with NOBS >= 1 in the band, EBV over all randoms
COV_MEAN_NAMES = ["GALDEPTH_G", "GALDEPTH_R", "GALDEPTH_I", "GALDEPTH_Z", "PSFDEPTH_W1", "PSFDEPTH_W2", "EBV"]


def version_dir(version):
    return os.path.join(OUT_ROOT, version)


def work_dir(version):
    return os.path.join(version_dir(version), "work")


def tile_file(version, i):
    return os.path.join(version_dir(version), "tiles", f"tile_{i:05d}.h5")


def sweep_list():
    """All sweep files, north first; the shard id of a file is its position in this list."""
    out = []
    for r in REGIONS:
        for f in sorted(glob.glob(os.path.join(SWEEP_DIR[r], "sweep-*.fits"))):
            out.append((f, r))
    return out


def photoz_path(path):
    d, f = os.path.split(path)
    return os.path.join(d + "-photo-z", f.replace(".fits", "-pz.fits"))


def random_files():
    return sorted(glob.glob(RANDOM_GLOB), key=lambda s: int(s.rsplit("-", 1)[1].split(".")[0]))
