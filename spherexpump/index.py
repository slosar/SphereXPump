"""Stage 'index': index.h5 of the product (per-tile summary, layout, inputs, diagnostics)."""
import glob
import json
import os

import h5py
import numpy as np

from . import config as C
from . import geometry as G
from .parallel import log, pool_imap
from .tiles import SUMMARY


def _attrs(path):
    with h5py.File(path, "r") as h:
        return tuple(h.attrs[k] for k, _ in SUMMARY)


def run(version, nproc):
    vd, w = C.version_dir(version), C.work_dir(version)
    files = sorted(glob.glob(os.path.join(vd, "tiles", "tile_*.h5")))
    rows = np.array(list(pool_imap(_attrs, files, nproc, label="index")), SUMMARY)
    rows = rows[np.argsort(rows["tile"])]
    rel, inv, cov_rel = G.load_layout(version)
    diag = {}
    for name in ("resolve", "desi_prep", "randoms"):
        p = os.path.join(w, f"{name}.json")
        if os.path.exists(p):
            diag[name] = json.load(open(p))
    git = open(os.path.join(w, "git_version.txt")).read().strip() if os.path.exists(os.path.join(w, "git_version.txt")) else ""
    inputs = {"sweeps": C.SWEEP_DIR, "photoz": {r: d + "-photo-z" for r, d in C.SWEEP_DIR.items()},
              "randoms": C.RANDOM_GLOB, "zall": C.ZALL, "lss": C.LSS_DIR, "tracers": C.TRACERS,
              "spherex": C.SPHEREX_ROOT}
    out = os.path.join(vd, "index.h5")
    with h5py.File(out + ".tmp", "w") as h:
        for k, _ in SUMMARY:
            h.create_dataset(f"tiles/{k}", data=rows[k])
        h.create_dataset("layout/rel", data=rel)
        h.create_dataset("layout/inv", data=inv)
        h.create_dataset("layout/cov_rel", data=cov_rel)
        h.attrs.update(version=version, git=git, inputs=json.dumps(inputs), diagnostics=json.dumps(diag),
                       src_columns=json.dumps(C.SRC_COLUMNS), desi_columns=json.dumps(C.DESI_COLUMNS),
                       cov_count_names=json.dumps(C.COV_COUNT_NAMES), cov_mean_names=json.dumps(C.COV_MEAN_NAMES),
                       type_codes=json.dumps(C.TYPE_CODES), spectype_codes=json.dumps(C.SPECTYPE_CODES),
                       desi_survey_codes=json.dumps(C.DESI_SURVEY_CODES), desi_program_codes=json.dumps(C.DESI_PROGRAM_CODES),
                       regions=json.dumps(C.REGIONS), match_arcsec=C.MATCH_ARCSEC, match_cand_arcsec=C.MATCH_CAND_ARCSEC)
    os.replace(out + ".tmp", out)
    log(f"index: {len(rows)} tiles, {rows['n_src'].sum()} sources, {rows['n_desi'].sum()} DESI rows -> {out}")
