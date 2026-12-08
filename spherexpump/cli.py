"""python -m spherexpump.cli STAGE --version V [--nproc N] [--sids a,b,..] [--tiles a,b,..]

Stages, in order: prep, randoms, sweeps, resolve, tiles, index, checks, stats.
Training set (docs/NN.md): nn-target, nn-aux, nn-sigma, nn-cache, nn-collect.
sweeps and tiles may run as several srun tasks (work split by SLURM_PROCID / SLURM_NTASKS);
the others are single-task."""
import argparse
import os
import time


def _ints(s):
    if not s:
        return None
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--nproc", type=int, default=64)
    ap.add_argument("--sids", default="")
    ap.add_argument("--tiles", default="")
    ap.add_argument("--nrand", type=int, default=20, help="random files (debug: fewer)")
    ap.add_argument("--what", default="layout,sweeps,desi")
    ap.add_argument("--name", default="lrg", help="nn stages: name of the training set")
    ap.add_argument("--tracer", default="LRG")
    ap.add_argument("--z0", default="0.5", help="nn stages: window centres, comma separated")
    ap.add_argument("--sigma-z", type=float, default=0.05, help="nn-target: width of the Gaussian redshift window")
    ap.add_argument("--tag", default="", help="nn-target: appended to the file name, target_<ztag><tag>.npz")
    ap.add_argument("--base", default="", help="nn-targets: an older set whose cells keep their place in train / validation / test")
    ap.add_argument("--sigma-rel", type=float, default=0.06, help="nn-targets: sigma_z of the windows = this x (1 + z0)")
    ap.add_argument("--zmax", type=float, default=2.4, help="nn-targets: upper end of the redshift grid of the tracers")
    ap.add_argument("--sigma-abs", type=float, default=0.0, help="nn-targets: sigma_z of all windows, in place of --sigma-rel")
    ap.add_argument("--input-mode", choices=["contrast", "brightness"], help="retain calibrated brightness or subtract cell medians; both use fixed channel scales")
    ap.add_argument("--flag-mask", type=int, default=None, help="nn-sigma, nn-cache: FLAGS bits of the SPHEREx pipeline left out of "
                    "background and noise (a new set: 0 if not given; an existing set keeps its own, see nn/cache.py)")
    a = ap.parse_args()
    t0 = time.time()
    from .parallel import log
    log(f"stage {a.stage} version {a.version} nproc {a.nproc} pid {os.getpid()}")
    if a.stage == "prep":
        from . import prep
        prep.run(a.version, a.what.split(","))
    elif a.stage == "randoms":
        from . import randoms
        randoms.run(a.version, a.nproc, a.nrand)
    elif a.stage == "sweeps":
        from . import sweeps
        sweeps.run(a.version, a.nproc, _ints(a.sids))
    elif a.stage == "resolve":
        from . import resolve
        resolve.run(a.version)
    elif a.stage == "tiles":
        from . import tiles
        tiles.run(a.version, a.nproc, _ints(a.tiles))
    elif a.stage == "index":
        from . import index
        index.run(a.version, a.nproc)
    elif a.stage == "checks":
        from . import checks
        checks.run(a.version, a.nproc, _ints(a.tiles))
    elif a.stage == "stats":
        from . import stats
        stats.run(a.version, a.nproc, _ints(a.tiles))
    elif a.stage == "nn-target":
        from .nn import target
        target.run(a.name, a.tracer, [float(z) for z in a.z0.split(",")], a.nproc, a.sigma_z, a.tag)
    elif a.stage == "nn-targets":
        from .nn import target_multi
        target_multi.run(a.name, [float(z) for z in a.z0.split(",")], a.nproc, a.base, a.sigma_rel, a.zmax, a.sigma_abs)
    elif a.stage == "nn-aux":
        from .nn import aux
        aux.run(a.name, [float(z) for z in a.z0.split(",")], a.nproc)
    elif a.stage in ("nn-sigma", "nn-cache"):
        from .nn import cache
        cache.run(a.name, a.nproc, _ints(a.tiles), sigma_only=(a.stage == "nn-sigma"), flag_mask=a.flag_mask, input_mode=a.input_mode)
    elif a.stage == "nn-collect":
        from .nn import cache
        cache.collect(a.name)
    else:
        raise SystemExit(f"unknown stage {a.stage}")
    log(f"stage {a.stage} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
