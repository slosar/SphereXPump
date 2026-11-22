"""Process pools (fork, so that workers inherit imports and read-only globals) and the split of
work items over the tasks of a multi-node ``srun``."""
import multiprocessing as mp
import os
import sys
import time


def rank_size():
    return int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))


def my_items(items):
    r, n = rank_size()
    return items[r::n]


def pool_imap(func, items, nproc, label="", every=30.0):
    """Unordered map with a progress line every `every` seconds. nproc <= 1 runs serially."""
    t0, last, n = time.time(), time.time(), len(items)
    it = map(func, items) if nproc <= 1 else None
    pool = None
    if it is None:
        pool = mp.get_context("fork").Pool(nproc)
        it = pool.imap_unordered(func, items, chunksize=1)
    try:
        for k, res in enumerate(it, 1):
            if time.time() - last > every or k == n:
                last = time.time()
                r, s = rank_size()
                print(f"[{label} rank {r}/{s}] {k}/{n} done, {time.time() - t0:.0f} s", flush=True)
            yield res
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def log(*a):
    r, s = rank_size()
    print(f"[{time.strftime('%H:%M:%S')} rank {r}/{s}]", *a, flush=True)
    sys.stdout.flush()
