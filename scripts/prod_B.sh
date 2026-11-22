#!/bin/bash
#SBATCH -A m4895 -C cpu -q regular -N 4 -t 01:30:00
#SBATCH -J spx_B -o logs/%x-%j.out
# Production, part B (four nodes): pass 1 over the sweep files, DESI match, pass 2 over the
# tiles, index, checks and statistics. Every stage can be re-run: finished shards and tiles are
# skipped.
set -e
source scripts/env.sh
V=${V:-v1}
N=$SLURM_JOB_NUM_NODES
srun -N $N --ntasks-per-node=1 -c 256 --cpu-bind=none $PY -u -m spherexpump.cli sweeps --version $V --nproc 64
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli resolve --version $V
srun -N $N --ntasks-per-node=1 -c 256 --cpu-bind=none $PY -u -m spherexpump.cli tiles --version $V --nproc 64
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli index --version $V --nproc 64
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli checks --version $V --nproc 48
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli stats --version $V --nproc 64
