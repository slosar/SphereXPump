#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 2 -t 00:30:00
#SBATCH -J spx_nnprep -o logs/%x-%j.out
# Training set of the local network: blocks, split and DESI target; auxiliary maps; the cache
# of SPHEREx spectra (finished tiles are skipped on a re-run).
set -e
source scripts/env.sh
NAME=${NAME:-lrg}; Z0=${Z0:-0.5}
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli nn-target --name $NAME --tracer LRG --z0 $Z0 --nproc 19
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli nn-aux --name $NAME --z0 $Z0 --nproc 64
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli nn-sigma --name $NAME --nproc 64
srun -N $SLURM_JOB_NUM_NODES --ntasks-per-node=1 -c 256 --cpu-bind=none $PY -u -m spherexpump.cli nn-cache --name $NAME --nproc 96
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli nn-collect --name $NAME
du -sh $PSCRATCH/spherex_ls/nn/$NAME
