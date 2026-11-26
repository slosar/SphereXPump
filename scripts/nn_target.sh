#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 1 -t 00:15:00
#SBATCH -J spx_nntgt -o logs/%x-%j.out
# Further targets on the blocks of an existing training set (docs/NN.md): other windows, other tracers.
#   TRACER=BGS_BRIGHT Z0=0.3 SIGMA=0.05 sbatch --export=ALL scripts/nn_target.sh
#   TRACER=LRG Z0=0.65,0.7,0.8 SIGMA=0.05 TAG=_w05 sbatch --export=ALL scripts/nn_target.sh     # target_z0650_w05.npz, ...
set -e
source scripts/env.sh
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli nn-target --name ${NAME:-lrg} --tracer ${TRACER:-LRG} --z0 ${Z0:-0.8} --sigma-z ${SIGMA:-0.06} --tag "${TAG:-}" --nproc 19
