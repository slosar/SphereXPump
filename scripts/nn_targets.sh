#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 1 -t 00:30:00
#SBATCH -J spx_nntgts -o logs/%x-%j.out
# Production set: blocks on the union of the DESI tracer footprints and one combined-tracer target per
# window (spherexpump/nn/target_multi.py). Cells of the set BASE keep their place in the split.
#   NAME=prod BASE=lrg sbatch --export=ALL scripts/nn_targets.sh
#   NAME=prodw BASE=prod Z0=1.2,1.4,1.6,1.8 SIGMA_REL=0.15 ZMAX=3.6 sbatch --export=ALL scripts/nn_targets.sh
#   NAME=prodh BASE=prod Z0=1.5,2.0,2.5 SIGMA_ABS=0.375 ZMAX=3.6 sbatch --export=ALL scripts/nn_targets.sh    # one width for all
set -e
source scripts/env.sh
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli nn-targets --name ${NAME:?} --base "${BASE:-lrg}" \
  --z0 ${Z0:-0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5} --nproc ${NPROC:-40} \
  --sigma-rel ${SIGMA_REL:-0.06} --sigma-abs ${SIGMA_ABS:-0} --zmax ${ZMAX:-2.4}
ls -la $PSCRATCH/spherex_ls/nn/$NAME | head -30
