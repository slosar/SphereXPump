#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 2 -t 00:30:00
#SBATCH -J spx_nnprep -o logs/%x-%j.out
# Training set of the local network: blocks, split and DESI target; auxiliary maps; the cache
# of SPHEREx spectra (finished tiles are skipped on a re-run).
#   NAME=lrg Z0=0.5 sbatch --export=ALL scripts/nn_prep.sh                 # one tracer, one window
# A set whose blocks and targets exist already (scripts/nn_targets.sh), without pipeline flags and with
# the list of anomalous patches:
#   NAME=prod TARGET=0 FLAG_MASK=0 BADMASK=$PSCRATCH/spherex_ls/nn/lrg/patches/bad_mask_nside64.npy \
#     sbatch --export=ALL scripts/nn_prep.sh
set -e
source scripts/env.sh
NAME=${NAME:-lrg}; Z0=${Z0:-0.5}
FM=""; [ -n "$FLAG_MASK" ] && FM="--flag-mask $FLAG_MASK"
[ "${TARGET:-1}" = 1 ] && srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli nn-target --name $NAME --tracer ${TRACER:-LRG} --z0 $Z0 --nproc 19
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli nn-aux --name $NAME --z0 $Z0 --nproc 64
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli nn-sigma --name $NAME --nproc 64 $FM
srun -N $SLURM_JOB_NUM_NODES --ntasks-per-node=1 -c 256 --cpu-bind=none $PY -u -m spherexpump.cli nn-cache --name $NAME --nproc 96 $FM
[ -n "$BADMASK" ] && cp $BADMASK $PSCRATCH/spherex_ls/nn/$NAME/bad_mask_nside64.npy
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.cli nn-collect --name $NAME
cat $PSCRATCH/spherex_ls/nn/$NAME/cache.json
du -sh $PSCRATCH/spherex_ls/nn/$NAME
