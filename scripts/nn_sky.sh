#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 8 -t 00:30:00
#SBATCH -J spx_nnsky -o logs/%x-%j.out
# Networks applied to all SPHEREx tiles inside the Planck lensing mask, then the cross-spectra
# with Planck PR4 lensing (docs/NN.md). Every step skips what already exists.
source scripts/nn_env.sh
RUNS=${RUNS:-cnn,cnn_flag}
ARGS="--name ${NAME:-lrg} --z0 ${Z0:-0.5} --runs $RUNS"
srun -N 1 -n 1 -c 128 $PYNN -u -m spherexpump.nn.sky prep --name ${NAME:-lrg} --nproc 100 || exit 1
srun -N 8 -n 32 --ntasks-per-node=4 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.sky apply $ARGS --nproc 24 || exit 1
srun -N 1 -n 1 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.sky collect $ARGS || exit 1
srun -N 1 -n 1 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.lensing $ARGS
