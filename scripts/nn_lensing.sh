#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 1 -t 00:10:00
#SBATCH --ntasks-per-node=1 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnlens -o logs/%x-%j.out
# Cross-spectra with Planck PR4 lensing from the full-sky maps of scripts/nn_sky.sh (docs/NN.md).
source scripts/nn_env.sh
srun -n 1 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.lensing --name ${NAME:-lrg} --z0 ${Z0:-0.5} --runs ${RUNS:-cnn,cnn_flag}
