#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 1 -t 00:15:00
#SBATCH --ntasks-per-node=1 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnbe -o logs/%x-%j.out
# Train and validation band correlations of runs at given lmax (no test area):
#   Z0=0.5 RUNS=wc_nobit_s0,wc_l800_s0 LMAX=0,800 TAG=_l800 sbatch --export=ALL scripts/nn_bandeval.sh
source scripts/nn_env.sh
srun -n 1 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.bandeval --name ${NAME:-lrg} --z0 ${Z0:-0.5} --runs ${RUNS:?} --lmax ${LMAX:-0} --tag "${TAG:-}" --off "${OFF:-}"
