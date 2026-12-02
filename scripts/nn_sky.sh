#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 8 -t 00:30:00
#SBATCH -J spx_nnsky -o logs/%x-%j.out
# Trained networks applied to the SPHEREx sky outside the training set (spherexpump/nn/sky.py): all windows Z0 and
# runs RUNS of the set NAME in one pass over the tiles, then full-sky maps <set>/sky/map_<ztag>_<run>.npy with
# valid.npy, nhits.npy, rms.npy. The tile list and the Gaia stellar density come from scripts/nn_sky_prep.sh (CPU).
#   sbatch --export=ALL scripts/nn_sky.sh                       # after nn_sky_prep.sh; a finished pass is not made again
#   LENS=1 NAME=lrg Z0=0.5 RUNS=cnn,cnn_flag sbatch ...          # the first use: one window, then the Planck cross-spectra
source scripts/nn_env.sh
NAME=${NAME:-prod}; Z0=${Z0:-0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0}; RUNS=${RUNS:-lam0ft_s0,lam3ft_s0}
ARGS="--name $NAME --z0 $Z0 --runs $RUNS"
[ -e $PSCRATCH/spherex_ls/nn/$NAME/sky/tiles.npy ] || { echo "no tile list: run scripts/nn_sky_prep.sh first"; exit 1; }
srun -N $SLURM_JOB_NUM_NODES -n $((4 * SLURM_JOB_NUM_NODES)) --ntasks-per-node=4 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.sky apply $ARGS --nproc 24 || exit 1
srun -N 1 -n 1 -c 128 $PYNN -u -m spherexpump.nn.sky collect $ARGS || exit 1
[ -n "$LENS" ] && srun -N 1 -n 1 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.lensing --name $NAME --z0 $Z0 --runs $RUNS
exit 0
