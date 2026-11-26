#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 1 -t 00:30:00
#SBATCH --ntasks-per-node=2 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnker -o logs/%x-%j.out
# Redshift kernels of the trained maps against fine DESI slices (docs/NN.md): one GPU per tracer.
source scripts/nn_env.sh
RUNS=${RUNS:-cnn,cnn_flag,shuffle,shuffle_flag,linear}
COMMON="--name ${NAME:-lrg} --z0 ${Z0:-0.5} --runs $RUNS --sigw ${SIGW:-0.01} --splits ${SPLITS:-train,val} --out ${OUT:-.}"
# OUT=<subdirectory of runs/> keeps a second set of runs apart (e.g. the architecture tests); SPLITS=test,train only for the finally chosen model
srun -n 1 --gpus-per-task=1 -c 32 --exact $PYNN -u -m spherexpump.nn.kernel $COMMON --tracer LRG --zmin 0.4 --zmax 1.1 &
srun -n 1 --gpus-per-task=1 -c 32 --exact $PYNN -u -m spherexpump.nn.kernel $COMMON --tracer BGS_BRIGHT --zmin 0.0 --zmax 0.5 &
wait
$PYNN -m spherexpump.nn.kernel --z0 ${Z0:-0.5} --fit $PSCRATCH/spherex_ls/nn/${NAME:-lrg}/runs/${OUT:-.}     # small file for the plots
