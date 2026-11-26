#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 4 -t 00:30:00
#SBATCH -J spx_nnpatch -o logs/%x-%j.out
# Anomalous patches from SPHEREx data alone (docs/NN.md): block scatter of every tile, then the
# list of NSIDE-64 pixels whose scatter exceeds the local reference. Skips what already exists.
source scripts/nn_env.sh
export OMP_NUM_THREADS=1
srun -N 4 -n 4 -c 256 $PYNN -u -m spherexpump.nn.patches scan --name ${NAME:-lrg} --nproc 100 || exit 1
srun -N 1 -n 1 -c 256 $PYNN -u -m spherexpump.nn.patches list --name ${NAME:-lrg} --thr ${THR:-1.2} --radius ${RADIUS:-4}
