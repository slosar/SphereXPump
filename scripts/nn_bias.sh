#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 1 -t 00:30:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnbias -o logs/%x-%j.out
# Slice auto-spectra of the four DESI tracers for b(z) (docs/NN.md): one GPU per tracer.
# The fit needs CAMB and is run locally: python -m spherexpump.nn.bias fit <copy of <set>/bias/>
source scripts/nn_env.sh
for T in BGS_BRIGHT LRG ELG_LOPnotqso QSO; do
  srun -n 1 --gpus-per-task=1 -c 32 --exact $PYNN -u -m spherexpump.nn.bias run --name ${NAME:-lrg} --tracer $T --nproc 16 &
done
wait
