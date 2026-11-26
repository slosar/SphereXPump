#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 1 -t 00:10:00
#SBATCH --ntasks-per-node=1 --gpus-per-task=1 -c 32
#SBATCH -J spx_nntest -o logs/%x-%j.out
# Tests of the network code, to run from a new checkout before anything else:
# the CPU tests of tests/ (also run locally: python -m pytest) and the GPU check of the almond transform.
source scripts/nn_env.sh
fail=0
srun -n 1 --gpus-per-task=1 -c 32 $PYNN -m pytest -q -p no:cacheprovider tests || fail=1
srun -n 1 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.test_sht || fail=1
echo "code $($PYNN -c 'from spherexpump.nn import common as N; print(N.code_version())')"
exit $fail
