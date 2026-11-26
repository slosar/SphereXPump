#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 4 -t 00:30:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nn -o logs/%x-%j.out
# One training run on all blocks, one MPI rank per GPU (16 x A100 40 GB hold the 178 GiB set).
#   RUN=cnn KIND=cnn STEPS=300 MIN=24 sbatch --export=ALL scripts/nn_train.sh
source scripts/nn_env.sh
NAME=${NAME:-lrg}; Z0=${Z0:-0.5}; RUN=${RUN:-cnn}; KIND=${KIND:-cnn}; STEPS=${STEPS:-300}; MIN=${MIN:-24}
srun -n $((4 * SLURM_JOB_NUM_NODES)) --gpus-per-task=1 -c 32 --cpu-bind=cores $PYNN -u -m spherexpump.nn.train \
  --name $NAME --z0 $Z0 --run $RUN --kind $KIND --steps $STEPS --minutes $MIN --amp fp16 --conv2d 1 $EXTRA
