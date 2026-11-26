#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 1 -t 00:20:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnpilot -o logs/%x-%j.out
# Pilot: options and throughput on a subset of tiles, one GPU, a few steps.
source scripts/nn_env.sh
NAME=${NAME:-lrg}; Z0=${Z0:-0.5}
S="srun -n 1 --gpus-per-task=1 -c 32 --cpu-bind=cores $PYNN -u -m spherexpump.nn.train --name $NAME --z0 $Z0 --tile-start 1500"
for opt in "" "--block conv3" "--stars 0 --fscale 1" "--nfeat 32 --width 32,64,64,64"; do
  echo "=== $opt"
  $S --max-tiles 60 --steps 8 --run pilot_x --amp fp16 --conv2d 1 $opt 2>&1 | grep -vi "warn"
done
