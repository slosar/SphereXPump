#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 2 -t 00:12:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnpilot2 -o logs/%x-%j.out
# Pilot of nn_train3.sh: two runs side by side (one node each) on 60 tiles, 6 steps, with --lmax 800 and --nfeat 48.
source scripts/nn_env.sh
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
i=0
for opt in "--nfeat 48 --lmax 800" "--nfeat 32 --lmax 800"; do
  srun --exact -N 1 -n 4 -w ${NODES[$i]} --ntasks-per-node=4 --gpus-per-task=1 -c 32 --cpu-bind=cores $PYNN -u -m spherexpump.nn.train \
    --name lrg --z0 ${Z0:-0.5} --tile-start 1500 --max-tiles 60 --steps 6 --run pilot_y$i --amp fp16 --conv2d 1 \
    --block conv3 --width 32,64,64,64 --stars 0 --outlier 0 $opt > logs/spx_nnpilot2-${SLURM_JOB_ID}_$i.out 2>&1 &
  i=$((i + 1))
done
wait
for f in logs/spx_nnpilot2-${SLURM_JOB_ID}_*.out; do echo "== $f"; grep -vi "warn" $f | tail -14; done
