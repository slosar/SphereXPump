#!/bin/bash
#SBATCH -A m4895_g -C gpu -q regular -N 24 -t 00:55:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nn3 -o logs/%x-%j.out
# Several training runs side by side in one job, 8 GPU nodes (32 ranks) each: the seeds of one configuration.
#   RUN=wc_f48 Z0=0.5 SEEDS="0 1 2" EXTRA="--block conv3 --nfeat 48 --width 32,64,64,64 --stars 0 --outlier 0" \
#     sbatch -N 24 --export=ALL scripts/nn_train3.sh
# Run names are <RUN>_s<seed>; one log per run in logs/spx_nn3-<job>_<ztag>_<run>.out. NPER nodes per run.
source scripts/nn_env.sh
NAME=${NAME:-lrg}; Z0=${Z0:-0.5}; RUN=${RUN:?}; STEPS=${STEPS:-300}; MIN=${MIN:-52}; SEEDS=${SEEDS:-"0 1 2"}; NPER=${NPER:-8}
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
i=0
for s in $SEEDS; do
  W=$(IFS=,; echo "${NODES[*]:$((i * NPER)):$NPER}")
  echo "seed $s on $W"
  srun --exact -N $NPER -n $((4 * NPER)) -w $W --ntasks-per-node=4 --gpus-per-task=1 -c 32 --cpu-bind=cores $PYNN -u -m spherexpump.nn.train \
    --name $NAME --z0 $Z0 --run ${RUN}_s$s --kind cnn --steps $STEPS --minutes $MIN --amp fp16 --conv2d 1 --seed $s $EXTRA \
    > logs/spx_nn3-${SLURM_JOB_ID}_z${Z0}_${RUN}_s$s.out 2>&1 &
  pids[$i]=$!
  i=$((i + 1))
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done          # the job fails if any seed fails
grep -h "finished\|val   score" logs/spx_nn3-${SLURM_JOB_ID}_z${Z0}_${RUN}_s*.out
exit $fail
