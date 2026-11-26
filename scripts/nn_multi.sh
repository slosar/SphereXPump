#!/bin/bash
#SBATCH -A m4895_g -C gpu -q regular -N 24 -t 00:55:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnm -o logs/%x-%j.out
# Training runs with different options side by side in one job, NPER nodes each (R0/X0, R1/X1, ...: run name and
# its own options; COMMON: options of all). The job fails if any run fails.
#   Z0=0.5 COMMON="--block conv3 --nfeat 32 --width 32,64,64,64 --stars 0 --outlier 0 --off z0650_w05,z0700_w05" \
#     R0=wc_pen3_s0 X0="--lam 3" R1=wc_pen10_s0 X1="--lam 10" R2=wc_pen30_s0 X2="--lam 30" sbatch --export=ALL scripts/nn_multi.sh
# Pilot: NPER=1 STEPS=6 COMMON="... --tile-start 1500 --max-tiles 60" sbatch -q debug -N 3 -t 00:12:00 --export=ALL scripts/nn_multi.sh
source scripts/nn_env.sh
NAME=${NAME:-lrg}; Z0=${Z0:-0.5}; STEPS=${STEPS:-300}; MIN=${MIN:-52}; NPER=${NPER:-8}
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
pids=(); names=()
for i in 0 1 2 3 4 5 6 7 8; do
  r=R$i; x=X$i
  [ -z "${!r}" ] && continue
  W=$(IFS=,; echo "${NODES[*]:$((${#pids[@]} * NPER)):$NPER}")
  echo "run ${!r} (${!x}) on $W"
  srun --exact -N $NPER -n $((4 * NPER)) -w $W --ntasks-per-node=4 --gpus-per-task=1 -c 32 --cpu-bind=cores $PYNN -u -m spherexpump.nn.train \
    --name $NAME --z0 $Z0 --run ${!r} --kind cnn --steps $STEPS --minutes $MIN --amp fp16 --conv2d 1 $COMMON ${!x} \
    > logs/spx_nnm-${SLURM_JOB_ID}_z${Z0}_${!r}.out 2>&1 &
  pids+=($!); names+=(${!r})
done
fail=0
for k in "${!pids[@]}"; do
  wait ${pids[$k]} || { echo "run ${names[$k]} FAILED"; fail=1; }
done
grep -h "finished\|val   score" logs/spx_nnm-${SLURM_JOB_ID}_z${Z0}_*.out
exit $fail
