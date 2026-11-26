#!/bin/bash
#SBATCH -A m4895_g -C gpu -q regular -N 24 -t 01:35:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnp -o logs/%x-%j.out
# Production runs of windows side by side, NPER nodes per window. Per window, one after the other:
#   <ztag>_lam0_s<seed>        fiducial network, no penalty, STEPS steps
#   <ztag>_lam<LAM>ft_s<seed>  the same network continued with the off-window penalty: FT steps at LR_FT from the
#                              kept parameters of the first run (a penalised run from a random start does not
#                              converge in 300 steps at high redshift; NN_TODO.md, 2026-11-26)
# The off windows of a window are the other windows of the set at least DZMIN away in redshift.
#   WINDOWS="0.1 0.2 0.3" sbatch --export=ALL scripts/nn_prod.sh              # -N = NPER x number of windows
#   SKIP0=1 WINDOWS="0.5" sbatch -N 8 -t 00:30:00 -q debug --export=ALL scripts/nn_prod.sh    # only the second run
source scripts/nn_env.sh
NAME=${NAME:-prod}; LAM=${LAM:-3}; SEED=${SEED:-0}; DZMIN=${DZMIN:-0.2}; NPER=${NPER:-8}
STEPS=${STEPS:-300}; MIN0=${MIN0:-56}; FT=${FT:-120}; MIN1=${MIN1:-24}; LR_FT=${LR_FT:-1e-3}
ALL="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5"
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
pids=(); names=()
for z in ${WINDOWS:?}; do
  W=$(IFS=,; echo "${NODES[*]:$((${#pids[@]} * NPER)):$NPER}")
  OFF=$($PYNN -c "
z, dz = float('$z'), float('$DZMIN')
print(','.join('z%04d' % round(1000 * float(x)) for x in '$ALL'.split() if abs(float(x) - z) > dz - 1e-9))")
  echo "window $z on $W, off windows $OFF"
  (
    run() {
      srun --exact -N $NPER -n $((4 * NPER)) -w $W --ntasks-per-node=4 --gpus-per-task=1 -c 32 --cpu-bind=cores \
        $PYNN -u -m spherexpump.nn.train --name $NAME --z0 $z --kind cnn --seed $SEED "$@"
    }
    L=logs/spx_nnp-${SLURM_JOB_ID}_z${z}
    if [ -z "$SKIP0" ]; then
      run --run lam0_s$SEED --steps $STEPS --minutes $MIN0 > ${L}_lam0_s$SEED.out 2>&1 || exit 1
    fi
    run --run lam${LAM}ft_s$SEED --steps $FT --minutes $MIN1 --lr $LR_FT --off $OFF --lam $LAM --init lam0_s$SEED > ${L}_lam${LAM}ft_s$SEED.out 2>&1
  ) &
  pids+=($!); names+=($z)
done
fail=0
for k in "${!pids[@]}"; do
  wait ${pids[$k]} || { echo "window ${names[$k]} FAILED"; fail=1; }
done
grep -h "finished\|val   score" logs/spx_nnp-${SLURM_JOB_ID}_z*.out | cut -c1-200
exit $fail
