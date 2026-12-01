#!/bin/bash
#SBATCH -A m4895_g -C gpu -q regular -N 24 -t 01:58:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnp -o logs/%x-%j.out
# Production runs of windows side by side, NPER nodes per window. Per window, one after the other (STAGES):
#   lam0    <ztag>_lam0_s<seed>        fiducial network, no penalty, STEPS steps from a random start
#   lam0ft  <ztag>_lam0ft_s<seed>      the same network continued without penalty: FT steps at LR_FT from the kept
#                                      parameters of lam0 (the run still improves at step 300; this is the map
#                                      without penalty and the like-for-like reference of the next one)
#   lam3ft  <ztag>_lam<LAM>ft_s<seed>  continued in the same way with the off-window penalty (a penalised run from
#                                      a random start does not converge in 300 steps at high redshift)
# Refinement (2026-12-01, the runs had not converged): two further stages, each FT2 steps at LR_FT from the kept
# parameters of the finished run of the same kind, so that the two maps of a window keep equal numbers of steps:
#   lam0ft2  <ztag>_lam0ft2_s<seed>      from lam0ft, no penalty
#   lam3ft2  <ztag>_lam<LAM>ft2_s<seed>  from lam<LAM>ft, with the penalty
#   for z in 0.1 ... 1.0; do STAGES="lam0ft2 lam3ft2" WINDOWS=$z sbatch -N 8 -t 01:58:00 --export=ALL scripts/nn_prod.sh; done
# The off windows of a window are the other windows of the set at least DZMIN away in redshift.
#   WINDOWS="0.1 0.2 0.3" sbatch --export=ALL scripts/nn_prod.sh              # -N = NPER x number of windows
#   STAGES=lam0ft WINDOWS="0.2 0.4 0.5" sbatch -t 00:30:00 --export=ALL scripts/nn_prod.sh     # one stage only
# The wide windows above z = 1 (set prodw, sigma_z = 0.15 (1 + z0); off windows: those at least 2 sigma_z away):
#   NAME=prodw ALLW="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.2 1.4 1.6 1.8" DZMIN=0.7 WINDOWS="1.2 1.4 1.6 1.8" \
#     MIN0=66 MIN1=28 sbatch -N 32 -t 02:20:00 --export=ALL scripts/nn_prod.sh
source scripts/nn_env.sh
NAME=${NAME:-prod}; LAM=${LAM:-3}; SEED=${SEED:-0}; DZMIN=${DZMIN:-0.2}; NPER=${NPER:-8}
STEPS=${STEPS:-300}; MIN0=${MIN0:-56}; FT=${FT:-120}; MIN1=${MIN1:-24}; LR_FT=${LR_FT:-1e-3}
FT2=${FT2:-300}; MIN2=${MIN2:-54}       # refinement stages lam0ft2, lam3ft2
ALL=${ALLW:-"0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5"}        # all windows of the set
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
    for st in ${STAGES:-lam0 lam0ft lam3ft}; do
      case $st in
        lam0)   run --run lam0_s$SEED --steps $STEPS --minutes $MIN0 > ${L}_lam0_s$SEED.out 2>&1 || exit 1;;
        lam0ft) run --run lam0ft_s$SEED --steps $FT --minutes $MIN1 --lr $LR_FT --init lam0_s$SEED > ${L}_lam0ft_s$SEED.out 2>&1 || exit 1;;
        lam3ft) run --run lam${LAM}ft_s$SEED --steps $FT --minutes $MIN1 --lr $LR_FT --off $OFF --lam $LAM --init lam0_s$SEED \
                  > ${L}_lam${LAM}ft_s$SEED.out 2>&1 || exit 1;;
        lam0ft2) run --run lam0ft2_s$SEED --steps $FT2 --minutes $MIN2 --lr $LR_FT --init lam0ft_s$SEED > ${L}_lam0ft2_s$SEED.out 2>&1 || exit 1;;
        lam3ft2) run --run lam${LAM}ft2_s$SEED --steps $FT2 --minutes $MIN2 --lr $LR_FT --off $OFF --lam $LAM --init lam${LAM}ft_s$SEED \
                  > ${L}_lam${LAM}ft2_s$SEED.out 2>&1 || exit 1;;
      esac
    done
  ) &
  pids+=($!); names+=($z)
done
fail=0
for k in "${!pids[@]}"; do
  wait ${pids[$k]} || { echo "window ${names[$k]} FAILED"; fail=1; }
done
grep -h "finished\|val   score" logs/spx_nnp-${SLURM_JOB_ID}_z*.out | cut -c1-200
exit $fail
