#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 1 -t 00:25:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnpe -o logs/%x-%j.out
# Production runs on train and validation (no test area): band correlations with the own target, and the leak
# into every other window of the set (not only the ones in the penalty). One GPU per window, four at a time.
#   WINDOWS="0.5 1.1 1.5" RUNS=lam0_s0,lam3_s0 sbatch --export=ALL scripts/nn_prod_eval.sh
#   NAME=prodw ALLW="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.2 1.4 1.6 1.8" RUNS=lam0ft_s0,lam3ft_s0 \
#     sbatch -N 4 --export=ALL scripts/nn_prod_eval.sh                    # the final set: ten narrow and four wide windows
# Output: <set>/runs/bandeval_<ztag>_prod.json and the log lines.
source scripts/nn_env.sh
NAME=${NAME:-prod}; RUNS=${RUNS:-lam0_s0,lam3_s0}
ALL=${ALLW:-"0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5"}        # all windows of the set
NGPU=$((4 * SLURM_JOB_NUM_NODES)); k=0
for z in ${WINDOWS:-$ALL}; do
  OFF=$(python3 -c "print(','.join('z%04d' % round(1000 * float(x)) for x in '$ALL'.split() if abs(float(x) - float('$z')) > 1e-6))")
  srun --exact -n 1 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.bandeval --name $NAME --z0 $z --runs $RUNS --tag "${TAG:-_prod}" --off $OFF \
    > logs/spx_nnpe-${SLURM_JOB_ID}_z$z.out 2>&1 &
  k=$((k + 1)); [ $((k % NGPU)) = 0 ] && wait
done
wait
grep -h "lmax\|penalty" logs/spx_nnpe-${SLURM_JOB_ID}_z*.out
