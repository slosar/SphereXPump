#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 1 -t 00:30:00
#SBATCH -J spx_kappa -o logs/%x-%j.out
# CMB lensing maps for cross-correlation (spherexpump/nn/kappa.py): ACT DR6 and Planck PR4 data, masks and simulation
# pairs in one form under $PSCRATCH/spherex_ls/kappa/, then the check of the chain on one map (training and
# validation areas only). Simulation pairs that exist are not made again.
#   sbatch --export=ALL scripts/nn_kappa.sh                   # WHAT=prep or WHAT=check for one part only
set -e
source scripts/env.sh
WHAT=${WHAT:-"prep check"}
if [[ $WHAT == *prep* ]]; then
  export OMP_NUM_THREADS=1        # forked workers hang in OpenMP regions (rotate_alm) if the parent has used threads
  $PY -u -m spherexpump.nn.kappa prep --source act_dr6 --nsim ${NSIM_ACT:-400} --nproc 48 > logs/spx_kappa-${SLURM_JOB_ID}_act.out 2>&1 &
  $PY -u -m spherexpump.nn.kappa prep --source planck_pr4 --nsim ${NSIM_PR4:-480} --nproc 72 > logs/spx_kappa-${SLURM_JOB_ID}_pr4.out 2>&1 &
  wait
  tail -n 2 logs/spx_kappa-${SLURM_JOB_ID}_act.out logs/spx_kappa-${SLURM_JOB_ID}_pr4.out
fi
if [[ $WHAT == *check* ]]; then
  export OMP_NUM_THREADS=128
  $PY -u -m spherexpump.nn.kappa check --name ${NAME:-prodw} --z0 ${Z0:-0.5} --run ${RUN:-lam3ft_s0} --nsim ${NSIM:-20}
fi
