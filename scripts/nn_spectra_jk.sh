#!/bin/bash
#SBATCH -A m4895 -C cpu -q regular -N 32 -t 00:55:00
#SBATCH -J spx_specjk -o logs/%x-%j.out
# Repeat the production estimator, including template and lensing transfer corrections.
set -eu
source scripts/env.sh
export OMP_NUM_THREADS=128
pids=()
fail=0
for ((i=0; i<SLURM_JOB_NUM_NODES; i++)); do
    srun --exact -N 1 -n 1 -c 256 "$PY" -u -m spherexpump.nn.spectra \
        --name prod --area sky --tag _sky --out "${JK_OUT:?}" --runs lam3ft_s0 \
        --jk-count "$SLURM_JOB_NUM_NODES" --jk-delete "$i" --nsim 200 --cov 0 \
        > "logs/specjk-${SLURM_JOB_ID}_${i}.out" 2>&1 &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
