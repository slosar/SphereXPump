#!/bin/bash
#SBATCH -A m4895_g -C gpu -q regular -N 12 -t 00:40:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnpk -o logs/%x-%j.out
# Redshift kernels of the production maps against fine Gaussian slices of three DESI tracers (docs/NN.md), train and
# validation areas. One GPU per (window, tracer): 45 tasks for the fifteen windows, all at once on 12 nodes.
#   sbatch --export=ALL scripts/nn_prod_kernel.sh                 # WINDOWS="0.5 1.1" for a subset (-N = tasks / 4)
# Output: <set>/runs/kern/kernel_<ztag>_<tracer>.npz and the small kernel_fit_<ztag>.npz for the plots.
source scripts/nn_env.sh
NAME=${NAME:-prod}; RUNS=${RUNS:-lam0ft_s0,lam3ft_s0}; OUT=${OUT:-kern}
ALL="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5"
NGPU=$((4 * SLURM_JOB_NUM_NODES)); k=0
for z in ${WINDOWS:-$ALL}; do
  for trz in BGS_BRIGHT:0.0:0.5 LRG:0.4:1.1 ELG_LOPnotqso:0.8:1.6; do
    IFS=: read tr zmin zmax <<< "$trz"
    srun --exact -n 1 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.kernel --name $NAME --z0 $z --runs $RUNS --tracer $tr \
      --zmin $zmin --zmax $zmax --sigw ${SIGW:-0.01} --splits ${SPLITS:-train,val} --out $OUT > logs/spx_nnpk-${SLURM_JOB_ID}_z${z}_$tr.out 2>&1 &
    k=$((k + 1)); [ $((k % NGPU)) = 0 ] && wait
  done
done
wait
fail=0
for z in ${WINDOWS:-$ALL}; do
  $PYNN -m spherexpump.nn.kernel --z0 $z --fit $PSCRATCH/spherex_ls/nn/$NAME/runs/$OUT || fail=1
done
grep -L "wrote" logs/spx_nnpk-${SLURM_JOB_ID}_z*.out
exit $fail
