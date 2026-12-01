#!/bin/bash
#SBATCH -A m4895_g -C gpu -q debug -N 4 -t 00:30:00
#SBATCH --ntasks-per-node=4 --gpus-per-task=1 -c 32
#SBATCH -J spx_nnxk -o logs/%x-%j.out
# Response of the maps on the coarse window grid shared by all DESI tracers, and the tracers against each other
# (spherexpump/nn/xkernel.py), train and validation areas. One GPU per window.
#   NAME=prodw WINDOWS="0.1 0.2 ... 1.8" sbatch --export=ALL scripts/nn_xkernel.sh        # -N = windows / 4
#   NAME=prodh ZMAX=3.5 OUT=xkern35 WINDOWS="..." sbatch ...     # quasar windows to z = 3.4 (default grid: to 2.9); own OUT, the window maps are made again
# Output: <set>/runs/xkern/xkernel_<ztag>.npz and the small xkernel_fit_<ztag>.npz for the plots.
source scripts/nn_env.sh
NAME=${NAME:-prodw}; RUNS=${RUNS:-lam0ft_s0,lam3ft_s0}; OUT=${OUT:-xkern}
NGPU=$((4 * SLURM_JOB_NUM_NODES)); k=0
[ -e $PSCRATCH/spherex_ls/nn/$NAME/runs/$OUT/windows_QSO.npz ] || \
  srun --exact -N 1 -n 1 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.xkernel --name $NAME --prep 1 --sigw ${SIGW:-0.05} --zmax ${ZMAX:-3.0} --out $OUT --nproc 24 \
    > logs/spx_nnxk-${SLURM_JOB_ID}_prep.out 2>&1 || exit 1
for z in ${WINDOWS:?}; do
  srun --exact -n 1 --gpus-per-task=1 -c 32 $PYNN -u -m spherexpump.nn.xkernel --name $NAME --z0 $z --runs $RUNS \
    --sigw ${SIGW:-0.05} --zmax ${ZMAX:-3.0} --splits ${SPLITS:-train,val} --out $OUT > logs/spx_nnxk-${SLURM_JOB_ID}_z${z}.out 2>&1 &
  k=$((k + 1)); [ $((k % NGPU)) = 0 ] && wait
done
wait
fail=0
for z in $WINDOWS; do
  $PYNN -m spherexpump.nn.xkernel --name $NAME --z0 $z --fit $PSCRATCH/spherex_ls/nn/$NAME/runs/$OUT || fail=1
done
grep -L "wrote" logs/spx_nnxk-${SLURM_JOB_ID}_z*.out
exit $fail
