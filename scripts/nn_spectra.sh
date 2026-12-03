#!/bin/bash
#SBATCH -A m4895 -C cpu -q regular -N 1 -t 02:00:00
#SBATCH -J spx_spec -o logs/%x-%j.out
# Auto- and cross-spectra of the production maps and their cross-spectra with ACT DR6 and Planck PR4 lensing, with
# NaMaster and deprojection of the systematics templates (spherexpump/nn/spectra.py); training and validation areas.
#   sbatch --export=ALL scripts/nn_spectra.sh
#   Z0=0.3,0.5 NSIM=2 TAG=_test sbatch -q debug -t 00:30:00 --export=ALL scripts/nn_spectra.sh     # short test
#   for A in train test all; do NAME=prod AREA=$A TAG=_$A NSIM=200 sbatch -q debug -t 00:30:00 --export=ALL scripts/nn_spectra.sh; done
#   NAME=prod AREA=sky TAG=_sky NSIM=200 sbatch -q debug -t 00:30:00 --export=ALL scripts/nn_spectra.sh     # whole-sky maps of nn_sky.sh
#   NAME=prod AREA=all TAG=_all_tgt NSIM=2 EXTRA="--target 1" sbatch -q debug -t 00:30:00 --export=ALL scripts/nn_spectra.sh   # with the DESI targets as fields
#   for S in prod prodh; do ...; NAME=$S AREA=sky TAG=_sky RUNS=lam3ft_s0 EXTRA="--clean-maps 256" sbatch -q debug -t 00:15:00 --export=ALL scripts/nn_spectra.sh; done   # pictures: maps with the templates projected out (Z0=1.5,2.0,2.5 for prodh)
# Output: <set>/runs/spectra/spectra_<set><tag>.npz (small; the fits are made locally, spherexpump/nn/sigma8.py).
source scripts/env.sh
export OMP_NUM_THREADS=${THREADS:-128}
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.nn.spectra --name ${NAME:-prodw} --z0 ${Z0:-0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0} \
  --runs ${RUNS:-lam0ft_s0,lam3ft_s0} --nsim ${NSIM:-100} --area ${AREA:-trainval} --tag "${TAG:-}" \
  --out $PSCRATCH/spherex_ls/nn/${NAME:-prodw}/runs/spectra ${EXTRA:-}
