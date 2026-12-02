#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 1 -t 00:30:00
#SBATCH -J spx_skyprep -o logs/%x-%j.out
# Before scripts/nn_sky.sh: the tiles inside the ACT DR6 or the Planck PR4 lensing mask (UNION=1; masks of
# kappa.py) that have a SPHEREx cube, and the Gaia stellar density on them.
#   NAME=prod sbatch --export=ALL scripts/nn_sky_prep.sh
source scripts/env.sh
srun -N 1 -n 1 -c 256 $PY -u -m spherexpump.nn.sky prep --name ${NAME:-prod} --nproc 100 --union ${UNION:-1}
