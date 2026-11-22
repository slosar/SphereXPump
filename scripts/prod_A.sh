#!/bin/bash
#SBATCH -A m4895 -C cpu -q regular -N 1 -t 01:00:00
#SBATCH -J spx_A -o logs/%x-%j.out
# Production, part A (one node): layout + sweep list + DESI table, and the coverage maps from
# the 20 random files, run concurrently.
set -e
source scripts/env.sh
V=${V:-v1}
mkdir -p $PSCRATCH/spherex_ls/$V/work
git -C $CODE describe --always --dirty > $PSCRATCH/spherex_ls/$V/work/git_version.txt
spx prep --version $V &> logs/A_prep_$SLURM_JOB_ID.log &
P1=$!
spx randoms --version $V --nproc 96 &> logs/A_randoms_$SLURM_JOB_ID.log &
P2=$!
wait $P1; wait $P2
tail -n 3 logs/A_prep_$SLURM_JOB_ID.log logs/A_randoms_$SLURM_JOB_ID.log
