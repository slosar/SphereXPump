#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 1 -t 00:30:00
#SBATCH -J spx_dbg -o logs/%x-%j.out
# Timing run on 5 sweep files around (RA 180-190, Dec 25-35): both regions and their boundary.
set -e
source scripts/env.sh
V=dbg
mkdir -p $PSCRATCH/spherex_ls/$V/work
git -C $CODE describe --always --dirty > $PSCRATCH/spherex_ls/$V/work/git_version.txt || true
spx prep --version $V
spx sweeps --version $V --nproc 5 --sids 237,249,1354,1355,1377
spx randoms --version $V --nproc 64 --nrand 1
spx resolve --version $V
spx tiles --version $V --nproc 32
spx index --version $V --nproc 32
