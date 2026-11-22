#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 1 -t 00:30:00
#SBATCH -J spx_dbg2 -o logs/%x-%j.out
# Second debug run on version dbg: faster randoms reader (2 files), rebuilt tiles, checks, stats.
set -e
source scripts/env.sh
V=dbg
git -C $CODE describe --always --dirty > $PSCRATCH/spherex_ls/$V/work/git_version.txt || true
spx randoms --version $V --nproc 64 --nrand 2
spx resolve --version $V
rm -rf $PSCRATCH/spherex_ls/$V/tiles
spx tiles --version $V --nproc 32
spx index --version $V --nproc 32
spx checks --version $V --nproc 24
spx stats --version $V --nproc 32
