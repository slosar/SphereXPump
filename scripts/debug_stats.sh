#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 1 -t 00:20:00
#SBATCH -J spx_dbgst -o logs/%x-%j.out
set -e
source scripts/env.sh
spx stats --version ${V:-dbg} --nproc 32
