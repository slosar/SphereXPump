#!/bin/bash
#SBATCH -A m4895 -C cpu -q debug -N 4 -t 00:30:00
#SBATCH -J spx_slice -o logs/%x-%j.out
# NAME supplies the maps, WINDOWS_DIR the xkernel tracer slices.
# MAPS is a comma-separated list of run directories with maps on the full block set.
set -eu
source scripts/env.sh
export OMP_NUM_THREADS=16
# One process per sample. Each step reads its maps and slices only once.
pids=()
fail=0
for ((i=-1; i<${REGIONS:-32}; ++i)); do
    srun --exact -N 1 -n 1 -c 32 --cpu-bind=cores "$PY" -u -m spherexpump.nn.slice_bands \
        --name "${NAME:?}" --maps "${MAPS:?}" --windows "${WINDOWS_DIR:?}" --out "${BANDS_OUT:?}" \
        --delete "$i" --regions "${REGIONS:-32}" ${AREA_OPT:-} > "logs/slice-${SLURM_JOB_ID}_${i}.out" 2>&1 &
    pids+=($!)
    if (( ${#pids[@]} == 8 * SLURM_JOB_NUM_NODES )); then
        for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
        (( fail == 0 )) || exit 1
        pids=()
    fi
done
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
