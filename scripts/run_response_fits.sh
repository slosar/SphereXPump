#!/bin/bash
# Gaussian response fits of one set of band powers, one process per map.
#   scripts/run_response_fits.sh BANDS_DIR COV_DIR COV_PREFIX OUT_DIR "TAGS" [options of select_gaussian_response.py]
# e.g. scripts/run_response_fits.sh $R/bands_prod $R/cov modelcov $R/noprior "z0100 z0200" --no-response-prior
set -eu
bands=$1; cov=$2; prefix=$3; out=$4; tags=$5; shift 5
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
for t in $tags; do
    python select_gaussian_response.py "$bands" "$cov/${prefix}_$t.npz" "$out/$t.json" "$@" > "$out/$t.log" 2>&1 &
done
wait
