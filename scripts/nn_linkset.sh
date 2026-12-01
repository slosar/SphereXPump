#!/bin/bash
# A set made by nn-targets with --base OLD has its own blocks.npz and targets. This gives it the spectra cache of
# OLD and, for the listed windows, the targets and the final runs of OLD, as symbolic links (do not delete OLD while
# the new set is in use). It stops if the blocks, cells or split of the two sets differ. Login node, seconds.
#   scripts/nn_linkset.sh prodh prod "0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0"
NEW=${1:?}; OLD=${2:?}; WIN=${3:-}; RUNS=${RUNS:-"lam0ft_s0 lam3ft_s0"}
R=$PSCRATCH/spherex_ls/nn
python3 - <<PY || exit 1
import numpy as np
a, b = np.load("$R/$NEW/blocks.npz"), np.load("$R/$OLD/blocks.npz")
for k in ("b", "ring", "cell", "split", "tiles", "tile_start", "tile_nb", "cls"):
    assert a[k].shape == b[k].shape and (a[k] == b[k]).all(), k
print("blocks of $NEW and $OLD are identical:", len(a["b"]))
PY
cd $R/$NEW || exit 1
for f in aux spec stat bad_blocks.npy bad_mask_nside64.npy baux.npy cache.json rms.npy sigma.npz star_map_nside128.npy stars.npy; do
  [ -e $f ] || ln -s ../$OLD/$f $f
done
mkdir -p runs
for z in $WIN; do
  t=$(printf "z%04d" $(python3 -c "print(round(1000 * float('$z')))"))
  [ -e target_$t.npz ] || ln -s ../$OLD/target_$t.npz target_$t.npz
  for r in $RUNS; do [ -e runs/${t}_$r ] || ln -s ../../$OLD/runs/${t}_$r runs/${t}_$r; done
done
ls -la . runs | cut -c1-140
