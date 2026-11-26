#!/bin/bash
# First form of the production jobs, used for the windows 0.5, 1.1, 1.5 and for the fine-tuning test; the production
# runs are now made by scripts/nn_prod.sh (no penalty, then the penalised continuation).
# For every window of the set two runs side by side in one job of 16 GPU nodes, the fiducial
# network without penalty (run <ztag>_lam0_s<seed>) and with the off-window penalty (<ztag>_lam<LAM>_s<seed>).
# The off windows of a window are the other windows of the set at least DZMIN away in redshift.
#   scripts/nn_prod_submit.sh 0.5 1.1 1.5            # from the checkout; default: all fifteen windows
#   PILOT=1 scripts/nn_prod_submit.sh 0.5            # 6 steps on 60 tiles, debug queue, 2 nodes
#   FT=120 scripts/nn_prod_submit.sh 1.1             # only the run with penalty, started from the finished run
#                                                    # lam0_s<seed>: FT steps at LR (default 1e-3), run <ztag>_lam<LAM>ft_s<seed>,
#                                                    # 8 nodes, debug queue (120 steps fit in its 30 minutes)
NAME=${NAME:-prod}; LAM=${LAM:-3}; SEED=${SEED:-0}; DZMIN=${DZMIN:-0.2}
ALL="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5"
for z in ${@:-$ALL}; do
  OFF=$(python3 -c "
z, dz = float('$z'), float('$DZMIN')
print(','.join('z%04d' % round(1000 * float(x)) for x in '$ALL'.split() if abs(float(x) - z) > dz - 1e-9))")
  export NAME Z0=$z R0=lam0_s$SEED X0="--seed $SEED" R1=lam${LAM}_s$SEED X1="--seed $SEED --off $OFF --lam $LAM"
  if [ -n "$FT" ]; then
    unset R1 X1
    R0=lam${LAM}ft${TAG}_s$SEED X0="--seed $SEED --off $OFF --lam $LAM --init lam0_s$SEED --lr ${LR:-1e-3}" STEPS=$FT MIN=${MIN:-26} \
      sbatch --parsable -q ${QOS:-debug} -N 8 -t ${WALL:-00:30:00} --export=ALL scripts/nn_multi.sh
  elif [ -n "$PILOT" ]; then
    R0=pilot_$R0 R1=pilot_$R1 NPER=1 STEPS=6 COMMON="--tile-start 1500 --max-tiles 60" \
      sbatch --parsable -q debug -N 2 -t 00:15:00 --export=ALL scripts/nn_multi.sh
  else
    MIN=${MIN:-78} sbatch --parsable -N 16 -t ${WALL:-01:25:00} --export=ALL scripts/nn_multi.sh
  fi
done
