# Sourced by the job scripts. Python environment of the parent project (read-only use):
# numpy, scipy, healpy, fitsio, astropy, h5py, matplotlib.
export CODE=${CODE:-$PROJ_DIR/SphereXPump}
export PY=$PROJ_DIR/envs/tomoilc/bin/python
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=$PROJ_DIR/mpl
cd $CODE
spx() { $PY -u -m spherexpump.cli "$@"; }
