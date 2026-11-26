# Sourced by the GPU job scripts: torch 2.8 (NERSC module) + cupy + almond in $PROJ_DIR/envs/spxnn.
export CODE=${CODE:-$PROJ_DIR/SphereXPump}
export PYNN=$PROJ_DIR/envs/spxnn/bin/python
export MPICH_GPU_SUPPORT_ENABLED=0
export OMP_NUM_THREADS=8
export CUPY_CACHE_DIR=$PSCRATCH/cupy_cache
cd $CODE
