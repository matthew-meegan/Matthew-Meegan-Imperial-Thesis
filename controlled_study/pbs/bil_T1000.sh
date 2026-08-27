#!/bin/bash

#PBS -N abc_bil_1000
#PBS -l select=1:ncpus=25:mem=24gb
#PBS -l walltime=04:00:00
#PBS -j oe

cd "$PBS_O_WORKDIR"

source ~/miniforge3/etc/profile.d/conda.sh
conda activate abc-thesis

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export MPLBACKEND=Agg

echo "Job: abc_bil_1000"
echo "Host: $(hostname)"
echo "Started: $(date)"
echo "Working directory: $(pwd)"
echo "Python: $(which python)"

python abc_posterior_crossover_v3.py   --models BILINEAR   --T 1000   --n-abc 10000   --accept-frac 0.02   --d-obs 50   --n-jobs 25   --result-dir posterior_full_v3/BILINEAR_T1000

echo "Finished: $(date)"
