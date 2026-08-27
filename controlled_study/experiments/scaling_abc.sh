#!/bin/bash

#PBS -N abc_scaling
#PBS -l select=1:ncpus=10:mem=16gb
#PBS -l walltime=00:20:00
#PBS -j oe

cd "$PBS_O_WORKDIR"

source ~/miniforge3/etc/profile.d/conda.sh
conda activate abc-thesis

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "Host: $(hostname)"
echo "Python: $(which python)"
date

python abc_posterior_crossover_v3.py \
  --models BILINEAR \
  --T 2000 \
  --n-abc 500 \
  --accept-frac 0.02 \
  --d-obs 10 \
  --n-jobs 10 \
  --result-dir hpc_scaling_v3

date
