#!/bin/bash

#SBATCH --job-name=make_rocov2_annotation
#SBATCH --partition=shared-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=./logs/make_rocov2_annotation_%j.log

echo "=========================================="
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "=========================================="

echo "load module"
module load GCC/11.3.0 OpenMPI/4.1.4 Python/3.10.4
echo "activate python"
source ~/henv/bin/activate
echo "build ROCOv2 annotation"

data_root="${DATA_ROOT:-./data}"  # dataset root, see README
python dataset/make_rocov2_annotation.py "${data_root}/rocov2"

echo "completed!"

