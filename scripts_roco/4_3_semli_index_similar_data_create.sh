#!/bin/bash

#SBATCH --job-name=semli_index_similar_create_roco
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=./logs/semli_index_similar_create_roco_%j.log


echo "=========================================="
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "=========================================="

echo "load module"
module load GCC/11.3.0 OpenMPI/4.1.4 Python/3.10.4
echo "activate python"
source ~/henv/bin/activate
echo "show GPU"
nvidia-smi
echo "create similar cases"

dataset="roco"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
base_dir="${data_root}/rocov2"
annotation="${data_root}/rocov2/annotation.json"
test_image="./test_case/ROCOv2_2023_test_004699"

version="semli"
save_base="./save/$dataset/$version"
checkpoint="$save_base/checkpoints/semli_model.pth"
savepath="$save_base/index"


# parser.add_argument("--mode", type=str, default="build", choices=["build", "test", "simlar_case_creat", "create_test_similar"])
python -u model/two_stage_retrieval.py \
    --checkpoint ${checkpoint} \
    --annotation_file ${annotation} \
    --data_base_dir ${base_dir} \
    --test_image  ${test_image}\
    --save_path ${savepath} \
    --mode "create_test_similar" \

# --mode "create_test_similar" \
