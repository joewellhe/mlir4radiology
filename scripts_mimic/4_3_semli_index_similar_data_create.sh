#!/bin/bash

#SBATCH --job-name=semli_index_similar_create_mimic
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=./logs/semli_index_similar_create_mimic_%j.log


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

dataset="mimic_cxr"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
base_dir="${data_root}/mimic-cxr/files"
annotation="${data_root}/mimic-cxr/mimic_annotation_all.json"
test_image="./test_case/CXR49_IM-2110"

version="semli"
save_base="./save/$dataset/$version"
checkpoint="$save_base/checkpoints/semli_model.pth"
savepath="$save_base/index"

# simlar_case_creat   -> similar_cases.json (train + val, used by step 5)
# create_test_similar -> test_similar_cases.json (test, used by step 6)
for mode in simlar_case_creat create_test_similar; do
    python -u model/two_stage_retrieval.py \
        --checkpoint ${checkpoint} \
        --annotation_file ${annotation} \
        --data_base_dir ${base_dir} \
        --test_image ${test_image} \
        --save_path ${savepath} \
        --mode ${mode} || exit 1
done
