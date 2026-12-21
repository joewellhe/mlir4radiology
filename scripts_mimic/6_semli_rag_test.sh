#!/bin/bash

#SBATCH --job-name=semli_rag_test_mimic
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=2:00:00
#SBATCH --output=./logs/semli_rag_test_mimic_%j.log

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
echo "run RAG test"

dataset="mimic_cxr"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
base_dir="${data_root}/mimic-cxr/files"
annotation="${data_root}/mimic-cxr/mimic_annotation_all.json"
version="semli"
savepath="./save/$dataset/$version"
delta_file="$savepath/checkpoints/semli_model.pth"
similar_cases_file="$savepath/index/test_similar_cases.json"

# similar_cases_file="$savepath/index/test_similar_cases.json"

python -u train.py \
    --test \
    --dataset ${dataset} \
    --similar_cases_file ${similar_cases_file} \
    --RAG_prompt True \
    --delta_file ${delta_file} \
    --annotation ${annotation} \
    --base_dir ${base_dir} \
    --batch_size 16 \
    --val_batch_size 8 \
    --savedmodel_path ${savepath} \
    --max_length 100 \
    --min_new_tokens 80 \
    --max_new_tokens 120 \
    --repetition_penalty 2 \
    --length_penalty 2 \
    --num_workers 4 \
    --devices 1 \
    2>&1 |tee -a ${savepath}/log.txt
