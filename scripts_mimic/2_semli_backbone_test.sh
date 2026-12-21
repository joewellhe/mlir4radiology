#!/bin/bash

#SBATCH --job-name=semli_backbone_test_mimic
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=./logs/semli_backbone_test_mimic_%j.log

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
echo "run backbone test"

dataset="mimic_cxr"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
base_dir="${data_root}/mimic-cxr/files"
annotation="${data_root}/mimic-cxr/mimic_annotation_all.json"


version="semli"
savepath="./save/$dataset/$version"
# MIMIC-CXR uses the pretrained R2GenGPT deep-alignment backbone directly (no step 1)
delta_file="$savepath/checkpoints/deep_checkpoint_step42310.pth"
# Keep backbone results apart from the RAG results that step 6 writes to $savepath/result
backbone_result="$savepath/backbone_result"

set -o pipefail

python -u train.py \
    --test \
    --dataset ${dataset} \
    --annotation ${annotation} \
    --delta_file ${delta_file} \
    --base_dir ${base_dir} \
    --test_batch_size 16 \
    --max_length 100 \
    --min_new_tokens 80 \
    --max_new_tokens 120 \
    --repetition_penalty 2.0 \
    --length_penalty 2 \
    --freeze_vm False \
    --vis_use_lora False \
    --savedmodel_path ${backbone_result} \
    --num_workers 6 \
    --devices 1 \
    2>&1 |tee -a ${savepath}/log.txt || exit 1

# train.py writes to <savedmodel_path>/result; move the files up into backbone_result/
mv -f ${backbone_result}/result/* ${backbone_result}/ && rmdir ${backbone_result}/result

