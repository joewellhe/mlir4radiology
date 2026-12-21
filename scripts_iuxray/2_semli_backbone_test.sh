#!/bin/bash

#SBATCH --job-name=semli_backbone_test_iu
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=1:00:00
#SBATCH --output=./logs/semli_backbone_test_iu_%j.log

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

dataset="iu_xray"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
annotation="${data_root}/iu_xray/annotation.json"
base_dir="${data_root}/iu_xray/images"

version="semli"
savepath="./save/$dataset/$version"
delta_file="$savepath/checkpoints/semli_model.pth"
# Keep backbone results apart from the RAG results that step 6 writes to $savepath/result
backbone_result="$savepath/backbone_result"

set -o pipefail

python -u train.py \
    --test \
    --dataset ${dataset} \
    --annotation ${annotation} \
    --delta_file ${delta_file} \
    --base_dir ${base_dir} \
    --batch_size 8 \
    --val_batch_size 12 \
    --freeze_vm False \
    --vis_use_lora False \
    --savedmodel_path ${backbone_result} \
    --max_length 60 \
    --min_new_tokens 40 \
    --max_new_tokens 100 \
    --repetition_penalty 2.0 \
    --length_penalty 2.0 \
    --num_workers 2 \
    --devices 1 \
    --max_epochs 15 \
    --limit_val_batches 1.0 \
    --val_check_interval 1.0 \
    --num_sanity_val_steps 2 \
    2>&1 |tee -a ${savepath}/log.txt || exit 1

# train.py writes to <savedmodel_path>/result; move the files up into backbone_result/
mv -f ${backbone_result}/result/* ${backbone_result}/ && rmdir ${backbone_result}/result
