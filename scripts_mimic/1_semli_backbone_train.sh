#!/bin/bash

#SBATCH --job-name=semli_backbone_train_mimic
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=./logs/semli_backbone_train_mimic_%j.log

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
echo "run backbone training"

dataset="mimic_cxr"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
base_dir="${data_root}/mimic-cxr/files"
annotation="${data_root}/mimic-cxr/mimic_annotation_all.json"


version="semli"
savepath="./save/$dataset/$version"
delta_file="$savepath/checkpoints/deep_checkpoint_step42310.pth"


python -u train.py \
    --dataset ${dataset} \
    --annotation ${annotation} \
    --base_dir ${base_dir} \
    --delta_file ${delta_file} \
    --batch_size 6 \
    --val_batch_size 12 \
    --freeze_vm False \
    --vis_use_lora False \
    --savedmodel_path ${savepath} \
    --max_length 100 \
    --min_new_tokens 80 \
    --max_new_tokens 120 \
    --repetition_penalty 2.0 \
    --length_penalty 2.0 \
    --num_workers 4 \
    --devices 1 \
    --max_epochs 1 \
    --limit_val_batches 1.0 \
    --val_check_interval 5000 \
    --num_sanity_val_steps 2 \
    2>&1 |tee -a ${savepath}/log.txt
