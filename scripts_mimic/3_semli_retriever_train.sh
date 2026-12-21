#!/bin/bash

#SBATCH --job-name=semli_retriever_train_mimic
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=./logs/semli_retriever_train_mimic_%j.log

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
echo "run retriever training"

dataset="mimic_cxr"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
base_dir="${data_root}/mimic-cxr/files"
annotation="${data_root}/mimic-cxr/mimic_annotation_all.json"
version="semli"
savepath="./save/$dataset/$version"
# 0: train the retriever from scratch on the R2GenGPT backbone
# 1: continue from the retriever trained so far (semli_retriever.pth)
continue_train=0
if [ "$continue_train" -eq 1 ]; then
    delta_file="$savepath/checkpoints/semli_retriever.pth"
else
    delta_file="$savepath/checkpoints/deep_checkpoint_step42310.pth"
fi


python -u train.py \
    --retrieval_only True \
    --dataset ${dataset} \
    --annotation ${annotation} \
    --base_dir ${base_dir} \
    --delta_file ${delta_file} \
    --continue_train ${continue_train} \
    --batch_size 128 \
    --val_batch_size 32 \
    --freeze_vm False \
    --vis_use_lora False \
    --savedmodel_path ${savepath} \
    --max_length 60 \
    --min_new_tokens 40 \
    --max_new_tokens 100 \
    --repetition_penalty 2.0 \
    --length_penalty 2.0 \
    --num_workers 8 \
    --devices 1 \
    --max_epochs 8 \
    --limit_val_batches 1.0 \
    --val_check_interval 1.0 \
    --num_sanity_val_steps 2 \
    --learning_rate 5e-4 \
    2>&1 |tee -a ${savepath}/log.txt
