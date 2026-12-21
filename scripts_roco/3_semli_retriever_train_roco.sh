#!/bin/bash

#SBATCH --job-name=semli_retriever_train_roco
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=45G
#SBATCH --time=12:00:00
#SBATCH --output=./logs/semli_retriever_train_roco_%j.log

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

dataset="roco"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
base_dir="${data_root}/rocov2"
annotation="${data_root}/rocov2/annotation.json"


version="semli"
savepath="./save/$dataset/$version"
delta_file="$savepath/checkpoints/semli_model.pth"

python -u train.py \
    --retrieval_only True \
    --dataset ${dataset} \
    --annotation ${annotation} \
    --base_dir ${base_dir} \
    --delta_file ${delta_file} \
    --batch_size 1 \
    --val_batch_size 16 \
    --freeze_vm False \
    --vis_use_lora False \
    --savedmodel_path ${savepath} \
    --max_length 60 \
    --min_new_tokens 40 \
    --max_new_tokens 100 \
    --repetition_penalty 2.0 \
    --length_penalty 2.0 \
    --num_workers 6 \
    --devices 1 \
    --max_epochs 20 \
    --limit_train_batches 0.4 \
    --limit_val_batches 1.0 \
    --val_check_interval 1.0 \
    --num_sanity_val_steps 0 \
    --learning_rate 2e-4 \
    2>&1 |tee -a ${savepath}/log.txt
