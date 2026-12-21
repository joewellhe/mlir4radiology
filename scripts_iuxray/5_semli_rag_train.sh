#!/bin/bash

#SBATCH --job-name=semli_rag_train_iu
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=5:00:00
#SBATCH --output=./logs/semli_rag_train_iu_%j.log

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
echo "run RAG training"

dataset="iu_xray"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
annotation="${data_root}/iu_xray/annotation.json"
base_dir="${data_root}/iu_xray/images"
version="semli"
savepath="./save/$dataset/$version"
delta_file="$savepath/checkpoints/semli_model.pth"
similar_cases_file="$savepath/index/similar_cases.json"

python -u train.py \
    --dataset ${dataset} \
    --similar_cases_file ${similar_cases_file} \
    --RAG_prompt True \
    --delta_file ${delta_file} \
    --annotation ${annotation} \
    --base_dir ${base_dir} \
    --batch_size 6 \
    --val_batch_size 8 \
    --freeze_vm False \
    --vis_use_lora False \
    --savedmodel_path ${savepath} \
    --max_length 120 \
    --min_new_tokens 40 \
    --max_new_tokens 100 \
    --repetition_penalty 2.0 \
    --learning_rate 5e-4 \
    --length_penalty 2 \
    --num_workers 5 \
    --devices 1 \
    --max_epochs 8 \
    --limit_val_batches 1.0 \
    --val_check_interval 1.0 \
    --num_sanity_val_steps 0 \
    2>&1 |tee -a ${savepath}/log.txt
