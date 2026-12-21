#!/bin/bash

#SBATCH --job-name=semli_late_validation_mimic
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=2:00:00
#SBATCH --output=./logs/semli_late_validation_mimic_%j.log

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
echo "run post-hoc validation"

dataset="mimic_cxr"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
version="semli"
savepath="./save/$dataset/$version"
checkpoint="$savepath/checkpoints/semli_model.pth"
raw_csv="$savepath/result/test_backbone_result.csv"
rag_csv="$savepath/result/test_semli_result.csv"
gt_csv="$savepath/result/test_refs.csv"
annotation="${data_root}/mimic-cxr/mimic_annotation_all.json"
base_dir="${data_root}/mimic-cxr/files"
output_csv="$savepath/result/merge.csv"

# Candidate captions: backbone (step 2) and RAG (step 6)
cp ${savepath}/backbone_result/test_result.csv ${raw_csv} || exit 1
cp ${savepath}/result/test_result.csv ${rag_csv} || exit 1

python -u model/late_validation.py \
    --checkpoint ${checkpoint} \
    --raw_csv ${raw_csv} \
    --rag_csv ${rag_csv} \
    --gt_csv ${gt_csv} \
    --annotation  ${annotation}\
    --output_csv ${output_csv} \
    --image_root ${base_dir} \
