#!/bin/bash

#SBATCH --job-name=semli_index_test_iu
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=2:00:00
#SBATCH --output=./logs/semli_index_test_iu_%j.log


echo "=========================================="
echo "任务开始时间: $(date)"
echo "运行节点: $(hostname)"
echo "任务ID: $SLURM_JOB_ID"
echo "=========================================="

echo "load module"
module load GCC/11.3.0 OpenMPI/4.1.4 Python/3.10.4
echo "activate python"
source ~/henv/bin/activate
echo "show GPU"
nvidia-smi
echo "run retrieval test"

dataset="iu_xray"
data_root="${DATA_ROOT:-./data}"  # dataset root, see README
annotation="${data_root}/iu_xray/annotation.json"
base_dir="${data_root}/iu_xray/images"
test_image="./test_case/CXR49_IM-2110"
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
    --mode "test" \
