#!/bin/bash

# Slurm submission script, 
# torch job 
# Job name
#SBATCH -J "OmniNAV"

# Batch output file
#SBATCH --output run_OmniNAV.o%J

# Batch error file
#SBATCH --error run_OmniNAV.e%J

# GPUs architecture and number
# ----------------------------
# Partition (submission class)
#SBATCH --partition hpda

# GPUs per compute node
#   8 (maximum) for gpu
#   8 (maximum) for hpda
#SBATCH --gres=gpu:a100:8


module load aidl/pytorch/2.0.1-py3.8-cuda11.8

cd "/home/2020010/PARTAGE/OmniNAV/"
export PYTHONPATH=$(pwd):$PYTHONPATH

echo "Starting visualization..."

srun python -u tools/analysis_tools/visualize/run.py \
    --predroot output/results.pkl \
    --out_folder data/visualize/output \
    --demo_video data/video/test.mp4 \
    --project_to_cam True

