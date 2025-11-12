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

# ----------------------------
# processes / tasks
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
MASTER_PORT=${MASTER_PORT:-29500}
MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
RANK=${SLURM_PROCID}
WORLD_SIZE=${SLURM_NTASKS}
 
export MASTER_ADDR MASTER_PORT RANK WORLD_SIZE

# ------------------------
# Job time (hh:mm:ss)
# SBATCH --time 
# ------------------------
CFG=./projects/configs/stage1_track_map/base_track_map.py
WORK_DIR=/home/2020010/PARTAGE/OmniNAV/
PY_ARGS="--deterministic"
##SBATCH --mail-type ALL
# User e-mail address


# environments
# ---------------------------------

module load aidl/pytorch/2.0.1-py3.8-cuda11.8
# ---------------------------------
cd /home/2020010/PARTAGE/OmniNAV/
export PYTHONPATH=/home/2020010/PARTAGE/OmniNAV:$PYTHONPATH
# Copy script input data and go to working directory
echo Working directory : $PWD

srun python -W ignore -u ./tools/train.py ${CFG} \
    --launcher="slurm" \
    ${PY_ARGS} --work-dir ${WORK_DIR}  

# Move output data to target directory
mkdir $SLURM_SUBMIT_DIR/$SLURM_JOB_ID
