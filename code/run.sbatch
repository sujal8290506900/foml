#!/bin/bash
#SBATCH --job-name=ssl-vs-sup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00              # the job stops itself after this; just submit again to continue
#SBATCH --output=logs/%x_%j.out
##SBATCH --partition=YOUR_PARTITION  # remove one '#' and fill in if your cluster needs a partition

# Usage (from this folder):   mkdir -p logs && sbatch run.sbatch
#   watch the log:            tail -f logs/ssl-vs-sup_<jobid>.out
#   check your jobs:          squeue -u $USER
#   stop it early:            scancel <jobid>
# Everything is saved as it finishes (outputs/), so a stopped or timed-out job resumes where it left off.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# ---- activate your environment (edit one of these) ----
# source ~/venvs/ml/bin/activate
# conda activate ml

export DATA_DIR=${DATA_DIR:-./data}      # CIFAR-10 is downloaded here on the first run
export OUT_DIR=${OUT_DIR:-./outputs}

nvidia-smi --query-gpu=name,memory.total --format=csv
python -u run_all.py
