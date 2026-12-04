#!/bin/bash
#SBATCH --job-name=ovd
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
source $HOME/ovd-driving/env.sh
export HF_HUB_OFFLINE=1
cd $HOME/ovd-driving
nvidia-smi
"$@"
