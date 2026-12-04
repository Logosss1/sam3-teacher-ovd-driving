#!/bin/bash
#SBATCH --job-name=ovd-cpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
source $HOME/ovd-driving/env.sh
export HF_HUB_OFFLINE=1
cd $HOME/ovd-driving
"$@"
