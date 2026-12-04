# Environment used on the Slurm cluster; adapt the module and environment names to your machine.
module load anaconda3/2024.10
source activate ovd
export HF_HOME=/scratch/$USER/ovd/hf MPLBACKEND=Agg
