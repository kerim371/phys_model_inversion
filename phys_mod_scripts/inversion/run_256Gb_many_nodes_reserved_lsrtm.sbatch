#!/bin/bash

#SBATCH --account=2412-026-001
#SBATCH --reservation=2412-026
#SBATCH --partition=ds
#SBATCH --nodes=10
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=28
#SBATCH --mem-per-cpu=8G
#SBATCH --time="30-00"

cd /home/st134004/kerim/logs/

julia /home/st134004/kerim/work/phys_model_inversion/inversion/lsrtm_bregman.jl
