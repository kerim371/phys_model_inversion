#!/bin/bash

#SBATCH --account=2412-026-001
#SBATCH --partition=ds
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=6
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time="30-00"

cd /home/st134004/kerim/logs/

julia /home/st134004/kerim/work/phys_model_inversion/inversion/fwi_spg.jl
