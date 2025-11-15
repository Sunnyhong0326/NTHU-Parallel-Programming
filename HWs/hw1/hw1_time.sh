#!/bin/bash
#SBATCH -ptest
#SBATCH -N3
#SBATCH -n12
srun ./hw1_versions/hw1_time 536869888 /home/pp23/share/hw1/testcases/40.in ./outputs/40.out