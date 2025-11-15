#!/bin/bash
#SBATCH -ptest
#SBATCH -N3
#SBATCH -n24
module load mpi
export MPIP="-y -l"
export LD_PRELOAD=/opt/mpiP/lib/libmpiP.so
mpirun ./hw1_versions/hw1_time 400009 /home/pp23/share/hw1/testcases/40.in ./outputs/40.out 