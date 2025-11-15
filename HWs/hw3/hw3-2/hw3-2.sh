#!/bin/bash
#SBATCH -pprof
#SBATCH -N1
#SBATCH -n1
#srun nvprof --kernels Phase3 --metrics achieved_occupancy,sm_efficiency,shared_load_throughput,shared_store_throughput,gld_throughput,gst_throughput ./hw3-2 ./cases/p13k1 ./outputs/p13k1
# srun nvprof  --kernels Phase3 --metrics inst_integer ./hw3-2 ./cases/c20.1 ./outputs/c20.1
srun nvprof ./hw3-2 ./cases/p15k1 ./outputs/p15k1