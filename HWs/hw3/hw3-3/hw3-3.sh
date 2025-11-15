#!/bin/bash
#srun nvprof --kernels Phase3 --metrics achieved_occupancy,sm_efficiency,shared_load_throughput,shared_store_throughput,gld_throughput,gst_throughput ./hw3-2 ./cases/p13k1 ./outputs/p13k1
# srun nvprof  --kernels Phase3 --metrics inst_integer ./hw3-2 ./cases/c20.1 ./outputs/c20.1
srun -p prof -N1 -n1 --gres=gpu:1 nvprof ./hw3-3 /home/pp23/share/hw3-2/cases/p29k3 ./outputs/p29k3