#!/bin/bash
# The four scikit-learn classifiers on the 12 smaller held-back datasets (16 bundles), one low-priority thread; resumable.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PY="taskset -c 12-19 nice -n 19 /usr/bin/python3 -W ignore"
for b in ORL Yale warpPIE10P Carcinom CLL_SUB_111 Prostate_GE SMK_CAN_187 GLA-BRA-180 COIL20 gisette \
         TC13_lbp TC13_resnet TC13_classical NB_lbp NB_resnet NB_classical; do
  $PY sk_readouts.py heldback "$b" >> logs/sk.log 2>&1 || { echo "stopped at $b (exit $?)" >> logs/sk.log; exit 1; }
done
date "+%F %T scikit-learn classifiers finished" > logs/SK_FINISHED.txt
