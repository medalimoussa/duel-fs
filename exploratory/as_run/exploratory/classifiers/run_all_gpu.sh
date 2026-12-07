#!/bin/bash
# Logistic regression and linear SVM on the GPU for the three bundles of one dataset (argument: STEX or ALOT, or any
# bundle prefix). One low-priority processor thread on the efficiency cores; resumable (a finished file is skipped).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="taskset -c 12-19 nice -n 19 /usr/bin/python3 -W ignore -u"
for b in "$1"_lbp "$1"_resnet "$1"_classical; do
  $PY run_convex.py heldback "$b" >> "logs/gpu_$1.log" 2>&1 || { echo "stopped at $b (exit $?)" >> "logs/gpu_$1.log"; exit 1; }
done
date "+%F %T $1 finished" > "logs/GPU_$1_FINISHED.txt"
