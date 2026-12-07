#!/bin/bash
# The closed-form classifiers on the held-back bundles (small ones first), then on the development configurations.
# One low-priority thread on the efficiency cores; resumable (a finished file is skipped); stops if the LDA check fails.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PY="taskset -c 12-19 nice -n 19 /usr/bin/python3 -W ignore"
for b in ORL Yale warpPIE10P Carcinom CLL_SUB_111 Prostate_GE SMK_CAN_187 GLA-BRA-180 COIL20 gisette \
         TC13_lbp TC13_resnet TC13_classical NB_lbp NB_resnet NB_classical STEX_lbp STEX_resnet STEX_classical \
         ALOT_lbp ALOT_resnet ALOT_classical; do
  $PY run_clf.py heldback "$b" >> logs/heldback.log 2>&1 || { echo "stopped at $b (exit $?)" >> logs/heldback.log; exit 1; }
  if [ "$b" = "ORL" ] || [ "$b" = "gisette" ] || [ "$b" = "ALOT_classical" ]; then
    $PY check_lda.py >> logs/heldback.log 2>&1 || { echo "LDA check failed after $b: stopped" >> logs/heldback.log; exit 2; }
  fi
done
date "+%F %T held-back finished" > logs/HELDBACK_FINISHED.txt
$PY run_clf.py dev >> logs/dev.log 2>&1 || { echo "dev stopped (exit $?)" >> logs/dev.log; exit 1; }
date "+%F %T development finished" > logs/DEV_FINISHED.txt
