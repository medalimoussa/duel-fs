#!/bin/bash
# The thesis bank (PLAN.md, part C). Starts when the first pipeline (run_all.sh) has finished and the GPU is free.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
taskset -a -cp 12-19 $$ > /dev/null 2>&1          # efficiency cores (heat), as run_all.sh
PY="/usr/bin/python3 -B"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a logs/thesis_pipeline.log; }
gpu_ok() { $PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" > /dev/null 2>&1; }
need_gpu() { gpu_ok || { say "GPU computing is not available (after a suspend it needs a restart): stopping at $1; rerun later, finished results are kept"; exit 2; }; }
busy() { [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')" != "0" ]; }

say "waiting for the first pipeline to finish and for a free GPU"
idle=0
while [ ! -f RUNS_FINISHED.txt ] && [ $idle -lt 10 ]; do if busy; then idle=0; else idle=$((idle+1)); fi; sleep 60; done
while busy; do sleep 60; done
[ -f results/stg_choice.json ] || { say "no STG choice yet (the first pipeline did not finish its development check): stopping"; exit 3; }
STG=$($PY -c "import json; print(json.load(open('results/stg_choice.json'))['choice'])")
B="PARQUET_thesis NB2_thesis TC13_thesis NB_thesis USP_thesis STEX_thesis"

need_gpu "stage T1"
say "stage T1: the registered selectors on the thesis bank (frozen runner)"
$PY thesis_bank/run_thesis.py $B >> logs/thesis_registered.log 2>&1
say "stage T1 ended with code $?"
need_gpu "stage T2"
say "stage T2: the added selectors (ols, lassonet, $STG) on the thesis bank"
for b in $B; do
  need_gpu "stage T2, bundle $b"
  PB_HB="$PWD/thesis_hb" PB_TAG=thesis $PY run_added.py heldback "ols,lassonet,$STG" "$b" >> logs/thesis_added.log 2>&1 || say "bundle $b: code $?"
done
say "stage T3: all features, random rankings and the other classifiers on the thesis bank"
for b in $B; do
  need_gpu "stage T3, bundle $b"
  PB_HB="$PWD/thesis_hb" PB_TAG=thesis $PY readouts.py "$b" >> logs/thesis_readouts.log 2>&1 || say "readouts $b: code $?"
done
say "thesis bank: all stages finished"
date '+%Y-%m-%d %H:%M:%S' > THESIS_FINISHED.txt
